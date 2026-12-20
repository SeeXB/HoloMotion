"""Train paired offline box predictors with HoloMotion SuperMimic."""

import argparse
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import torch

from holomotion.scripts.weave_hoi.evaluate import evaluate
from holomotion.scripts.weave_hoi.inputs import (
    HASHES,
    PIN,
    check_disjoint,
    fingers,
    load,
)
from holomotion.scripts.weave_hoi.model import (
    ACTION_DIM,
    build,
    calibrate,
    error_scale,
    loss,
)
from holomotion.src.algo.supermimic import networks


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    train = sub.add_parser("train")
    train.add_argument("--updates", type=int, default=1200)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--window", type=int, default=8, choices=[8, 16, 32])
    train.add_argument("--output", type=Path, required=True)
    score = sub.add_parser("evaluate")
    score.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "train" and args.updates < 1:
        parser.error("Expected a positive update count")
    return args


def fit(data, args):
    torch.manual_seed(args.seed)
    device = data.hands.device
    model = build().to(device)
    calibrate(model, data)
    scale = error_scale(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
    # Identical start distribution for every supervision horizon.
    rows = data.windows(32)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    index = rows[:4096].clone()

    def backward():
        optimizer.zero_grad(set_to_none=True)
        objective = loss(model, data, index, args.window, scale)
        objective.backward()
        return objective.detach()

    if device.type == "cuda":
        # Warm-up performs no optimizer steps. Only capture the fixed-shape
        # forward/backward pass. Sample indices change on every replay.
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                backward()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            objective = backward()

    begin = time.monotonic()
    for iteration in range(1, args.updates + 1):
        sample = torch.randint(
            len(rows), index.shape, device=device, generator=rng
        )
        index.copy_(rows[sample])
        if device.type == "cuda":
            graph.replay()
        else:
            objective = backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        if iteration == 1 or iteration % 200 == 0 or iteration == args.updates:
            print(
                f"step={iteration} loss={float(objective):.5f} "
                f"grad={float(norm):.3f} "
                f"elapsed={time.monotonic() - begin:.2f}s",
                flush=True,
            )
    return model


def metadata():
    sources = [*Path(__file__).parent.glob("*.py"), Path(networks.__file__)]
    return {
        "weave": PIN,
        "dataset": HASHES,
        "finger_columns": fingers(),
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
        },
    }


def conditioned(data, condition):
    if condition == "initial":
        return replace(data, plan=None)
    if condition == "preview":
        return data.with_preview()
    if condition != "plan":
        raise ValueError("Unknown prediction condition")
    return data


def main():
    args = arguments()
    torch.set_num_threads(4)
    device = torch.device("cpu" if args.command == "check" else args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if args.command == "evaluate":
        saved = torch.load(
            args.checkpoint, weights_only=True, map_location=device
        )
        test = conditioned(load("test", device, True), saved["condition"])
        model = build(saved["config"].get("action_dim", 84)).to(device)
        model.load_state_dict(saved["model"])
        print(
            json.dumps(evaluate(model.eval(), test), indent=2, allow_nan=False)
        )
        return
    train = load("train", device, True)
    test = load("test", device, True)
    check_disjoint(train, test)
    info = metadata()
    for split, data in (("train", train), ("test", test)):
        info[split] = {
            "clips": len(data.names),
            "frames": int(data.lengths.sum()),
        }
        print(split, info[split], flush=True)
    if args.command == "check":
        print("WEAVE_CHECK_OK", info["finger_columns"])
        return
    args.output.mkdir(parents=True, exist_ok=False)
    info.update(
        seed=args.seed,
        window=args.window,
        updates=args.updates,
        batch=4096,
        action_dim=ACTION_DIM,
        device=str(device),
        torch_version=str(torch.__version__),
    )
    results = {"config": info}
    for condition in ("initial", "plan", "preview"):
        training = conditioned(train, condition)
        testing = conditioned(test, condition)
        print(f"condition={condition}", flush=True)
        model = fit(training, args)
        torch.save(
            {
                "model": model.state_dict(),
                "condition": condition,
                "config": info,
            },
            args.output / f"{condition}.pt",
        )
        scores = evaluate(model.eval(), testing)
        results[condition] = scores
        print({k: v.get("32") for k, v in scores.items()}, flush=True)
        (args.output / "results.json").write_text(
            json.dumps(results, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
