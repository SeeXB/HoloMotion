"""Verify paired 10k PhysX results offline."""

import argparse
import json
from pathlib import Path

import torch

STEP = 10_000
N = 4096
MOTION = "sub7_smallbox_030_v00"
ROLES = {"solo": 1, "co": 2}
LIFT = "holomotion/scripts/weave_hoi/lift/"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def load(path):
    return torch.load(path, mmap=True, map_location="cpu", weights_only=True)


def protocol(spec, role):
    """Keys shared by current and older runs, independent of training mode."""
    ref = spec["reference"]
    phys = spec["physics"]
    require(
        ref["clip"] == MOTION
        and ref["agents"] == phys["agents"] == ROLES[role]
        and ref["frames"] == 380
        and phys["backend"] == "isaac_physx"
        and spec["arguments"]["num_envs"] == N
        and spec["arguments"]["seed"] == 1729,
        f"Incorrect {role} evaluation setup",
    )
    return {
        "object": (ref["size"], ref["mass"]),
        "dt": (phys["control_dt"], phys["substeps"]),
        "weave": spec["weave_sha"],
        "inputs": sorted(spec["input_sha256"].values()),
        "scoring": [
            spec["source_sha256"][LIFT + name + ".py"]
            for name in ("evaluation", "task", "scene", "dynamics")
        ],
    }


def check_score(path, role, *, need_trace=True):
    score = read(path / "eval_10000.json")
    expected = dict(
        motion=MOTION, agents=ROLES[role], update=STEP, n=N, seed=1729
    )
    require(
        all(score[k] == v for k, v in expected.items()),
        f"Wrong evaluation: {path}",
    )
    hits = score["successes"]
    require(
        type(hits) is int
        and hits >= 0
        and all(hits <= score[k] <= N for k in ("supported", "released"))
        and score["sr"] == hits / N,
        f"Invalid complete task SR: {path}",
    )
    trace_file = path / "trace_10000.pt"
    if need_trace or trace_file.is_file():
        trace = load(trace_file)
        ok, frames = trace["success"], trace["frames"]
        require(
            ok.dtype == torch.bool
            and ok.shape == frames.shape == (N,)
            and int(ok.sum()) == hits
            and len(trace["ref"]) == 380
            and bool((frames[ok] == 379).all())
            and bool(((frames >= 1) & (frames <= 379)).all())
            and abs(float(frames.float().mean()) - score["mean_last_frame"])
            < 1e-4,
            f"Trace disagrees with evaluation: {path}",
        )
    return dict(
        successes=hits,
        sr=hits / N,
        supported=score["supported"],
        released=score["released"],
        trace=trace_file.is_file(),
    )


def paired_outcomes(current, baseline):
    """Compare the same seeded perturbation indices within a task."""
    a, b = load(current), load(baseline)
    require(
        torch.equal(a["ref"], b["ref"]),
        f"Different reference poses: {current}, {baseline}",
    )
    now, old = a["success"], b["success"]
    return dict(
        both=int((now & old).sum()),
        gained=int((now & ~old).sum()),
        lost=int((~now & old).sum()),
        neither=int((~now & ~old).sum()),
    )


def snapshot(path, spec, step):
    b = load(path)
    clock = b["schedule"]
    stored = json.loads(json.dumps(b["specification"]))
    require(
        all(
            stored[k] == spec[k]
            for k in (
                "arguments",
                "physics",
                "reference",
                "source_sha256",
                "input_sha256",
            )
        )
        and all(
            stored.get(k) == spec.get(k)
            for k in (
                "actor_frame",
                "actor_preview",
                "contact_transfer",
                "paired_world",
                "control_scale",
                "control_offset",
            )
        ),
        f"Unrelated snapshot: {path}",
    )
    require(
        clock["vector_steps"] == step
        and b["monitor"]["transitions"] == step * N,
        f"Wrong training step: {path}",
    )
    if step == STEP:
        require(
            (clock["actor_updates"], clock["world_updates"]) == (3474, 3974),
            f"Unexpected update budget: {path}",
        )
    if not spec["joint"]:
        require(
            "contact_transfer" not in spec and "contact_transfer" not in b,
            f"Transfer in independent training: {path}",
        )
        return b
    x = b["contact_transfer"]
    require(
        x["recipe"] == spec["contact_transfer"]
        and x["physx_steps"] == step * N
        and x["imagined_steps"] == clock["actor_updates"] * N * 24,
        f"Invalid transfer counters: {path}",
    )
    if step:
        require(
            x["calls"] > 0 and bool((x["metrics"][2:6] > 0).all()),
            f"Missing physical, imagined or signed transfer: {path}",
        )
    return b


def lineage(path, end, *, seen=(), joint=True):
    path = path.resolve()
    require(path not in seen, "Cycle in checkpoint history")
    spec = read(path / "specification.json")
    args = spec["arguments"]
    require(
        spec["joint"] is joint
        and spec["physics"]["joint"] is joint
        and args["compile"]
        and args["training_cuda_graph"]
        and args["warmstart_models"] is None
        and args["resume_finetune_manifest"] is None
        and not args["continue_shared"]
        and not args["frozen_moe"]
        and not args["skip_evaluation"]
        and not args["policy_eval_ema"]
        and not args["eval_continue_after_failure"]
        and args["num_envs"] == args["pi_batch"] == args["pi_microbatch"] == N
        and args["checkpoint_steps"] == 2000
        and args["evaluate_steps"] == STEP
        and args["horizon"] == 24
        and args["seed"] == 1729
        and Path(args["output"]).resolve() == path,
        f"Unexpected training configuration: {path}",
    )
    if args["resume"] is None:
        start = 0
        snapshot(path / "checkpoint_initial.pt", spec, 0)
        parents = []
    else:
        start = spec["resume"]["parent_vector_steps"]
        parent = Path(args["resume"]).parent
        require(
            parent.name == path.name
            and 0 < start <= end
            and start % 2000 == 0,
            f"Invalid parent: {path}",
        )
        require(joint, "Independent control must start from scratch")
        parents = lineage(parent, start, seen=(*seen, path), joint=joint)
        old_spec = read(parent / "specification.json")
        require(
            old_spec["source_sha256"] == spec["source_sha256"]
            and old_spec["contact_transfer"] == spec["contact_transfer"],
            f"Code changed on resume: {path}",
        )
        old = load(parent / f"checkpoint_step_{start:07d}.pt")
        new = snapshot(path / "checkpoint_resumed.pt", spec, start)
        for k in ("pi", "critic", "wm"):
            require(
                old[k].keys() == new[k].keys()
                and all(
                    torch.equal(v, new[k][name]) for name, v in old[k].items()
                ),
                f"{k} changed on resume: {path}",
            )
        require(
            old["schedule"] == new["schedule"]
            and torch.equal(
                old["contact_transfer"]["metrics"],
                new["contact_transfer"]["metrics"],
            ),
            f"Changed counters on resume: {path}",
        )
    for step in range(start + 2000, end + 1, 2000):
        snapshot(path / f"checkpoint_step_{step:07d}.pt", spec, step)
    return parents + [(str(path.parent), start, end)]


def audit(run, previous, history=(), *, through=STEP):
    require(
        through in range(2000, STEP + 1, 2000),
        "Expected a 2k checkpoint through 10k",
    )
    report = {}
    for role in ROLES:
        root = run / role
        spec = read(root / "specification.json")
        checks = protocol(spec, role)
        chain = lineage(root, through)
        if "lineage" in report:
            require(
                report["lineage"] == chain
                and spec["contact_transfer"] == report["exchange"]
                and all(
                    spec["source_sha256"].get(k) == h
                    for k, h in read(run / "solo/specification.json")[
                        "source_sha256"
                    ].items()
                ),
                "Ranks are from different training runs",
            )
        else:
            report.update(
                lineage=chain,
                exchange=spec["contact_transfer"],
            )
        baselines = []
        for older in (previous, *history):
            other = read(older / role / "specification.json")
            if older == previous:
                require(
                    other["joint"] and older.resolve() != run.resolve(),
                    "Expected a separate previous joint run",
                )
                require(
                    all(
                        spec["source_sha256"][LIFT + file]
                        == other["source_sha256"][LIFT + file]
                        for file in ("physics_rewards.py", "weave_rewards.py")
                    ),
                    f"Changed WEAVE rewards: {role}",
                )
            require(
                checks == protocol(other, role),
                f"Scoring mismatch: {older}/{role}",
            )
            score = check_score(
                older / role / "evaluation", role, need_trace=False
            )
            baselines.append(
                dict(run=str(older), joint=other["joint"], **score)
            )
        report[role] = dict(
            baselines=baselines,
            actor_frame=spec.get("actor_frame"),
            actor_preview=spec.get("actor_preview"),
        )
        if through == STEP:
            current = check_score(root / "evaluation", role)
            report[role]["current"] = current
            for item in baselines:
                item["change_pp"] = 100 * (current["sr"] - item["sr"])
                if item["trace"]:
                    item["paired"] = paired_outcomes(
                        root / "evaluation/trace_10000.pt",
                        Path(item["run"]) / role / "evaluation/trace_10000.pt",
                    )
    if through == STEP:
        report.update(verdict(report))
        for role in ROLES:
            stop = run / role / "stop.json"
            if report["solo_ge_80"]:
                require(not stop.is_file(), f"Unexpected early stop: {role}")
            else:
                decision = read(stop)
                require(
                    decision["reason"] == "solo_sr_below_threshold"
                    and decision["vector_steps"] == STEP
                    and decision["threshold"] == 0.8
                    and decision["solo_sr"] == report["solo"]["current"]["sr"]
                    and read(run / role / "summary.json")["clock"][
                        "vector_steps"
                    ]
                    == STEP,
                    f"Missing 10k joint early stop: {role}",
                )
    return report


def verdict(report):
    solo, co = report["solo"], report["co"]
    enough = solo["current"]["successes"] * 5 >= 4 * N
    improved = [
        co["current"]["successes"] > b["successes"] for b in co["baselines"]
    ]
    return dict(
        solo_ge_80=enough,
        co_improved=improved[0],
        co_above_all=all(improved),
        passed=enough and improved[0],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--history", nargs="*", default=[], type=Path)
    parser.add_argument(
        "--through",
        type=int,
        default=STEP,
        help="For an unfinished run, verify lineage only through this step",
    )
    args = parser.parse_args()
    report = audit(args.run, args.previous, args.history, through=args.through)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
