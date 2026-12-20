"""Within-task paired comparisons at the prespecified 2k checkpoints."""

import json
from pathlib import Path

import torch

from holomotion.scripts.weave_hoi.lift.evaluation import EVAL_SEED
from holomotion.scripts.weave_hoi.lift.learner import (
    ENVIRONMENTS,
    SAVE,
    UPDATES,
)
from holomotion.scripts.weave_hoi.lift.reference import NAME
from holomotion.scripts.weave_hoi.lift.status import records


def compare(joint, independent):
    ticks = list(range(SAVE, UPDATES + 1, SAVE))
    for curve in (joint, independent):
        if sorted(curve) != ticks or not all(
            0 <= x <= 1 for x in curve.values()
        ):
            raise ValueError("Need all 15 physical checkpoint SRs")
    baseline = independent[UPDATES]
    delta = joint[UPDATES] - baseline
    result = dict(
        joint_sr=joint[UPDATES],
        independent_sr=baseline,
        delta_pp=100 * delta,
        threshold=baseline,
    )
    if abs(delta) > 0.02 + 1.0e-12:
        result["decision"] = "higher_sr" if delta > 0 else "lower_sr"
    elif baseline == 0:
        result["decision"] = "zero_baseline_no_speed_claim"
    else:
        a = next((i for i in ticks if joint[i] >= baseline), None)
        b = next(i for i in ticks if independent[i] >= baseline)
        result.update(joint_first=a, independent_first=b)
        if a is None:
            result["decision"] = "target_not_reached"
        else:
            result["decision"] = (
                "earlier" if a < b else ("later" if a > b else "tie")
            )
            result["updates_saved"] = b - a
    return result


def read(path, agents):
    curve = {}
    for tick in range(SAVE, UPDATES + 1, SAVE):
        x = json.loads((path / f"eval_{tick:05d}.json").read_text())
        fields = (x["motion"], x["update"], x["n"], x["seed"], x["agents"])
        if (
            fields != (NAME, tick, ENVIRONMENTS, EVAL_SEED, agents)
            or x["sr"] != x["successes"] / x["n"]
        ):
            raise ValueError("Incompatible evaluation metadata")
        curve[tick] = x["sr"]
    return curve


def paired(joint, independent):
    """Match the same perturbation index across arms without pooling tasks."""
    masks = []
    totals = {}
    for path in (joint, independent):
        saved = torch.load(
            path / f"trace_{UPDATES:05d}.pt",
            map_location="cpu",
            weights_only=True,
        )
        mask = saved["success"]
        final = json.loads((path / f"eval_{UPDATES:05d}.json").read_text())
        if (
            mask.shape != (ENVIRONMENTS,)
            or mask.dtype != torch.bool
            or int(mask.sum()) != final["successes"]
        ):
            raise ValueError("Per-world flags disagree with final SR")
        masks.append(mask)
        rows = records(path / "metrics.jsonl")
        last = rows[-1]
        if last["update"] != UPDATES:
            raise ValueError("Incomplete training log")
        totals[path.parent.name] = dict(
            physical_transitions=last["physical_transitions"],
            imagined_transitions=last["imagined_transitions"],
            training_seconds=last["training_seconds"],
            mean_peer_fraction=sum(x["peer_fraction"] for x in rows)
            / len(rows),
            final_cm=final["mean_cm"],
            raw_cm=final["raw_cm"],
            final_deg=final["mean_deg"],
            weave_sr=final["weave_sr"],
        )
    a, b = masks
    for field in ("physical_transitions", "imagined_transitions"):
        if totals["joint"][field] != totals["independent"][field]:
            raise ValueError("Unequal sample budgets")
    return dict(
        joint_only=int((a & ~b).sum()),
        independent_only=int((~a & b).sum()),
        both=int((a & b).sum()),
        neither=int((~a & ~b).sum()),
        totals=totals,
    )


def report(run: Path):
    results = {}
    for task, n in (("solo", 1), ("co", 2)):
        joint = run / "joint" / task
        independent = run / "independent" / task
        configs = []
        for path in (joint, independent):
            config = json.loads((path / "config.json").read_text())
            if config.pop("group") != path.parent.name:
                raise ValueError("Wrong training arm")
            configs.append(config)
        if configs[0] != configs[1]:
            raise ValueError("Unmatched model or training budget")
        a, b = read(joint, n), read(independent, n)
        results[task] = dict(
            **compare(a, b),
            joint_curve=a,
            independent_curve=b,
            paired=paired(joint, independent),
        )
    results["both_improve"] = all(
        x["decision"] in ("higher_sr", "earlier") for x in results.values()
    )
    text = json.dumps(results, indent=2, allow_nan=False)
    (run / "comparison.json").write_text(text)
    print(text, flush=True)
    from holomotion.scripts.weave_hoi.lift.video import render

    render(run)
    return results
