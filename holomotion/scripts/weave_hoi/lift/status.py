"""Read-only progress from completed training records and PhysX evaluations."""

import json
import time
from pathlib import Path
from statistics import mean

from holomotion.scripts.weave_hoi.lift.learner import (
    ENVIRONMENTS,
    EVAL,
    SAVE,
    UPDATES,
)


def records(path: Path):
    if not path.is_file():
        return []
    # The training process may be appending its last record now.
    return [
        json.loads(s)
        for s in path.read_text().splitlines(keepends=True)
        if s.endswith("\n")
    ]


def seconds_per_update(rows):
    # A 32-step rollout can earn 12 or 13 updates. Count actual updates
    # to avoid overweighting shorter collection rounds.
    counts = [x.get("updates_in_block", 1) for x in rows]
    total = sum(
        x["seconds_per_update"] * n for x, n in zip(rows, counts, strict=True)
    )
    return total / sum(counts)


def status(run: Path):
    summary = {}
    for arm in ("joint", "independent"):
        for task in ("solo", "co"):
            path = run / arm / task
            key = f"{arm}/{task}"
            log = path / "metrics.jsonl"
            rows = records(log)
            if not rows:
                summary[key] = {"updates_logged": 0}
                continue
            last = rows[-1]
            tick = last["update"]
            recent = rows[-40:]
            speed = seconds_per_update(recent)
            scores = {}
            for k in range(SAVE, UPDATES + 1, SAVE):
                result = path / f"eval_{k:05d}.json"
                if result.exists():
                    scores[k] = json.loads(result.read_text())["sr"]
            summary[key] = dict(
                updates_logged=tick,
                age_s=round(time.time() - log.stat().st_mtime),
                avg_s_per_update=round(speed, 3),
                remaining_training_hours=round(
                    (UPDATES - tick) * speed / 3600, 2
                ),
                next_save=(tick // SAVE + 1) * SAVE
                if tick < UPDATES
                else None,
                next_eval=(tick // EVAL + 1) * EVAL
                if tick < UPDATES
                else None,
                mean_peer_fraction=round(
                    mean(x["peer_fraction"] for x in recent), 4
                ),
                real_samples=last["physical_transitions"],
                ppo_rounds=last["real_iterations"],
                imagined_updates=tick - last["real_iterations"],
                average_control_steps=round(
                    last["physical_transitions"] / (ENVIRONMENTS * tick), 3
                ),
                imagined_samples=last["imagined_transitions"],
                training_from_frame_zero=last.get("training_from_frame_zero"),
                approach_ankle_cm=last.get("approach_ankle_cm"),
                leg_residual_rms_rad=last.get("leg_residual_rms_rad"),
                physical_sr=scores,
            )
    print(json.dumps(summary, indent=2))
    return summary
