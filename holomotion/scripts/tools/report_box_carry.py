"""Aggregate repeated static-carry runs and compute paired success gains."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def _summarize(values):
    return {
        "n": len(values),
        "mean": mean(values),
        "std": stdev(values) if len(values) >= 2 else None,
    }


def _record(path):
    with path.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    config = next(item for item in records if item["kind"] == "config")
    update = next(
        item for item in reversed(records) if item["kind"] == "update"
    )
    evaluation = next(
        (item for item in reversed(records) if item["kind"] == "evaluation"),
        None,
    )
    if evaluation is None or update["iteration"] != evaluation["iteration"]:
        raise ValueError(f"Run needs a final evaluation ({path})")
    return config, update, evaluation


def _comparison_key(config, update, evaluation, task):
    environment = config["tasks"][task]
    return (
        update["tasks"][task]["environment_steps"],
        evaluation["episodes"],
        json.dumps(environment, sort_keys=True),
        json.dumps(config["learner"], sort_keys=True),
    )


def report(paths, baseline):
    groups = defaultdict(dict)
    for path in paths:
        config, update, evaluation = _record(path)
        experiment, seed = config["experiment"], config["seed"]
        for task, scores in evaluation["tasks"].items():
            trials = groups[(experiment, task)]
            if seed in trials:
                raise ValueError(f"Duplicate {experiment} {task} seed {seed}")
            trials[seed] = (
                {
                    **scores,
                    "environment_steps": update["tasks"][task][
                        "environment_steps"
                    ],
                    "elapsed_seconds": evaluation["elapsed_seconds"],
                },
                _comparison_key(config, update, evaluation, task),
            )
    results = {}
    for (experiment, task), trials in sorted(groups.items()):
        scores = {
            key: _summarize([trial[0][key] for trial in trials.values()])
            for key in next(iter(trials.values()))[0]
        }
        row = {
            "seeds": sorted(trials),
            "metrics": scores,
        }
        control = groups.get((baseline, task), {})
        if experiment != baseline:
            matching_seeds = [
                seed
                for seed, (_, key) in trials.items()
                if seed in control and control[seed][1] == key
            ]
            if matching_seeds:
                gains = [
                    trials[seed][0]["success"] - control[seed][0]["success"]
                    for seed in matching_seeds
                ]
                row["paired_success_gain"] = {
                    **_summarize(gains),
                    "seeds": sorted(matching_seeds),
                    "baseline": baseline,
                }
        results.setdefault(experiment, {})[task] = row
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs", nargs="+", type=Path, help="Metrics JSONL files"
    )
    parser.add_argument("--baseline", default="b1")
    args = parser.parse_args()
    print(
        json.dumps(report(args.runs, args.baseline), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
