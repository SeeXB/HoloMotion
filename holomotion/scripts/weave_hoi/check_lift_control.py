"""Audit a fresh 10k independent pair and a fresh 10k joint run."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from holomotion.scripts.weave_hoi.check_joint_goal import (
    LIFT,
    ROLES,
    STEP,
    N,
    check_score,
    lineage,
    load,
    paired_outcomes,
    protocol,
    read,
    require,
    snapshot,
)


def same_models(first, second):
    for name in ("pi", "critic", "wm"):
        a, b = first[name], second[name]
        require(
            a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a),
            f"Mismatched {name} weights or normalization",
        )


def matched_settings(control, joint, role):
    """Permit the exchange implementation to change, freeze everything else."""
    require(
        protocol(control, role) == protocol(joint, role),
        "Scoring or assets changed",
    )
    a, b = control["source_sha256"], joint["source_sha256"]
    changed = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    require(
        set(changed) <= {LIFT + "transfer.py"},
        f"Unexpected changes: {changed}",
    )
    for part in ("arguments", "physics"):
        ignore = "output" if part == "arguments" else "joint"
        require(
            {**control[part], ignore: None} == {**joint[part], ignore: None},
            f"Mismatched {role} {part}",
        )
    paired = ("paired_world", "actor_frame") if role == "co" else ()
    for name in (
        *paired,
        "control_scale",
        "control_offset",
        "reference",
        "schedule",
        "actor_preview",
        "runtime",
        "execution",
        "generated_model_sha256",
        "reset_sampling",
    ):
        require(control[name] == joint[name], f"Mismatched {name}")
    return changed


def matched_co(control, joint):
    return matched_settings(control, joint, "co")


def verify_fresh_start(initial):
    """Reject prior learning state, including replay and running statistics."""
    args = initial["specification"]["arguments"]
    require(
        all(
            args[name] is None
            for name in (
                "resume",
                "warmstart_models",
                "resume_finetune_manifest",
            )
        )
        and not any(
            args[name]
            for name in (
                "frozen_moe",
                "continue_shared",
                "policy_eval_ema",
                "policy_eval_ema_paired",
            )
        ),
        "Expected a fresh policy without imported models or EMA",
    )
    require(
        all(
            initial["schedule"][name] == 0
            for name in ("vector_steps", "actor_updates", "world_updates")
        )
        and initial["monitor"]["transitions"] == 0
        and initial["replay"]["size"] == initial["replay"]["ptr"] == 0,
        "Nonempty initial training history",
    )
    optimizers = [
        initial[name][method]
        for name in ("opt_pi", "opt_wm")
        for method in ("adam", "muon")
    ]
    require(
        all(not opt["state"] for opt in [*optimizers, initial["opt_v"]]),
        "Nonempty initial optimizer state",
    )
    for component in ("pi", "wm"):
        counts = [
            v for k, v in initial[component].items() if k.endswith(".count")
        ]
        require(
            counts and all(torch.count_nonzero(v) == 0 for v in counts),
            f"Unexpected initial {component} normalization",
        )


def check_worker(root, role, joint):
    folder = root / role
    spec = read(folder / "specification.json")
    args = spec["arguments"]
    protocol(spec, role)
    require(
        args["resume"] is None
        and args["budget_mode"] == "steps"
        and args["max_vector_steps"] == STEP
        and args["tracking_recipe"] == "native"
        and (role == "solo" or spec["actor_frame"] == "facing_yaw_v1"),
        f"Expected fresh native 10k run: {folder}",
    )
    verify_fresh_start(load(folder / "checkpoint_initial.pt"))
    lineage(folder, STEP, joint=joint)
    expected = {
        f"checkpoint_step_{step:07d}.pt"
        for step in range(2000, STEP + 1, 2000)
    }
    require(
        {p.name for p in folder.glob("checkpoint_step_*.pt")} == expected,
        f"Unexpected checkpoint schedule: {folder}",
    )
    step_path = folder / "checkpoint_step_0010000.pt"
    end = load(step_path)
    final = snapshot(folder / "checkpoint_final.pt", spec, STEP)
    same_models(end, final)
    report = read(folder / "summary.json")
    require(
        report["clock"] == end["schedule"] == final["schedule"]
        and report["resumed_from"] is None,
        f"Incorrect termination: {folder}",
    )
    x = report["physics_status"]["exchange"]
    require(
        x is None
        if not joint
        else x
        and x["exchanges"]
        == STEP // spec["contact_transfer"]["exchange_steps"]
        == end["contact_transfer"]["calls"],
        f"Inconsistent exchange: {folder}",
    )
    score = check_score(folder / "evaluation", role)
    records = report["evaluations"]
    require(
        len(records) == 1
        and records[0]["vector_steps"] == STEP
        and all(
            records[0][k] == score[k]
            for k in ("successes", "sr", "supported", "released")
        ),
        f"Unexpected evaluation: {folder}",
    )
    with step_path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(
        run=str(folder),
        **score,
        checkpoint_sha256=digest,
        fresh_start_verified=True,
        exchanges=x["exchanges"] if x else 0,
    )


def initial_state_audit(first, role):
    """Hash every environment, including contact sensors and foot state."""
    require(
        first.shape == (N, 13 + ROLES[role] * 187)
        and first.dtype == torch.float32
        and bool(torch.isfinite(first).all()),
        "Invalid initial observations",
    )
    force = first[:, 13:].reshape(N, ROLES[role], -1)[..., -12:]
    return dict(
        initial_sha256=hashlib.sha256(
            first.contiguous().numpy().tobytes()
        ).hexdigest(),
        sensor_force_max_N=force.abs().max().item(),
    )


def cold_score(worker, role):
    """Tie a fresh-process score and its first observation to the 10k actor."""
    folder = Path(worker["run"])
    path = folder / "cold"
    spec = read(folder / "specification.json")
    audit = read(path / "audit.json")
    score = check_score(path, role)
    first = load(path / "initial.pt")
    trace = load(path / "trace_10000.pt")
    require(
        trace["index"] == 0 and torch.equal(first[0], trace["trace"][0]),
        f"Invalid initial observations: {path}",
    )
    expected = dict(
        **score,
        role=role,
        n=N,
        seed=spec["arguments"]["seed"],
        device=spec["arguments"]["device"],
        actor_preview=spec["actor_preview"],
        checkpoint_sha256=worker["checkpoint_sha256"],
        **initial_state_audit(first, role),
    )
    require(
        all(audit[key] == value for key, value in expected.items()),
        f"Cold evaluation audit mismatch: {path}",
    )
    return expected


def outcome_summary(old, co, single, outcomes):
    delta = co["successes"] - old["successes"]
    return dict(
        independent_co=old,
        joint_co=co,
        joint_solo=single,
        paired=outcomes,
        delta_successes=delta,
        change_pp=100 * delta / N,
        co_improved=delta > 0,
        independent_co_ge_20=5 * old["successes"] >= N,
        co_ge_80=5 * co["successes"] >= 4 * N,
        solo_ge_80=5 * single["successes"] >= 4 * N,
    )


def add_solo_control(report, baseline, paired):
    report["independent_solo"] = baseline
    report["independent_solo_ge_20"] = 5 * baseline["successes"] >= N
    report["paired_solo"] = paired
    report["solo_change_pp"] = (
        100 * (report["joint_solo"]["successes"] - baseline["successes"]) / N
    )
    report["all_sr_targets_met"] = all(
        report[key]
        for key in (
            "independent_co_ge_20",
            "independent_solo_ge_20",
            "co_ge_80",
            "solo_ge_80",
        )
    )


def compare(independent, joint, *, cold=False, solo_control=None):
    require(independent.resolve() != joint.resolve(), "Expected two runs")
    require(
        all((joint / r).resolve().parent == joint.resolve() for r in ROLES),
        "Both joint policies must belong to the same run",
    )
    control = read(independent / "co/specification.json")
    pair = read(joint / "co/specification.json")
    solo = read(joint / "solo/specification.json")
    changed = matched_co(control, pair)
    require(
        solo["contact_transfer"] == pair["contact_transfer"]
        and all(
            pair["source_sha256"].get(k) == h
            for k, h in solo["source_sha256"].items()
        ),
        "Joint workers disagree on exchange or training code",
    )
    same_models(
        load(independent / "co/checkpoint_initial.pt"),
        load(joint / "co/checkpoint_initial.pt"),
    )
    old = check_worker(independent, "co", False)
    co = check_worker(joint, "co", True)
    single = check_worker(joint, "solo", True)
    path = "co/evaluation/trace_10000.pt"
    outcomes = paired_outcomes(joint / path, independent / path)
    result = dict(
        **outcome_summary(old, co, single, outcomes),
        changed_sources=changed,
        exchange=pair["contact_transfer"],
        co_initial_models_equal=True,
    )
    if cold:
        a = cold_score(old, "co")
        b = cold_score(co, "co")
        require(
            a["initial_sha256"] == b["initial_sha256"],
            "Independent and joint co initial observations differ",
        )
        path = "co/cold/trace_10000.pt"
        result["cold"] = outcome_summary(
            a,
            b,
            cold_score(single, "solo"),
            paired_outcomes(joint / path, independent / path),
        )
    if solo_control is not None:
        require(
            solo_control.resolve() != joint.resolve(),
            "Expected independent solo",
        )
        source = read(solo_control / "solo/specification.json")
        result["solo_changed_sources"] = matched_settings(source, solo, "solo")
        same_models(
            load(solo_control / "solo/checkpoint_initial.pt"),
            load(joint / "solo/checkpoint_initial.pt"),
        )
        result["solo_initial_models_equal"] = True
        reference = check_worker(solo_control, "solo", False)
        path = "solo/evaluation/trace_10000.pt"
        add_solo_control(
            result,
            reference,
            paired_outcomes(joint / path, solo_control / path),
        )
        if cold:
            baseline = cold_score(reference, "solo")
            require(
                baseline["initial_sha256"]
                == result["cold"]["joint_solo"]["initial_sha256"],
                "Independent and joint solo initial observations differ",
            )
            path = "solo/cold/trace_10000.pt"
            add_solo_control(
                result["cold"],
                baseline,
                paired_outcomes(joint / path, solo_control / path),
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("independent", type=Path)
    parser.add_argument("joint", type=Path, nargs="?")
    parser.add_argument("--solo-control", type=Path)
    parser.add_argument(
        "--cold",
        action="store_true",
        help="Verify fresh-process scores and all initial co observations",
    )
    args = parser.parse_args()
    if (args.cold or args.solo_control) and not args.joint:
        parser.error("Comparisons need the independent and joint run")
    result = (
        compare(
            args.independent,
            args.joint,
            cold=args.cold,
            solo_control=args.solo_control,
        )
        if args.joint
        else check_worker(args.independent, "co", False)
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
