"""The 10k comparison uses full-clip, paired success counts."""

import json
from copy import deepcopy

import pytest
import torch

from holomotion.scripts.weave_hoi.check_joint_goal import (
    LIFT,
    MOTION,
    N,
    check_score,
    paired_outcomes,
    verdict,
)
from holomotion.scripts.weave_hoi.check_lift_control import (
    add_solo_control,
    compare,
    initial_state_audit,
    matched_co,
    outcome_summary,
    same_models,
    verify_fresh_start,
)
from holomotion.scripts.weave_hoi.contact_status import report as status_report


@pytest.mark.parametrize(
    "solo,co,passed,higher",
    [
        (3276, 91, False, True),
        (3277, 54, False, False),
        (3277, 55, True, False),
        (3277, 90, True, False),
        (3277, 91, True, True),
    ],
)
def test_thresholds(solo, co, passed, higher):
    report = dict(
        solo=dict(current=dict(successes=solo)),
        co=dict(
            current=dict(successes=co),
            baselines=[dict(successes=54), dict(successes=90)],
        ),
    )
    result = verdict(report)
    assert result["passed"] is passed
    assert result["co_above_all"] is higher


def test_incomplete_lift_or_wrong_seed_cannot_pass(tmp_path):
    report = dict(
        motion=MOTION,
        agents=1,
        update=10000,
        n=N,
        seed=1729,
        successes=1,
        supported=N,
        released=1,
        sr=1 / N,
        mean_last_frame=379,
    )
    path = tmp_path / "eval_10000.json"
    path.write_text(json.dumps(report))
    trace = dict(
        success=torch.arange(N) == 0,
        frames=torch.full((N,), 379),
        ref=torch.zeros(380, 13),
    )
    with pytest.raises(FileNotFoundError):
        check_score(tmp_path, "solo")
    torch.save(trace, tmp_path / "trace_10000.pt")
    assert check_score(tmp_path, "solo")["successes"] == 1
    trace["frames"][0] = 180
    torch.save(trace, tmp_path / "trace_10000.pt")
    with pytest.raises(ValueError, match="Trace disagrees"):
        check_score(tmp_path, "solo")
    report["seed"] = 1
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Wrong evaluation"):
        check_score(tmp_path, "solo")


def test_matched_perturbation_counts_and_reference_guard(tmp_path):
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    ref = torch.zeros(380, 13)
    torch.save(
        dict(ref=ref, success=torch.tensor([True, False, True, False, True])),
        first,
    )
    other = dict(
        ref=ref, success=torch.tensor([True, True, False, False, False])
    )
    torch.save(other, second)
    assert paired_outcomes(first, second) == dict(
        both=1, gained=2, lost=1, neither=1
    )
    ref[255, 2] = 0.01
    torch.save(other, second)
    with pytest.raises(ValueError, match="Different reference"):
        paired_outcomes(first, second)


def test_control_comparison_freezes_training_and_scoring():
    control = dict(
        arguments=dict(num_envs=N, seed=1729, output="base", lr=4e-4),
        physics=dict(
            agents=2,
            backend="isaac_physx",
            control_dt=0.02,
            substeps=4,
            joint=False,
        ),
        reference=dict(
            clip=MOTION,
            agents=2,
            frames=380,
            size=[0.60, 0.33, 0.16],
            mass=2.33,
        ),
        weave_sha="weave",
        input_sha256={"robot": "g1"},
        source_sha256={
            LIFT + name + ".py": name
            for name in (
                "evaluation",
                "task",
                "scene",
                "dynamics",
                "transfer",
                "weave_rewards",
            )
        },
        paired_world={},
        control_scale=1.0,
        control_offset=0.0,
        schedule={},
        actor_preview={},
        actor_frame="facing_yaw_v1",
        runtime={},
        execution={},
        generated_model_sha256={},
        reset_sampling={},
    )
    pair = deepcopy(control)
    pair["arguments"]["output"] = "pair"
    pair["physics"]["joint"] = True
    assert matched_co(control, pair) == []
    pair["source_sha256"][LIFT + "transfer.py"] = "new"
    assert matched_co(control, pair) == [LIFT + "transfer.py"]
    for section, key, value in (
        ("arguments", "lr", 1e-4),
        ("source_sha256", LIFT + "weave_rewards.py", "changed"),
        ("source_sha256", LIFT + "evaluation.py", "changed"),
        ("paired_world", "architecture", "changed"),
    ):
        different = deepcopy(pair)
        different[section][key] = value
        with pytest.raises(ValueError):
            matched_co(control, different)


def test_changed_world_weights_fail_control():
    a = {k: {"weight": torch.ones(2)} for k in ("pi", "wm", "critic")}
    b = deepcopy(a)
    same_models(a, b)
    b["wm"]["weight"][0] = 0.0
    with pytest.raises(ValueError, match="wm"):
        same_models(a, b)


def test_single_training_rejects_inherited_state():
    blank = dict(
        specification=dict(
            arguments=dict(
                resume=None,
                warmstart_models=None,
                resume_finetune_manifest=None,
                frozen_moe=False,
                continue_shared=False,
                policy_eval_ema=False,
                policy_eval_ema_paired=False,
            )
        ),
        schedule=dict(vector_steps=0, actor_updates=0, world_updates=0),
        monitor=dict(transitions=0),
        replay=dict(size=0, ptr=0),
        pi={"obs_norm.count": torch.tensor(0.0)},
        wm={"box_in.count": torch.tensor(0.0)},
        opt_pi=dict(adam=dict(state={}), muon=dict(state={})),
        opt_wm=dict(adam=dict(state={}), muon=dict(state={})),
        opt_v=dict(state={}),
    )
    verify_fresh_start(blank)
    for path in (
        "specification.arguments.resume",
        "specification.arguments.warmstart_models",
        "specification.arguments.resume_finetune_manifest",
        "specification.arguments.policy_eval_ema",
        "schedule.actor_updates",
        "schedule.world_updates",
        "monitor.transitions",
        "replay.size",
        "opt_pi.muon.state",
        "opt_wm.adam.state",
        "opt_v.state",
    ):
        initial = deepcopy(blank)
        target = initial
        *head, tail = path.split(".")
        for field in head:
            target = target[field]
        target[tail] = {0: 1} if tail == "state" else 1
        with pytest.raises(ValueError):
            verify_fresh_start(initial)
    for model in ("pi", "wm"):
        initial = deepcopy(blank)
        next(iter(initial[model].values())).fill_(1)
        with pytest.raises(ValueError, match="normalization"):
            verify_fresh_start(initial)


def test_cannot_mix_joint_workers_from_different_runs(tmp_path):
    run = tmp_path / "joint"
    (run / "solo").mkdir(parents=True)
    other = tmp_path / "earlier" / "co"
    other.mkdir(parents=True)
    (run / "co").symlink_to(other, target_is_directory=True)
    with pytest.raises(ValueError, match="same run"):
        compare(tmp_path / "control", run)


def test_cold_audit_covers_every_environment_and_sensor():
    start = torch.zeros(N, 387)
    original = initial_state_audit(start, "co")
    start[-1, -1] = 2.0
    after = initial_state_audit(start, "co")
    assert after["initial_sha256"] != original["initial_sha256"]
    assert after["sensor_force_max_N"] == 2.0
    with pytest.raises(ValueError, match="Invalid initial"):
        initial_state_audit(start, "solo")
    start[34, 15] = torch.nan
    with pytest.raises(ValueError, match="Invalid initial"):
        initial_state_audit(start, "co")


def test_pair_improvement_and_solo_target_are_separate():
    old, co = dict(successes=1), dict(successes=7)
    result = outcome_summary(old, co, dict(successes=3276), {})
    assert result["co_improved"] and not result["solo_ge_80"]
    assert result["change_pp"] == 600 / N
    tied = outcome_summary(old, old, dict(successes=3277), {})
    assert not tied["co_improved"] and tied["solo_ge_80"]


@pytest.mark.parametrize(
    "hits,passed",
    [
        ([820, 820, 3277, 3277], True),
        ([819, 820, 3277, 3277], False),
        ([820, 819, 3277, 3277], False),
        ([820, 820, 3276, 3277], False),
        ([820, 820, 3277, 3276], False),
    ],
)
def test_all_four_lift_targets_use_exact_complete_counts(hits, passed):
    solo, co, both, one = [dict(successes=n) for n in hits]
    report = outcome_summary(co, both, one, {})
    assert "all_sr_targets_met" not in report
    add_solo_control(report, solo, {})
    assert report["all_sr_targets_met"] is passed


def test_status_reads_single_task_budget_and_control(tmp_path):
    control, joint = tmp_path / "control", tmp_path / "joint"
    for root, hits in ((control, 101), (joint, 102)):
        spec = dict(
            joint=root == joint, arguments=dict(max_vector_steps=10000)
        )
        co = root / "co"
        (co / "evaluation").mkdir(parents=True)
        (co / "specification.json").write_text(json.dumps(spec))
        (co / "summary.json").write_text("{}")
        score = dict(n=N, successes=hits, sr=hits / N, mean_cm=4.0)
        (co / "evaluation/eval_10000.json").write_text(json.dumps(score))
    note, complete, _ = status_report(control)
    assert (
        complete
        and "独立训练" in note
        and "单人" not in note
        and "20,000" not in note
    )
    note, complete, _ = status_report(joint, control=control)
    assert not complete and "相差 +1 次成功" in note and "待评估" in note
