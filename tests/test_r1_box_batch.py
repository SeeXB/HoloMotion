"""A later fine-tune must accept explicit accumulated update lineage."""

import json

import pytest

from holomotion.scripts.training import run_r1_box_batch


def test_finetune_recipe_accepts_nondefault_parent_lineage(
    tmp_path, monkeypatch
):
    plan = dict(
        output=str(tmp_path),
        runtime=str(tmp_path),
        isaac_python="python",
        warp_python="python",
        robot_urdf="r1.urdf",
        isaac_updates=2000,
        mujoco_updates=1000,
        warp_dependencies="deps",
    )
    batch = run_r1_box_batch.Batch(plan)
    monkeypatch.setattr(run_r1_box_batch, "validate_item", lambda item: None)

    def stop_before_execution(*args, **kwargs):
        raise RuntimeError("preflight interception")

    monkeypatch.setattr(batch, "step", stop_before_execution)
    item = dict(
        clip="sub10_largebox_032",
        manifest="manifest.json",
        checkpoint="final.pt",
        parent_cumulative_actor_updates=23000,
    )
    with pytest.raises(RuntimeError, match="preflight interception"):
        batch.run_item(item)
    recipe = json.loads((tmp_path / item["clip"] / "recipe.json").read_text())
    assert recipe["parent_cumulative_actor_updates"] == 23000
    assert recipe["additional_isaac_updates"] == 2000
    assert recipe["additional_mujoco_updates"] == 1000


def test_video_gl_backend_does_not_leak_into_training(tmp_path, monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    batch = run_r1_box_batch.Batch(
        dict(output=str(tmp_path), runtime=str(tmp_path))
    )
    captured = []

    def capture_command(command, **kwargs):
        captured.append(kwargs["env"])

    monkeypatch.setattr(run_r1_box_batch.subprocess, "run", capture_command)
    batch.step(tmp_path, "mujoco_preflight", ["python"])
    batch.step(tmp_path, "video_mujoco_final", ["python"])
    assert "MUJOCO_GL" not in captured[0]
    assert captured[1]["MUJOCO_GL"] == "osmesa"
    assert captured[0]["PYTHONFAULTHANDLER"] == "1"


def test_training_rejects_a_grasp_that_does_not_contact_its_box(tmp_path):
    manifest = dict(
        robot="r1",
        clips={"box": {}, "r1_official_stance_60s": {}},
        box=dict(size_m=[0.2845, 0.245, 0.27], mass_kg=0.1),
        evaluation_box=dict(size_m=[0.305, 0.245, 0.27]),
        motion_imitation=dict(
            weight=4, position_std=0.05, orientation_std=0.2
        ),
        provenance=dict(
            upper_side_grasp=dict(
                checks_passed=True, interaction_rewards=False
            ),
            phase_only_palm_offset=dict(
                checks_passed=True,
                non_grasp_frames_exact=True,
                interaction_rewards=False,
                training_grasp_contact_consistent=False,
                matched_training_box_to_grasp=True,
                training_box_size_m=[0.2845, 0.245, 0.27],
                reference_closed_palm_gap_m=0.2805,
            ),
        ),
    )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    item = dict(
        manifest=str(path),
        clip="box",
        carry_threshold_m=0.1,
        core_threshold_m=0.2,
    )
    with pytest.raises(ValueError, match="does not match"):
        run_r1_box_batch.validate_item(item)
    manifest["provenance"]["phase_only_palm_offset"][
        "training_grasp_contact_consistent"
    ] = True
    path.write_text(json.dumps(manifest))
    run_r1_box_batch.validate_item(item)


def test_precision_imitation_requires_explicit_recipe_selection(tmp_path):
    manifest = dict(
        robot="r1",
        clips={"box": {}, "r1_official_stance_60s": {}},
        box=dict(size_m=[0.2245, 0.245, 0.27], mass_kg=0.1),
        evaluation_box=dict(size_m=[0.305, 0.245, 0.27]),
        motion_imitation=dict(
            weight=4, position_std=0.03, orientation_std=0.1
        ),
        provenance=dict(
            upper_side_grasp=dict(
                checks_passed=True, interaction_rewards=False
            )
        ),
    )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    item = dict(
        manifest=str(path),
        clip="box",
        carry_threshold_m=0.1,
        core_threshold_m=0.2,
    )
    with pytest.raises(ValueError, match="recipe changed"):
        run_r1_box_batch.validate_item(item)
    item["imitation_profile"] = "r1_center_precision_v1"
    run_r1_box_batch.validate_item(item)
    manifest["motion_imitation"]["orientation_std"] = 0.2
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="recipe changed"):
        run_r1_box_batch.validate_item(item)
    item["imitation_profile"] = "unknown"
    with pytest.raises(ValueError, match="Unknown"):
        run_r1_box_batch.validate_item(item)
