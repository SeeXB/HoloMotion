"""Assess full R1 carry and controlled placement instead of peak lift alone."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from holomotion.src.deployment.supermimic_r1 import rotation_wxyz
from holomotion.src.utils.artifacts import atomic_json, fingerprint


def rotations(quaternions):
    return np.stack([rotation_wxyz(value) for value in quaternions])


def angle(matrix):
    cosine = (np.trace(matrix, axis1=-2, axis2=-1) - 1) / 2
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def palm_anchors(state, box, core, model_path):
    """Reconstruct each palm anchor in the actual moving box frame."""
    import mujoco

    from holomotion.scripts.training.prepare_r1_grip_finetune import (
        PALM_POINTS,
    )

    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    anchors = []
    for row, object_state in zip(state[core], box[core], strict=True):
        data.qpos[:7] = row[:7]
        data.qpos[7:33] = row[13:39]
        mujoco.mj_kinematics(model, data)
        rotation = rotation_wxyz(object_state[3:])
        points = []
        for hand, side in enumerate(("left", "right")):
            body = model.body(side + "_wrist_roll_link").id
            world = (
                data.xpos[body]
                + data.xmat[body].reshape(3, 3) @ PALM_POINTS[hand]
            )
            points.append(rotation.T @ (world - object_state[:3]))
        anchors.append(points)
    return np.asarray(anchors)


def palm_anchor_drift(state, box, core, model_path):
    """Measure physical palm anchors sliding in the moving box frame."""
    anchors = palm_anchors(state, box, core, model_path)
    tangent = np.linalg.norm((anchors - anchors[:1])[..., 1:], axis=-1)
    return tangent.max(axis=0)


def assess(
    trace,
    reference,
    real_size,
    reference_size,
    kinematics=None,
    *,
    reference_carry_clearance_m=0.25,
    core_reference_clearance_m=0.40,
    maximum_core_tilt_deg=None,
):
    """Check supported carry, grasp drift, complete playback and touchdown."""
    planned_steps = len(reference["object_pos_w"]) - 1
    state = np.asarray(trace["next_state"])
    box = np.asarray(trace["box_state"])
    frames = np.asarray(trace["reference_frame"], dtype=int)
    keep = ~np.asarray(trace.get("holding", np.zeros(len(frames), bool)))
    state, box, frames = state[keep], box[keep], frames[keep]
    if (
        not len(frames)
        or not np.isfinite(np.r_[state.ravel(), box.ravel()]).all()
    ):
        raise ValueError("Empty or nonfinite physical trace")
    if np.any(frames < 0) or np.any(frames > planned_steps):
        raise ValueError(
            "Recorded reference frame is outside the selected clip"
        )
    ref_p = reference["object_pos_w"][frames]
    ref_r = rotations(reference["object_quat_w"][frames])
    ref_root_p = reference["ref_root_pos"][frames]
    ref_root_q = reference["ref_root_rot"][frames][:, [3, 0, 1, 2]]
    ref_root_r = rotations(ref_root_q)
    box_r, root_r = rotations(box[:, 3:]), rotations(state[:, 3:7])
    ref_bottom = ref_p[:, 2] - np.abs(ref_r[:, 2]) @ (
        np.array(reference_size) / 2
    )
    bottom = box[:, 2] - np.abs(box_r[:, 2]) @ (np.array(real_size) / 2)
    yaw_delta = np.arctan2(root_r[:, 1, 0], root_r[:, 0, 0]) - np.arctan2(
        ref_root_r[:, 1, 0], ref_root_r[:, 0, 0]
    )
    rz = np.zeros_like(root_r)
    rz[:, 0, 0], rz[:, 1, 1] = np.cos(yaw_delta), np.cos(yaw_delta)
    rz[:, 0, 1], rz[:, 1, 0] = -np.sin(yaw_delta), np.sin(yaw_delta)
    rz[:, 2, 2] = 1
    expected_box_r = rz @ ref_r
    rotation_error = expected_box_r.transpose(0, 2, 1) @ box_r
    anchor = state[:, :3].copy()
    anchor[:, 2] = ref_root_p[:, 2]
    expected_box_p = anchor + np.einsum("bij,bj->bi", rz, ref_p - ref_root_p)
    local_position_error = np.einsum(
        "bij,bj->bi",
        expected_box_r.transpose(0, 2, 1),
        box[:, :3] - expected_box_p,
    )
    if not 0 < reference_carry_clearance_m < core_reference_clearance_m:
        raise ValueError(
            "Require positive, ordered reference carry thresholds"
        )
    carry = ref_bottom > reference_carry_clearance_m
    core = ref_bottom > core_reference_clearance_m
    if not carry.any() or not core.any():
        return dict(
            passed=False,
            checks=dict(full_clip=False, completed_intended_carry=False),
            frames=len(frames),
            planned_steps=planned_steps,
            reason="Playback ended before the intended carry interval",
            real_robot_validated=False,
        )
    captured = np.flatnonzero(core)[0]
    position_drift = np.linalg.norm(
        local_position_error[core] - local_position_error[captured], axis=1
    )
    orientation_drift = angle(
        rotation_error[captured].T @ rotation_error[core]
    )
    carried_indices = np.flatnonzero(bottom > 0.05)
    after_carry = np.flatnonzero(
        (np.arange(len(bottom)) > captured) & (bottom < 0.015)
    )
    touchdown = int(after_carry[0]) if len(after_carry) else None
    box_velocity = np.diff(box[:, :3], axis=0, prepend=box[:1, :3]) / 0.02
    touchdown_down_speed = (
        float(
            max(
                0,
                -box_velocity[max(1, touchdown - 1) : touchdown + 1, 2].min(),
            )
        )
        if touchdown is not None
        else None
    )
    thresholds = dict(
        reference_carry_clearance_m=reference_carry_clearance_m,
        minimum_actual_carry_clearance_m=0.05,
        core_reference_clearance_m=core_reference_clearance_m,
        maximum_core_position_drift_m=0.08,
        maximum_core_orientation_drift_deg=20.0,
        maximum_touchdown_down_speed_m_s=1.2,
        final_bottom_range_m=[-0.01, 0.015],
        maximum_final_box_speed_m_s=0.15,
    )
    checks = dict(
        full_clip=bool(
            np.array_equal(frames, np.arange(1, planned_steps + 1))
        ),
        robot_not_terminated=not bool(
            np.asarray(trace["terminated"])[keep].any()
        ),
        no_premature_grounding=bool((bottom[carry] > 0.05).all()),
        position_stable=bool(position_drift.max() <= 0.08),
        orientation_stable=bool(orientation_drift.max() <= 20),
        controlled_touchdown=bool(
            touchdown_down_speed is not None and touchdown_down_speed <= 1.2
        ),
        box_placed_on_ground=bool(-0.01 <= bottom[-1] <= 0.015),
        box_settled=bool(
            np.linalg.norm(box_velocity[-20:], axis=1).max() <= 0.15
        ),
    )
    box_tilt = np.degrees(np.arccos(np.clip(box_r[:, 2, 2], -1, 1)))
    if maximum_core_tilt_deg is not None:
        if (
            not np.isfinite(maximum_core_tilt_deg)
            or not 0 < maximum_core_tilt_deg <= 180
        ):
            raise ValueError("Invalid maximum core box tilt")
        thresholds["maximum_core_box_tilt_deg"] = maximum_core_tilt_deg
        checks["box_tilt_stable"] = bool(
            box_tilt[core].max() <= maximum_core_tilt_deg
        )
    grip_metrics = {}
    if kinematics is not None:
        anchors = palm_anchors(state, box, core, kinematics)
        drift = np.linalg.norm((anchors - anchors[:1])[..., 1:], axis=-1).max(
            axis=0
        )
        thresholds["maximum_palm_tangent_slip_m"] = 0.03
        checks["palm_contact_not_slipping"] = bool(drift.max() <= 0.03)
        grip_metrics["maximum_palm_tangent_slip_m_per_hand"] = drift.tolist()
        grip_metrics["core_palm_anchor_height_median_m_per_hand"] = np.median(
            anchors[..., 2], axis=0
        ).tolist()
        grip_metrics["core_palm_anchor_distance_median_m"] = float(
            np.median(np.linalg.norm(anchors[:, 0] - anchors[:, 1], axis=-1))
        )
    return dict(
        passed=all(checks.values()),
        checks=checks,
        thresholds=thresholds,
        frames=len(frames),
        planned_steps=planned_steps,
        carry_clearance_success_fraction=float((bottom[carry] > 0.05).mean()),
        maximum_core_position_drift_m=float(position_drift.max()),
        maximum_core_orientation_drift_deg=float(orientation_drift.max()),
        core_orientation_error_p95_deg=float(
            np.percentile(angle(rotation_error[core]), 95)
        ),
        core_box_tilt_p95_deg=float(np.percentile(box_tilt[core], 95)),
        maximum_core_box_tilt_deg=float(box_tilt[core].max()),
        first_lift_s=float(frames[carried_indices[0]] * 0.02)
        if len(carried_indices)
        else None,
        last_lift_s=float(frames[carried_indices[-1]] * 0.02)
        if len(carried_indices)
        else None,
        touchdown_s=float(frames[touchdown] * 0.02)
        if touchdown is not None
        else None,
        touchdown_down_speed_m_s=touchdown_down_speed,
        final_bottom_m=float(bottom[-1]),
        final_box_speed_max_m_s=float(
            np.linalg.norm(box_velocity[-20:], axis=1).max()
        ),
        early_grounding_frames=frames[carry & (bottom <= 0.05)].tolist(),
        real_robot_validated=False,
        scope=(
            "Complete carry and original controlled placement; "
            "nominal simulation only"
        ),
        **grip_metrics,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--clip", default="sub3_largebox_003")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kinematics", type=Path)
    parser.add_argument(
        "--reference-carry-clearance-m", type=float, default=0.25
    )
    parser.add_argument(
        "--core-reference-clearance-m", type=float, default=0.40
    )
    parser.add_argument("--maximum-core-tilt-deg", type=float)
    args = parser.parse_args()
    metadata = json.loads(args.manifest.read_text())
    clip = metadata["clips"][args.clip]
    shard = (
        args.manifest.parent / metadata["hdf5_shards"][clip["shard"]]["file"]
    )
    section = slice(clip["start"], clip["start"] + clip["length"])
    with h5py.File(shard) as stream:
        reference = {
            key: stream[key][section]
            for key in (
                "object_pos_w",
                "object_quat_w",
                "ref_root_pos",
                "ref_root_rot",
            )
        }
    report = assess(
        torch.load(args.rollout, map_location="cpu", weights_only=False),
        reference,
        metadata["evaluation_box"]["size_m"],
        metadata["box"]["size_m"],
        args.kinematics,
        reference_carry_clearance_m=args.reference_carry_clearance_m,
        core_reference_clearance_m=args.core_reference_clearance_m,
        maximum_core_tilt_deg=args.maximum_core_tilt_deg,
    )
    report.update(
        rollout_sha256=fingerprint(args.rollout),
        manifest_sha256=fingerprint(args.manifest),
        assessment_source_sha256=fingerprint(Path(__file__)),
    )
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
