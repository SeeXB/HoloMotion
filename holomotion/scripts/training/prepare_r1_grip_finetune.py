"""Tighten R1 arms while preserving stance, legs and box poses."""

import argparse
import copy
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

from holomotion.scripts.training.prepare_r1_stance_grip import (
    audit_motion,
    close_arms,
    collision_geoms,
    distances,
    scene_model,
)
from holomotion.scripts.training.prepare_supermimic_omomo import prepare
from holomotion.src.env.reference_tracking.r1_box_contract import validate_size
from holomotion.src.env.reference_tracking.robot_contract import robot_contract
from holomotion.src.utils.artifacts import atomic_json, fingerprint

PALM_POINTS = np.array(
    [
        [0.11228812, -0.04024751, 0.02113872],
        [0.11228810, 0.04024751, 0.02113871],
    ]
)
PALM_NORMALS = np.array([[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]])


def align_palm_normals(model, reference, weight, size):
    """Keep each original palm anchor's box-local Y/Z while opposing faces."""
    data = mujoco.MjData(model)
    result = reference.copy()
    errors = []
    for frame, row in enumerate(reference):
        if weight[frame] < 1e-8:
            continue
        data.qpos[:] = row
        mujoco.mj_kinematics(model, data)
        box_rotation = (
            data.xmat[model.body("grip_box").id].reshape(3, 3).copy()
        )
        for hand, side in enumerate(("left", "right")):
            body = model.body(side + "_wrist_roll_link").id
            section = slice(21 + hand * 5, 26 + hand * 5)
            rotation = data.xmat[body].reshape(3, 3).copy()
            point = data.xpos[body] + rotation @ PALM_POINTS[hand]
            local = box_rotation.T @ (point - row[33:36])
            sign = np.sign(local[0])
            target_local = local.copy()
            target_local[0] = sign * (size[0] / 2 - 0.002)
            target_point = point + weight[frame] * (
                row[33:36] + box_rotation @ target_local - point
            )
            old_normal = rotation @ PALM_NORMALS[hand]
            target_normal = (
                old_normal * (1 - weight[frame])
                - sign * box_rotation[:, 0] * weight[frame]
            )
            target_normal /= np.linalg.norm(target_normal)
            q0 = row[section].copy()
            joints = list(range(15 + hand * 5, 20 + hand * 5))
            limits = model.jnt_range[joints]
            lower = np.maximum(limits[:, 0] - q0 + 1e-6, -0.6)
            upper = np.minimum(limits[:, 1] - q0 - 1e-6, 0.6)
            velocity = np.array(
                robot_contract("r1").velocity[14 + hand * 5 : 19 + hand * 5]
            )
            previous = result[max(0, frame - 1), section] - q0
            lower = np.maximum(lower, previous - velocity * 0.02 * 0.9)
            upper = np.minimum(upper, previous + velocity * 0.02 * 0.9)
            forearm = collision_geoms(model, side + "_elbow_link")
            box = model.geom("grip_box_surface").id
            baseline_penetration = min(
                mujoco.mj_geomDistance(model, data, g, box, 0.2, None)
                for g in forearm
            )

            def residual(
                delta,
                section=section,
                q0=q0,
                body=body,
                hand=hand,
                box=box,
                forearm=forearm,
                target_point=target_point,
                target_normal=target_normal,
                previous=previous,
                baseline_penetration=baseline_penetration,
            ):
                data.qpos[section] = q0 + delta
                mujoco.mj_kinematics(model, data)
                rotation = data.xmat[body].reshape(3, 3)
                actual_point = data.xpos[body] + rotation @ PALM_POINTS[hand]
                normal = rotation @ PALM_NORMALS[hand]
                gap = min(
                    mujoco.mj_geomDistance(model, data, g, box, 0.2, None)
                    for g in forearm
                )
                return np.r_[
                    (actual_point - target_point) / 0.001,
                    np.cross(normal, target_normal) / 0.02,
                    max(0, 0.5 - normal @ target_normal) / 0.02,
                    delta / 0.8,
                    (delta - previous) / 0.15,
                    max(0, min(-0.003, baseline_penetration) - gap) / 0.002,
                ]

            solution = least_squares(
                residual,
                np.clip(previous, lower + 1e-8, upper - 1e-8),
                bounds=(lower, upper),
                max_nfev=100,
                diff_step=1e-4,
                ftol=1e-8,
                xtol=1e-8,
                gtol=1e-8,
            )
            result[frame, section] = q0 + solution.x
            data.qpos[section] = result[frame, section]
            mujoco.mj_kinematics(model, data)
            rotation = data.xmat[body].reshape(3, 3)
            actual_point = data.xpos[body] + rotation @ PALM_POINTS[hand]
            normal = rotation @ PALM_NORMALS[hand]
            errors.append(
                [
                    frame,
                    hand,
                    weight[frame],
                    np.linalg.norm(actual_point - target_point),
                    np.degrees(
                        np.arccos(np.clip(normal @ target_normal, -1, 1))
                    ),
                ]
            )
    return result, np.asarray(errors)


def tighten(
    source,
    source_manifest,
    urdf,
    output,
    additional_closure_m,
    align_palms=False,
):
    if not 0 < additional_closure_m <= 0.02:
        raise ValueError("Additional inward displacement must be in (0, 2] cm")
    if output.exists():
        raise FileExistsError(output)
    metadata = json.loads(source_manifest.read_text())
    size = np.array(metadata["box"]["size_m"], dtype=float)
    size[0] -= 2 * additional_closure_m
    validate_size(size)
    with np.load(source, allow_pickle=False) as package:
        arrays = {key: package[key].copy() for key in package.files}
    original = np.concatenate(
        (arrays["joint_pos"], arrays["object_pos_w"], arrays["object_quat_w"]),
        axis=-1,
    )
    output.mkdir(parents=True)
    model = scene_model(
        urdf, output / "audit", size, metadata["box"]["mass_kg"]
    )
    adjusted, grip = close_arms(
        model,
        original,
        size,
        preload=0.002,
        max_correction=0.3,
        fixed_jacobian_step=1e-5,
    )
    normal_errors = None
    if align_palms:
        before_alignment = adjusted.copy()
        adjusted, normal_errors = align_palm_normals(
            model,
            adjusted,
            grip["active_weight"],
            size,
        )
        grip["arm_corrections_rad"] += (
            adjusted[:, 21:31] - before_alignment[:, 21:31]
        ).reshape(-1, 2, 5)
        data = mujoco.MjData(model)
        for frame, row in enumerate(adjusted):
            data.qpos[:] = row
            mujoco.mj_kinematics(model, data)
            grip["adjusted_gaps_m"][frame] = distances(model, data)
    prefix = metadata["provenance"]["standing_transition"]["prefix_frames"]
    np.testing.assert_array_equal(adjusted[:prefix], original[:prefix])
    np.testing.assert_array_equal(adjusted[:, :21], original[:, :21])
    np.testing.assert_array_equal(adjusted[:, 31:], original[:, 31:])
    audit = audit_motion(model, adjusted, prefix)
    gaps = grip["adjusted_gaps_m"][grip["carry_frames"]]
    passed = bool(
        audit["kinematic_checks_passed"]
        and gaps.max() < 0.003
        and gaps.min() > -0.004
    )
    report = dict(
        checks_passed=passed,
        source=str(source.resolve()),
        source_reference_sha256=fingerprint(source),
        source_manifest_sha256=fingerprint(source_manifest),
        robot_urdf_sha256=fingerprint(urdf),
        preparation_source_sha256=fingerprint(Path(__file__)),
        additional_inward_target_m_per_hand=additional_closure_m,
        training_box_size_m=size.tolist(),
        evaluation_box=metadata["evaluation_box"],
        standing_prefix_exact=True,
        nonarm_reference_exact=True,
        box_reference_exact=True,
        interaction_rewards=False,
        maximum_additional_arm_correction_rad=float(
            abs(adjusted[:, 21:31] - original[:, 21:31]).max()
        ),
        carry_clearance_range_m=[gaps.min(0).tolist(), gaps.max(0).tolist()],
        dynamics_validated=False,
        palm_normal_alignment=align_palms,
        **audit,
    )
    if normal_errors is not None:
        report.update(
            maximum_palm_target_error_m=float(normal_errors[:, 3].max()),
            maximum_palm_normal_error_deg=float(normal_errors[:, 4].max()),
        )
        np.savez_compressed(
            output / "palm_alignment_audit.npz", errors=normal_errors
        )
        passed &= bool(
            normal_errors[:, 3].max() < 0.003 and normal_errors[:, 4].max() < 5
        )
        report["checks_passed"] = passed
    atomic_json(output / "validation.json", report)
    np.savez_compressed(output / "grip_audit.npz", **grip)
    np.savez_compressed(
        output / "reference_50hz.npz",
        fps=arrays["fps"],
        joint_names=arrays["joint_names"],
        joint_pos=adjusted[:, :33],
        object_pos_w=arrays["object_pos_w"],
        object_quat_w=arrays["object_quat_w"],
    )
    if not passed:
        raise ValueError("Tighter reference failed its kinematic audit")
    result = prepare(
        output / "reference_50hz.npz",
        output / "dataset",
        "r1",
        size,
        metadata["box"]["mass_kg"],
        metadata["box"]["friction"],
        clip_name=next(iter(metadata["clips"])),
    )
    result["dataset_id"] = (
        metadata["dataset_id"] + f"_inward{additional_closure_m * 1000:g}mm"
    )
    if align_palms:
        result["dataset_id"] += "_aligned_palms"
    for key in ("box_axis_order", "evaluation_box"):
        result[key] = copy.deepcopy(metadata[key])
    for key in ("standing_transition", "stance_capture_sha256"):
        result["provenance"][key] = copy.deepcopy(metadata["provenance"][key])
    result["provenance"]["grip_finetune"] = report
    atomic_json(output / "dataset/manifest.json", result)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-reference", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--robot-urdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--additional-inward-mm", type=float, default=10)
    parser.add_argument("--align-palms", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            tighten(
                args.source_reference,
                args.source_manifest,
                args.robot_urdf,
                args.output,
                args.additional_inward_mm / 1000,
                args.align_palms,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
