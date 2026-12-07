"""Offset R1 palms during grasp, preserving all non-grasp reference frames."""

import argparse
import copy
import json
from pathlib import Path

import h5py
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from holomotion.scripts.training.prepare_r1_fixed_contacts import (
    GroundedContactEqualities,
    antisymmetric_vector,
)
from holomotion.scripts.training.prepare_r1_grip_finetune import (
    PALM_NORMALS,
    PALM_POINTS,
)
from holomotion.scripts.training.prepare_r1_stance_grip import (
    audit_motion,
    distances,
    scene_model,
    smootherstep,
)
from holomotion.scripts.training.prepare_supermimic_omomo import prepare
from holomotion.src.deployment.supermimic_r1 import rotation_wxyz
from holomotion.src.env.reference_tracking.robot_contract import robot_contract
from holomotion.src.utils.artifacts import atomic_json, fingerprint


def grasp_offset_weight(frames, timing, *, dt=0.02, entry_ramp_s=None):
    """Engage during grasp closure, before first physical contact can occur."""
    start, full, release, end = (
        float(timing[k])
        for k in (
            "closure_start_s",
            "closure_full_s",
            "release_start_s",
            "release_end_s",
        )
    )
    if not 0 <= start < full < release < end:
        raise ValueError("Invalid grasp interval or smoothing duration")
    ramp = full - start if entry_ramp_s is None else entry_ramp_s
    if not np.isfinite(ramp) or not 0 < ramp <= full - start + 1e-9:
        raise ValueError("Offset entry must finish during the grasp closure")
    time = np.arange(frames) * dt
    weight = smootherstep((time - start) / ramp)
    weight *= 1 - smootherstep((time - release) / (end - release))
    weight[(time <= start + 1e-9) | (time >= end - 1e-9)] = 0
    return weight


def solve_offset(
    rows,
    model,
    weight,
    signs,
    outward_m,
    vertical_m,
    root_rotation_bound_rad=0,
    align_grasp_normals=False,
    normal_alignment_end_frame=None,
    approach_weight=None,
    outside_half_width_m=None,
):
    """Fit shifted palm anchors and original normals with original foot poses."""
    contacts = dict(
        active=np.ones((len(rows), 2), dtype=bool),
        object_points_local=np.zeros((len(rows), 2, 3)),
        object_normals_local=np.zeros((len(rows), 2, 3)),
        robot_points_local=PALM_POINTS,
        robot_normals_local=PALM_NORMALS,
    )
    eq = GroundedContactEqualities(model, contacts)
    indices = eq.q_indices
    result = rows.copy()
    errors, anchors = [], []
    rotating = root_rotation_bound_rad > 0
    correction = np.zeros((len(rows), len(indices) + 3 * rotating))
    maximum_foot_error = np.zeros(2)
    # Bounds are relative to the already validated reference. Feet, head and
    # object plan stay fixed; modest grounded pelvis/waist motion aids reach.
    limit = np.r_[[0.06] * 3, [0.35] * 12, [0.12, 0.25], [1.5] * 10]
    scale = np.r_[[0.02] * 3, [0.3] * 12, [0.1, 0.2], [0.8] * 10]
    joint_velocity = np.asarray(robot_contract("r1").velocity)[:24]
    velocity = np.r_[[2.0] * 3, joint_velocity * 0.98]
    if rotating:
        limit = np.r_[limit, [root_rotation_bound_rad] * 3]
        scale = np.r_[scale, [0.06] * 3]
        velocity = np.r_[velocity, [2.0] * 3]
    for frame, row in enumerate(rows):
        if weight[frame] == 0:
            continue
        q0 = row[indices].copy()
        eq.configure(row, frame)
        rotation = rotation_wxyz(row[36:40])
        source = list(eq.geometry(q0))
        targets = [
            point
            + weight[frame]
            * rotation
            @ np.array([signs[hand] * outward_m, 0, vertical_m])
            for hand, point, _, _, _ in source
        ]
        if approach_weight is not None:
            for hand, target in enumerate(targets):
                local_x = (target - row[33:36]) @ rotation[:, 0]
                outside_x = signs[hand] * max(
                    signs[hand] * local_x, outside_half_width_m
                )
                targets[hand] = target + rotation[:, 0] * (
                    (outside_x - local_x) * approach_weight[frame]
                )
        normals = [normal.copy() for _, _, normal, _, _ in source]
        if align_grasp_normals and (
            normal_alignment_end_frame is None
            or frame <= normal_alignment_end_frame
        ):
            normals = [
                normal * (1 - weight[frame])
                - signs[hand] * rotation[:, 0] * weight[frame]
                for hand, normal in enumerate(normals)
            ]
            if any(np.linalg.norm(normal) < 1e-7 for normal in normals):
                raise ValueError("Antipodal palm normal during closure")
            normals = [normal / np.linalg.norm(normal) for normal in normals]
        base_rotation = Rotation.from_quat(row[[4, 5, 6, 3]])
        if rotating:
            q0 = np.r_[q0, np.zeros(3)]

        def orient(q):
            if rotating:
                eq.row[3:7] = (
                    Rotation.from_rotvec(q[27:]) * base_rotation
                ).as_quat()[[3, 0, 1, 2]]

        lower = q0 - limit * weight[frame]
        upper = q0 + limit * weight[frame]
        lower[3:27] = np.maximum(lower[3:27], model.jnt_range[1:25, 0] + 1e-7)
        upper[3:27] = np.minimum(upper[3:27], model.jnt_range[1:25, 1] - 1e-7)
        previous_delta = correction[frame - 1] if frame else np.zeros(len(q0))
        # Decay redundant-joint corrections with the release envelope too.
        previous_weight = weight[frame - 1] if frame else 0
        predicted_delta = previous_delta * (
            min(1.0, weight[frame] / previous_weight)
            if previous_weight > 0
            else 1.0
        )
        if frame:
            previous = result[frame - 1, indices]
            if rotating:
                previous = np.r_[previous, previous_delta[27:]]
            # Preserve the source root translation speed, constrain only the
            # added root displacement. Actual joint speeds remain bounded.
            root_previous = q0[:3] + previous_delta[:3]
            previous = np.r_[root_previous, previous[3:]]
            lower = np.maximum(lower, previous - velocity * 0.02)
            upper = np.minimum(upper, previous + velocity * 0.02)
        if np.any(lower >= upper):
            invalid = np.flatnonzero(lower >= upper)
            raise ValueError(
                f"Infeasible smooth offset bounds at frame {frame}: "
                f"indices={invalid.tolist()}, "
                f"gap={(lower[invalid] - upper[invalid]).tolist()}"
            )

        def residual(q):
            orient(q)
            values = []
            for hand, point, normal, _, _ in eq.geometry(q[:27]):
                values.extend((point - targets[hand]) / 0.001)
                values.extend(np.cross(normal, normals[hand]) / 0.02)
                values.append(min(normal @ normals[hand] - 0.5, 0) / 0.02)
            for foot, point, relative, _, _ in eq.foot_geometry(q[:27]):
                values.extend((point - eq.foot_positions[foot]) / 1e-5)
                values.extend(antisymmetric_vector(relative) / 1e-4)
            return np.r_[
                values,
                (q - q0) / scale * 0.008,
                (q - q0 - predicted_delta) / scale * 0.02,
            ]

        def jacobian(q):
            orient(q)
            values = []
            for hand, _, normal, jp, dn in eq.geometry(q[:27]):
                values.extend(jp / 0.001)
                values.extend(np.cross(dn.T, normals[hand]).T / 0.02)
                values.append(
                    normals[hand] @ dn / 0.02
                    if normal @ normals[hand] < 0.5
                    else np.zeros(27)
                )
            for _, _, _, jp, jr in eq.foot_geometry(q[:27]):
                values.extend(jp / 1e-5)
                values.extend(jr / 1e-4)
            linear = np.vstack(
                [
                    values,
                    np.diag(1 / scale)[:, :27] * 0.008,
                    np.diag(1 / scale)[:, :27] * 0.02,
                ]
            )
            if not rotating:
                return linear
            angular = []
            for k in range(27, 30):
                step = np.zeros(30)
                step[k] = 1e-6
                angular.append(
                    (residual(q + step) - residual(q - step)) / 2e-6
                )
            return np.c_[linear, np.asarray(angular).T]

        margin = np.minimum((upper - lower) / 4, 1e-10)
        solution = least_squares(
            residual,
            np.clip(q0 + predicted_delta, lower + margin, upper - margin),
            jac=jacobian,
            bounds=(lower, upper),
            max_nfev=160,
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
        )
        result[frame, indices] = solution.x[:27]
        correction[frame] = solution.x - q0
        orient(solution.x)
        if rotating:
            result[frame, 3:7] = eq.row[3:7]
        maximum_foot_error = np.maximum(
            maximum_foot_error,
            np.asarray(eq.foot_errors(solution.x[:27])).max(0),
        )
        for hand, point, normal, _, _ in eq.geometry(solution.x[:27]):
            errors.append(
                [
                    frame,
                    hand,
                    weight[frame],
                    np.linalg.norm(point - targets[hand]),
                    np.degrees(
                        np.arccos(np.clip(normal @ normals[hand], -1, 1))
                    ),
                ]
            )
            anchors.append([frame, hand, *(rotation.T @ (point - row[33:36]))])
    np.testing.assert_array_equal(result[weight == 0], rows[weight == 0])
    np.testing.assert_array_equal(result[:, 31:], rows[:, 31:])
    return (
        result,
        np.array(errors),
        np.array(anchors),
        correction,
        maximum_foot_error,
    )


def build(
    source,
    urdf,
    output,
    *,
    outward_m,
    vertical_m=0.0,
    root_rotation_bound_rad=0.0,
    entry_ramp_s=None,
    align_grasp_normals=False,
    match_training_box_width=False,
    approach_clearance_m=None,
    approach_close_duration_s=0.3,
):
    if (
        not np.isfinite([outward_m, vertical_m, root_rotation_bound_rad]).all()
        or not -0.03 <= outward_m <= 0.05
        or abs(vertical_m) > 0.05
        or not 0 <= root_rotation_bound_rad <= 0.15
    ):
        raise ValueError("Offset exceeds the bounded reference experiment")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(source.read_text())
    if metadata["robot"] != "r1" or len(metadata["clips"]) != 1:
        raise ValueError("Expected one validated R1 box clip")
    name, clip = next(iter(metadata["clips"].items()))
    shard = source.parent / metadata["hdf5_shards"][clip["shard"]]["file"]
    section = slice(clip["start"], clip["start"] + clip["length"])
    with h5py.File(shard) as stream:
        rows = np.c_[
            stream["ref_root_pos"][section],
            stream["ref_root_rot"][section][:, [3, 0, 1, 2]],
            stream["ref_dof_pos"][section],
            stream["object_pos_w"][section],
            stream["object_quat_w"][section],
        ].astype(float)
    grasp = metadata["provenance"]["upper_side_grasp"]
    if not grasp["checks_passed"]:
        raise ValueError("The original grasp reference failed validation")
    weight = grasp_offset_weight(
        len(rows), grasp["timing"], entry_ramp_s=entry_ramp_s
    )
    size = np.array(metadata["box"]["size_m"], dtype=float)
    if match_training_box_width:
        size[0] += 2 * outward_m
        if not 0 < size[0] < metadata["evaluation_box"]["size_m"][0]:
            raise ValueError(
                "Matched collision box must remain narrower than the real box"
            )
    approach_weight = None
    outside_half_width = None
    if approach_clearance_m is not None:
        if (
            not np.isfinite(approach_clearance_m)
            or not 0 <= approach_clearance_m <= 0.03
        ):
            raise ValueError("Invalid approach clearance")
        if (
            not np.isfinite(approach_close_duration_s)
            or not 0
            < approach_close_duration_s
            < grasp["timing"]["closure_full_s"]
            - grasp["timing"]["closure_start_s"]
        ):
            raise ValueError("Invalid side-approach closure duration")
        time = np.arange(len(rows)) * 0.02
        full = grasp["timing"]["closure_full_s"]
        approach_weight = weight * (
            1
            - smootherstep(
                (time - (full - approach_close_duration_s))
                / approach_close_duration_s
            )
        )
        outside_half_width = (
            metadata["evaluation_box"]["size_m"][0] / 2 + approach_clearance_m
        )
    model = scene_model(
        urdf,
        output / "audit",
        size,
        metadata["box"]["mass_kg"],
    )
    result, errors, anchors, correction, foot_error = solve_offset(
        rows,
        model,
        weight,
        np.asarray(grasp["palm_side_signs"]),
        outward_m,
        vertical_m,
        root_rotation_bound_rad,
        align_grasp_normals,
        int(round(grasp["timing"]["closure_full_s"] / 0.02)),
        approach_weight,
        outside_half_width,
    )
    prefix = metadata["provenance"]["standing_transition"]["prefix_frames"]
    audit = audit_motion(model, result, prefix)
    closed = weight == 1
    if approach_weight is not None:
        closed &= approach_weight == 0
    data = mujoco.MjData(model)
    mesh_gaps = []
    for row in result[closed]:
        data.qpos[:] = row
        mujoco.mj_kinematics(model, data)
        mesh_gaps.append(distances(model, data))
    mesh_gaps = np.asarray(mesh_gaps)
    contact_consistent = bool(
        len(mesh_gaps)
        and (mesh_gaps >= -0.006).all()
        and (mesh_gaps <= 0.003).all()
    )
    report = dict(
        **audit,
        outward_offset_per_hand_m=outward_m,
        vertical_offset_m=vertical_m,
        entry_ramp_s=entry_ramp_s,
        grasp_normals_aligned_during_entry=align_grasp_normals,
        baseline_training_box_size_m=metadata["box"]["size_m"],
        training_box_size_m=size.tolist(),
        matched_training_box_to_grasp=match_training_box_width,
        reference_closed_palm_gap_m=metadata["box"]["size_m"][0]
        - 0.004
        + 2 * outward_m,
        approach_clearance_m=approach_clearance_m,
        approach_close_duration_s=approach_close_duration_s,
        approach_close_end_s=grasp["timing"]["closure_full_s"],
        nominal_full_grasp_gap_change_m=2 * outward_m,
        maximum_palm_error_m=float(errors[:, 3].max()),
        maximum_palm_normal_error_deg=float(errors[:, 4].max()),
        maximum_foot_pose_error=foot_error.tolist(),
        maximum_added_root_correction_m=abs(correction[:, :3]).max(0).tolist(),
        maximum_added_waist_correction_rad=abs(correction[:, 15:17])
        .max(0)
        .tolist(),
        root_rotation_bound_rad=root_rotation_bound_rad,
        maximum_added_root_rotation_deg=float(
            np.degrees(np.linalg.norm(correction[:, 27:], axis=1).max())
        )
        if root_rotation_bound_rad
        else 0.0,
        non_grasp_frames_exact=True,
        head_and_object_exact=True,
        first_modified_frame=int(np.flatnonzero(weight)[0]),
        last_modified_frame=int(np.flatnonzero(weight)[-1]),
        full_offset_frames=int(np.count_nonzero(weight == 1)),
        timing=grasp["timing"],
        offset_schedule="Zero before grasp closure starts; C2 closure entry; original release fade; exactly zero after release",
        dynamics_validated=False,
        interaction_rewards=False,
        training_grasp_contact_consistent=contact_consistent,
        training_contact_gap_bounds_m=[-0.006, 0.003],
        closed_wrist_mesh_gap_min_m=mesh_gaps.min(0).tolist()
        if len(mesh_gaps)
        else None,
        closed_wrist_mesh_gap_max_m=mesh_gaps.max(0).tolist()
        if len(mesh_gaps)
        else None,
    )
    report["checks_passed"] = bool(
        audit["kinematic_checks_passed"]
        and report["maximum_palm_error_m"] < 0.003
        and report["maximum_palm_normal_error_deg"] < 5
        and foot_error[0] < 1e-5
        and foot_error[1] < 0.01
        and (not match_training_box_width or contact_consistent)
    )
    atomic_json(output / "validation.json", report)
    np.savez_compressed(
        output / "offset_audit.npz",
        active_weight=weight,
        approach_weight=approach_weight
        if approach_weight is not None
        else np.zeros_like(weight),
        errors=errors,
        anchors_box_local=anchors,
        corrections=correction,
        source_rows=rows,
        adjusted_rows=result,
    )
    if not report["checks_passed"]:
        raise ValueError(f"Phase-only offset IK failed: {report}")
    reference = output / "reference_50hz.npz"
    np.savez_compressed(
        reference,
        fps=50,
        joint_names=robot_contract("r1").joints,
        joint_pos=result[:, :33],
        object_pos_w=result[:, 33:36],
        object_quat_w=result[:, 36:40],
    )
    packed = prepare(
        reference,
        output / "dataset",
        "r1",
        size,
        metadata["box"]["mass_kg"],
        metadata["box"]["friction"],
        clip_name=name,
    )
    # The input HDF5 is already in the shared normalized frame. Avoid another
    # quaternion/yaw normalization changing untouched frames by roundoff.
    with h5py.File(output / "dataset/motions.h5", "r+") as stream:
        for key, value in {
            "ref_root_pos": result[:, :3],
            "ref_root_rot": result[:, [4, 5, 6, 3]],
            "ref_dof_pos": result[:, 7:33],
            "object_pos_w": result[:, 33:36],
            "object_quat_w": result[:, 36:40],
        }.items():
            stream[key][:] = value.astype(np.float32)
    for key in ("box_axis_order", "evaluation_box", "motion_imitation"):
        packed[key] = copy.deepcopy(metadata[key])
    packed["provenance"] = copy.deepcopy(metadata["provenance"])
    packed["provenance"]["phase_only_palm_offset"] = report
    packed["provenance"]["offset_input_sha256"] = {
        str(p.resolve()): fingerprint(p)
        for p in (source, shard, urdf, Path(__file__))
    }
    packed["dataset_id"] += "_phase_only_offset"
    atomic_json(output / "dataset/manifest.json", packed)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--robot-urdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--outward-m",
        type=float,
        required=True,
        help="Positive expands each hand; negative tightens each hand",
    )
    parser.add_argument("--vertical-m", type=float, default=0)
    parser.add_argument("--root-rotation-bound-rad", type=float, default=0)
    parser.add_argument("--entry-ramp-s", type=float)
    parser.add_argument("--align-grasp-normals", action="store_true")
    parser.add_argument("--match-training-box-width", action="store_true")
    parser.add_argument("--approach-clearance-m", type=float)
    parser.add_argument("--approach-close-duration-s", type=float, default=0.3)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                args.source_manifest,
                args.robot_urdf,
                args.output,
                outward_m=args.outward_m,
                vertical_m=args.vertical_m,
                root_rotation_bound_rad=args.root_rotation_bound_rad,
                entry_ramp_s=args.entry_ramp_s,
                align_grasp_normals=args.align_grasp_normals,
                match_training_box_width=args.match_training_box_width,
                approach_clearance_m=args.approach_clearance_m,
                approach_close_duration_s=args.approach_close_duration_s,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
