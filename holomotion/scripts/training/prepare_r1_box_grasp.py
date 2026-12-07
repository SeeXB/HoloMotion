"""Apply the successful 003 grasp recipe to a named R1 box reference."""

import argparse
import copy
import json
from pathlib import Path

import h5py
import mujoco
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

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


def grasp_timing(clearance, dt=0.02, hold_s=0.5):
    """Infer the approach and release from this clip's planned box motion."""
    lifted = np.flatnonzero(clearance > 0.025)
    if not len(lifted) or clearance[-1] > 0.02:
        raise ValueError("Expected a complete pickup and placement reference")
    after = np.flatnonzero(
        (np.arange(len(clearance)) > lifted[-1]) & (clearance < 0.015)
    )
    if not len(after):
        raise ValueError("No planned controlled touchdown")
    first, touchdown = lifted[0] * dt, after[0] * dt
    full = first - 0.08
    start = max(hold_s, full - 1.1)
    release = touchdown + 0.02
    time = np.arange(len(clearance)) * dt
    weight = smootherstep((time - start) / (full - start))
    weight *= 1 - smootherstep((time - release) / 0.45)
    peak = int(np.argmax(clearance))
    descending = np.flatnonzero(
        (np.arange(len(clearance)) > peak)
        & (clearance < 0.5 * clearance.max())
    )
    placement_start = max(first, descending[0] * dt - 0.4)
    return weight, dict(
        closure_start_s=float(start),
        closure_full_s=float(full),
        first_reference_lift_s=float(first),
        touchdown_s=float(touchdown),
        release_start_s=float(release),
        release_end_s=float(release + 0.45),
        placement_offset_start_s=float(placement_start),
        placement_offset_end_s=float(touchdown + 0.08),
        reference_peak_clearance_m=float(clearance.max()),
    )


def retarget(
    rows, model, weight, signs, size, palm_height_m=0.04, inward_m=0.002
):
    """Preserve source feet while fitting both palm points and normals."""
    contacts = dict(
        active=np.ones((len(rows), 2), bool),
        object_points_local=np.zeros((len(rows), 2, 3)),
        object_normals_local=np.tile(
            np.c_[signs, np.zeros((2, 2))], (len(rows), 1, 1)
        ),
        robot_points_local=PALM_POINTS,
        robot_normals_local=PALM_NORMALS,
    )
    equalities = GroundedContactEqualities(model, contacts)
    indices = equalities.q_indices
    result = rows.copy()
    errors = []
    previous_delta = np.zeros(27)
    velocity = np.r_[
        [0.5] * 3, np.array(robot_contract("r1").velocity)[:24] * 0.9
    ]
    scale = np.r_[[0.08] * 3, [0.5] * 12, [0.2, 0.6], np.ones(10)]
    maximum_waist = np.zeros(2)
    maximum_root = np.zeros(3)
    maximum_foot_error = np.zeros(2)
    for frame, row in enumerate(rows):
        if weight[frame] < 1e-8 and np.linalg.norm(previous_delta) < 1e-6:
            continue
        q0 = row[indices]
        equalities.configure(row, frame)
        rotation = rotation_wxyz(row[36:40])
        points, normals = [], []
        for hand, point, normal, _, _ in equalities.geometry(q0):
            desired = row[33:36] + rotation @ np.array(
                [signs[hand] * (size[0] / 2 - inward_m), 0, palm_height_m]
            )
            points.append(
                point * (1 - weight[frame]) + desired * weight[frame]
            )
            direction = normal * (1 - weight[frame])
            direction -= signs[hand] * rotation[:, 0] * weight[frame]
            if np.linalg.norm(direction) < 1e-6:
                raise ValueError("Antipodal approach palm normals")
            normals.append(direction / np.linalg.norm(direction))
        lower = np.r_[q0[:3] - 0.12, model.jnt_range[1:25, 0] + 1e-6]
        upper = np.r_[q0[:3] + 0.12, model.jnt_range[1:25, 1] - 1e-6]
        lower[15:17] = np.maximum(lower[15:17], q0[15:17] - [0.2, 0.6])
        upper[15:17] = np.minimum(upper[15:17], q0[15:17] + [0.2, 0.6])
        if frame:
            previous = result[frame - 1, indices].copy()
            previous[:3] = q0[:3] + previous_delta[:3]
            lower = np.maximum(lower, previous - velocity * 0.02)
            upper = np.minimum(upper, previous + velocity * 0.02)

        def residual(
            q,
            points=points,
            normals=normals,
            q0=q0,
            previous_delta=previous_delta,
        ):
            values = []
            for hand, point, normal, _, _ in equalities.geometry(q):
                values.extend((point - points[hand]) / 0.001)
                values.extend(np.cross(normal, normals[hand]) / 0.02)
                values.append(min(normal @ normals[hand] - 0.5, 0) / 0.02)
            for foot, point, relative, _, _ in equalities.foot_geometry(q):
                values.extend((point - equalities.foot_positions[foot]) / 1e-5)
                values.extend(antisymmetric_vector(relative) / 1e-4)
            return np.r_[
                values,
                (q - q0) / scale * 0.005,
                (q - q0 - previous_delta) / scale * 0.02,
            ]

        def jacobian(q, normals=normals):
            values = []
            for hand, _, normal, jp, dn in equalities.geometry(q):
                values.extend(jp / 0.001)
                values.extend(np.cross(dn.T, normals[hand]).T / 0.02)
                values.append(
                    normals[hand] @ dn / 0.02
                    if normal @ normals[hand] < 0.5
                    else np.zeros(len(q))
                )
            for _, _, _, jp, jr in equalities.foot_geometry(q):
                values.extend(jp / 1e-5)
                values.extend(jr / 1e-4)
            return np.vstack(
                [values, np.diag(1 / scale) * 0.005, np.diag(1 / scale) * 0.02]
            )

        solution = least_squares(
            residual,
            np.clip(q0 + previous_delta, lower + 1e-9, upper - 1e-9),
            jac=jacobian,
            bounds=(lower, upper),
            max_nfev=120,
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-9,
        )
        result[frame, indices] = solution.x
        previous_delta = solution.x - q0
        maximum_waist = np.maximum(maximum_waist, abs(previous_delta[15:17]))
        maximum_root = np.maximum(maximum_root, abs(previous_delta[:3]))
        feet = np.asarray(equalities.foot_errors(solution.x))
        maximum_foot_error = np.maximum(maximum_foot_error, feet.max(0))
        for hand, point, normal, _, _ in equalities.geometry(solution.x):
            errors.append(
                [
                    frame,
                    hand,
                    weight[frame],
                    np.linalg.norm(point - points[hand]),
                    np.degrees(
                        np.arccos(np.clip(normal @ normals[hand], -1, 1))
                    ),
                ]
            )
    return (
        result,
        np.asarray(errors),
        maximum_waist,
        maximum_root,
        maximum_foot_error,
    )


def build(
    source,
    urdf,
    output,
    physical_rollout=None,
    *,
    palm_height_m=0.04,
    inward_m=0.002,
):
    if (
        not np.isfinite([palm_height_m, inward_m]).all()
        or not 0 <= inward_m <= 0.03
    ):
        raise ValueError("Invalid palm height or inward depth")
    metadata = json.loads(source.read_text())
    if metadata["robot"] != "r1" or len(metadata["clips"]) != 1:
        raise ValueError("Expected a single audited R1 box clip")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    name, clip = next(iter(metadata["clips"].items()))
    shard = source.parent / metadata["hdf5_shards"][clip["shard"]]["file"]
    section = slice(clip["start"], clip["start"] + clip["length"])
    with h5py.File(shard) as stream:
        robot = np.c_[
            stream["ref_root_pos"][section],
            stream["ref_root_rot"][section][:, [3, 0, 1, 2]],
            stream["ref_dof_pos"][section],
        ]
        object_pos = stream["object_pos_w"][section].astype(float)
        object_quat = stream["object_quat_w"][section].astype(float)
    rotations = np.array([rotation_wxyz(q) for q in object_quat])
    size = np.array([0.2245, 0.245, 0.27])
    clearance = object_pos[:, 2] - abs(rotations[:, 2]) @ (
        np.array(metadata["box"]["size_m"]) / 2
    )
    source_peak = float(clearance.max())
    if physical_rollout is not None:
        trace = torch.load(
            physical_rollout, map_location="cpu", weights_only=False
        )
        states, boxes = (
            np.asarray(trace["next_state"]),
            np.asarray(trace["box_state"]),
        )
        if states.shape != (len(robot) - 1, 65) or boxes.shape != (
            len(robot) - 1,
            7,
        ):
            raise ValueError(
                "Physical reference does not cover the entire clip"
            )
        actual_rotations = np.array([rotation_wxyz(q) for q in boxes[:, 3:]])
        physical_bottom = boxes[:, 2] - abs(actual_rotations[:, 2]) @ (
            np.array(metadata["evaluation_box"]["size_m"]) / 2
        )
        intended = clearance[1:] > 0.5 * clearance.max()
        if not (physical_bottom[intended] > 0.05).all():
            raise ValueError("Physical plan has a premature carry drop")
        for index, (state, box) in enumerate(
            zip(states, boxes, strict=True), 1
        ):
            actual = rotation_wxyz(state[3:7])
            reference = rotation_wxyz(robot[index, 3:7])
            delta = np.arctan2(reference[1, 0], reference[0, 0]) - np.arctan2(
                actual[1, 0], actual[0, 0]
            )
            c, s = np.cos(delta), np.sin(delta)
            rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            object_pos[index] = robot[index, :3] + rz @ (box[:3] - state[:3])
            object_pos[index, 2] = max(
                physical_bottom[index - 1], 0.001
            ) + abs(rotations[index, 2]) @ (size / 2)
        object_pos[1:] = savgol_filter(object_pos, 9, 3, axis=0)[1:]
        clearance = object_pos[:, 2] - abs(rotations[:, 2]) @ (size / 2)
    weight, timing = grasp_timing(clearance)
    object_pos[:, 2] = np.maximum(clearance, 0.001) + abs(rotations[:, 2]) @ (
        size / 2
    )
    prefix = metadata["provenance"]["standing_transition"]["prefix_frames"]
    prefix_end = prefix * 0.02
    time = np.arange(len(robot)) * 0.02
    approach_end = min(
        timing["first_reference_lift_s"] - 0.02, prefix_end + 0.7
    )
    approach = smootherstep(
        (time - prefix_end) / max(approach_end - prefix_end, 0.1)
    )
    object_pos = (
        object_pos[:1] * (1 - approach[:, None])
        + object_pos * approach[:, None]
    )
    away = object_pos[-1, :2] - robot[-1, :2]
    if np.linalg.norm(away) < 0.05:
        raise ValueError("Ambiguous final placement direction")
    away /= np.linalg.norm(away)
    placement = smootherstep(
        (time - timing["placement_offset_start_s"])
        / (
            timing["placement_offset_end_s"]
            - timing["placement_offset_start_s"]
        )
    )
    object_pos[:, :2] += placement[:, None] * away * 0.06
    original_robot = robot.copy()
    forward = rotation_wxyz(robot[0, 3:7])[:2, 0]
    forward /= np.linalg.norm(forward)
    clearance_bump = np.where(
        (time > 0.5) & (time < prefix_end),
        np.sin(np.pi * (time - 0.5) / (prefix_end - 0.5)) ** 2,
        0,
    )
    robot[:, :2] -= clearance_bump[:, None] * forward * 0.04
    rows = np.c_[robot, object_pos, object_quat]
    model = scene_model(
        urdf, output / "audit", size, metadata["box"]["mass_kg"]
    )
    data = mujoco.MjData(model)
    measured = []
    for frame in np.flatnonzero(clearance > 0.8 * clearance.max()):
        data.qpos[:] = rows[frame]
        mujoco.mj_kinematics(model, data)
        positions = []
        for hand, side in enumerate(("left", "right")):
            body = model.body(side + "_wrist_roll_link").id
            palm = (
                data.xpos[body]
                + data.xmat[body].reshape(3, 3) @ PALM_POINTS[hand]
            )
            positions.append(
                (palm - object_pos[frame]) @ rotations[frame, :, 0]
            )
        measured.append(positions)
    signs = np.sign(np.median(measured, axis=0))
    if not np.array_equal(np.sort(signs), [-1, 1]):
        raise ValueError("Hands are not on opposing box sides")
    result, errors, waist, root_correction, foot_error = retarget(
        rows, model, weight, signs, size, palm_height_m, inward_m
    )
    audit = audit_motion(model, result, prefix)
    active = errors[:, 2] > 0.99
    gaps = []
    for row in result[weight > 0.99]:
        data.qpos[:] = row
        mujoco.mj_kinematics(model, data)
        gaps.append(distances(model, data))
    gaps = np.asarray(gaps)
    passed = bool(
        audit["kinematic_checks_passed"]
        and errors[active, 3].max() < 0.003
        and errors[active, 4].max() < 5
        and foot_error[0] < 1e-5
        and foot_error[1] < 0.01
    )
    np.testing.assert_array_equal(result[:25, :33], original_robot[:25])
    np.testing.assert_array_equal(result[:, 31:33], original_robot[:, 31:33])
    report = dict(
        **audit,
        checks_passed=passed,
        timing=timing,
        maximum_active_palm_error_m=float(errors[active, 3].max()),
        maximum_active_normal_error_deg=float(errors[active, 4].max()),
        wrist_mesh_gap_range_m=[gaps.min(0).tolist(), gaps.max(0).tolist()],
        maximum_waist_correction_rad=waist.tolist(),
        maximum_root_correction_m=root_correction.tolist(),
        maximum_foot_pose_error=foot_error.tolist(),
        palm_box_local_yz_m=[0, palm_height_m],
        virtual_palm_inward_depth_m=inward_m,
        additional_inward_per_hand_m=inward_m - 0.002,
        palm_side_signs=signs.tolist(),
        prefix_root_clearance_bump_m=0.04,
        final_placement_away_m=0.06,
        original_stance_hold_exact=True,
        head_reference_exact=True,
        source_foot_poses_preserved=True,
        contact_points_replanned=True,
        source_reference_peak_clearance_m=source_peak,
        object_plan_source=(
            "Body-reanchored physical box path, source orientation"
            if physical_rollout
            else "Original reference box path"
        ),
        dynamics_validated=False,
        interaction_rewards=False,
    )
    atomic_json(output / "validation.json", report)
    np.savez_compressed(
        output / "palm_alignment_audit.npz",
        errors=errors,
        active_weight=weight,
    )
    if not passed:
        raise ValueError(f"Reference IK failed preflight: {report}")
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
    for key in ("box_axis_order", "evaluation_box"):
        packed[key] = copy.deepcopy(metadata[key])
    for key in ("standing_transition", "stance_capture_sha256"):
        packed["provenance"][key] = copy.deepcopy(metadata["provenance"][key])
    packed["provenance"]["upper_side_grasp"] = report
    inputs = [source, shard, urdf, Path(__file__)]
    if physical_rollout is not None:
        inputs.append(physical_rollout)
    packed["provenance"]["input_sha256"] = {
        str(p.resolve()): fingerprint(p) for p in inputs
    }
    packed["motion_imitation"] = dict(
        weight=4, position_std=0.05, orientation_std=0.2
    )
    packed["dataset_id"] += "_upper_side_grasp"
    atomic_json(output / "dataset/manifest.json", packed)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--robot-urdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical-rollout", type=Path)
    parser.add_argument("--palm-height-m", type=float, default=0.04)
    parser.add_argument("--inward-m", type=float, default=0.002)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                args.source_manifest,
                args.robot_urdf,
                args.output,
                args.physical_rollout,
                palm_height_m=args.palm_height_m,
                inward_m=args.inward_m,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
