"""Lower R1 grasp references with bounded body changes and fixed foot poses."""

import argparse
import copy
import inspect
import json
import shutil
from pathlib import Path

import h5py
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from holomotion.scripts.training.prepare_r1_centered_grasp import (
    read_reference,
)
from holomotion.scripts.training.prepare_r1_fixed_contacts import (
    GroundedContactEqualities,
    antisymmetric_vector,
)
from holomotion.scripts.training.prepare_r1_grasp_offset import (
    grasp_offset_weight,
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
from holomotion.src.deployment.supermimic_r1 import rotation_wxyz
from holomotion.src.env.reference_tracking.robot_contract import robot_contract
from holomotion.src.utils.artifacts import atomic_json, fingerprint


def fit(
    rows,
    model,
    weight,
    signs,
    outward,
    vertical,
    pelvis_bound,
    leg_bound,
    waist_bound,
    root_rotation_bound=0,
    approach_weight=None,
    outside_half_width=None,
    align_normals=False,
    foot_offsets=None,
):
    contacts = dict(
        active=np.ones((len(rows), 2), bool),
        object_points_local=np.zeros((len(rows), 2, 3)),
        object_normals_local=np.zeros((len(rows), 2, 3)),
        robot_points_local=PALM_POINTS,
        robot_normals_local=PALM_NORMALS,
    )
    eq = GroundedContactEqualities(model, contacts)
    indices = eq.q_indices
    result = rows.copy()
    rotating = root_rotation_bound > 0
    variables = len(indices) + 3 * rotating
    corrections = np.zeros((len(rows), variables))
    errors, anchors = [], []
    maximum_foot_error = np.zeros(2)
    limit = np.r_[
        [pelvis_bound] * 3, [leg_bound] * 12, waist_bound, [1.5] * 10
    ]
    scale = np.r_[[0.02] * 3, [0.3] * 12, [0.1, 0.2], [0.8] * 10]
    velocity = np.r_[
        [2.0] * 3, np.asarray(robot_contract("r1").velocity)[:24] * 0.98
    ]
    if rotating:
        limit = np.r_[limit, [root_rotation_bound] * 3]
        scale = np.r_[scale, [0.06] * 3]
        velocity = np.r_[velocity, [2.0] * 3]
    for frame in np.flatnonzero(weight > 0):
        row = rows[frame]
        eq.configure(row, frame)
        if foot_offsets is not None:
            for foot in range(2):
                eq.foot_positions[foot] += foot_offsets[frame, foot]
        q0 = row[indices]
        rotation = rotation_wxyz(row[36:40])
        original = [(p.copy(), n.copy()) for _, p, n, _, _ in eq.geometry(q0)]
        targets = [
            p
            + weight[frame]
            * rotation
            @ np.array([signs[h] * outward, 0, vertical])
            for h, (p, _) in enumerate(original)
        ]
        approach_strength = np.zeros(2)
        if approach_weight is not None:
            for hand, target in enumerate(targets):
                local = rotation.T @ (target - row[33:36])
                local_x = local[0]
                height_gate = float(smootherstep((0.245 - local[2]) / 0.08))
                depth_gate = float(
                    smootherstep((0.245 / 2 + 0.08 - abs(local[1])) / 0.08)
                )
                approach_strength[hand] = (
                    approach_weight[frame] * height_gate * depth_gate
                )
                outside_x = signs[hand] * max(
                    signs[hand] * local_x, outside_half_width
                )
                targets[hand] = (
                    target
                    + rotation[:, 0]
                    * (outside_x - local_x)
                    * approach_strength[hand]
                )
        normals = [n.copy() for _, n in original]
        if align_normals:
            normals = [
                n * (1 - approach_strength[h])
                - signs[h] * rotation[:, 0] * approach_strength[h]
                for h, n in enumerate(normals)
            ]
            if any(np.linalg.norm(n) < 1e-7 for n in normals):
                raise ValueError("Antipodal palm normals during approach")
            normals = [n / np.linalg.norm(n) for n in normals]
        base_rotation = Rotation.from_quat(row[[4, 5, 6, 3]])
        if rotating:
            q0 = np.r_[q0, np.zeros(3)]

        def orient(q):
            if rotating:
                eq.row[3:7] = (
                    Rotation.from_rotvec(q[27:]) * base_rotation
                ).as_quat()[[3, 0, 1, 2]]

        previous_delta = (
            corrections[frame - 1] if frame else np.zeros(variables)
        )
        previous_weight = weight[frame - 1] if frame else 0
        predicted = previous_delta * (
            min(1, weight[frame] / previous_weight) if previous_weight else 1
        )
        lower, upper = q0 - limit * weight[frame], q0 + limit * weight[frame]
        lower[3:27] = np.maximum(lower[3:27], model.jnt_range[1:25, 0] + 1e-7)
        upper[3:27] = np.minimum(upper[3:27], model.jnt_range[1:25, 1] - 1e-7)
        if frame:
            previous = result[frame - 1, indices].copy()
            previous[:3] = q0[:3] + previous_delta[:3]
            if rotating:
                previous = np.r_[previous, previous_delta[27:]]
            lower = np.maximum(lower, previous - velocity * 0.02)
            upper = np.minimum(upper, previous + velocity * 0.02)
        if np.any(lower >= upper):
            raise ValueError(
                f"Infeasible bounded body/velocity constraints at frame {frame}"
            )

        def residual(q):
            orient(q)
            values = []
            for h, point, normal, _, _ in eq.geometry(q[:27]):
                values.extend((point - targets[h]) / 0.001)
                values.extend(np.cross(normal, normals[h]) / 0.02)
                values.append(min(normal @ normals[h] - 0.5, 0) / 0.02)
            for foot, point, relative, _, _ in eq.foot_geometry(q[:27]):
                values.extend((point - eq.foot_positions[foot]) / 1e-6)
                values.extend(antisymmetric_vector(relative) / 1e-5)
            return np.r_[
                values,
                (q - q0) / scale * 0.008,
                (q - q0 - predicted) / scale * 0.02,
            ]

        def jacobian(q):
            orient(q)
            values = []
            for h, _, normal, jp, dn in eq.geometry(q[:27]):
                values.extend(jp / 0.001)
                values.extend(np.cross(dn.T, normals[h]).T / 0.02)
                values.append(
                    normals[h] @ dn / 0.02
                    if normal @ normals[h] < 0.5
                    else np.zeros(27)
                )
            for _, _, _, jp, jr in eq.foot_geometry(q[:27]):
                values.extend(jp / 1e-6)
                values.extend(jr / 1e-5)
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
            np.clip(q0 + predicted, lower + margin, upper - margin),
            jac=jacobian,
            bounds=(lower, upper),
            max_nfev=160,
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-9,
        )
        result[frame, indices] = solution.x[:27]
        corrections[frame] = solution.x - q0
        orient(solution.x)
        if rotating:
            result[frame, 3:7] = eq.row[3:7]
        maximum_foot_error = np.maximum(
            maximum_foot_error,
            np.asarray(eq.foot_errors(solution.x[:27])).max(0),
        )
        for h, p, n, _, _ in eq.geometry(solution.x[:27]):
            errors.append(
                [
                    frame,
                    h,
                    np.linalg.norm(p - targets[h]),
                    np.degrees(np.arccos(np.clip(n @ normals[h], -1, 1))),
                ]
            )
            anchors.append([frame, h, *(rotation.T @ (p - row[33:36]))])
    np.testing.assert_array_equal(result[weight == 0], rows[weight == 0])
    if not rotating:
        np.testing.assert_array_equal(result[:, 3:7], rows[:, 3:7])
    np.testing.assert_array_equal(result[:, 31:], rows[:, 31:])
    return (
        result,
        corrections,
        np.asarray(errors),
        np.asarray(anchors),
        maximum_foot_error,
    )


def build(
    source,
    urdf,
    output,
    *,
    vertical,
    outward=0,
    pelvis_bound=0.03,
    leg_bound=0.15,
    waist_bound=(0.08, 0.12),
    entry_ramp=0.3,
    root_rotation_bound=0,
    approach_clearance=None,
    close_duration=0.3,
    align_normals=False,
    foot_backoff=(0.0, 0.0),
):
    if (
        not np.isfinite(
            [
                vertical,
                outward,
                pelvis_bound,
                leg_bound,
                *waist_bound,
                root_rotation_bound,
                *foot_backoff,
            ]
        ).all()
        or not 0 < pelvis_bound <= 0.05
        or not 0 < leg_bound <= 0.25
        or min(waist_bound) <= 0
        or max(waist_bound) > 0.2
        or not -0.08 <= vertical <= 0
        or not 0 <= root_rotation_bound <= 0.06
        or min(foot_backoff) < 0
        or max(foot_backoff) > 0.05
    ):
        raise ValueError("Invalid bounded centering experiment")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    source_files = {
        Path(inspect.getfile(value)).resolve()
        for value in [
            fit,
            read_reference,
            GroundedContactEqualities,
            grasp_offset_weight,
            audit_motion,
            distances,
            scene_model,
            robot_contract,
        ]
    }
    repository = Path(__file__).resolve().parents[3]
    for path in source_files:
        target = output / "source_snapshot" / path.relative_to(repository)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    meta, name, rows, shard = read_reference(source)
    grasp = meta["provenance"]["upper_side_grasp"]
    weight = grasp_offset_weight(
        len(rows), grasp["timing"], entry_ramp_s=entry_ramp
    )
    forward = rotation_wxyz(rows[0, 3:7])[:, 0].copy()
    forward[2] = 0
    forward /= np.linalg.norm(forward)
    foot_offsets = (
        -weight[:, None, None]
        * np.asarray(foot_backoff)[None, :, None]
        * forward[None, None, :]
    )
    size = np.asarray(meta["box"]["size_m"], float)
    size[0] += 2 * outward
    if not 0 < size[0] < meta["evaluation_box"]["size_m"][0]:
        raise ValueError(
            "Training box width must match grasp and remain narrower than the real box"
        )
    model = scene_model(urdf, output / "audit", size, meta["box"]["mass_kg"])
    approach_weight = None
    outside_half_width = None
    if approach_clearance is not None:
        if (
            not np.isfinite([approach_clearance, close_duration]).all()
            or not 0 <= approach_clearance <= 0.03
            or not 0
            < close_duration
            < grasp["timing"]["closure_full_s"]
            - grasp["timing"]["closure_start_s"]
        ):
            raise ValueError("Invalid side approach interval")
        time = np.arange(len(rows)) * 0.02
        approach_weight = weight * (
            1
            - smootherstep(
                (time - (grasp["timing"]["closure_full_s"] - close_duration))
                / close_duration
            )
        )
        outside_half_width = (
            meta["evaluation_box"]["size_m"][0] / 2 + approach_clearance
        )
    result, corrections, errors, anchors, foot_error = fit(
        rows,
        model,
        weight,
        np.asarray(grasp["palm_side_signs"]),
        outward,
        vertical,
        pelvis_bound,
        leg_bound,
        waist_bound,
        root_rotation_bound,
        approach_weight,
        outside_half_width,
        align_normals,
        foot_offsets,
    )
    audit = audit_motion(
        model,
        result,
        meta["provenance"]["standing_transition"]["prefix_frames"],
    )
    time = np.arange(len(rows)) * 0.02
    held = (time >= grasp["timing"]["closure_full_s"] - 1e-9) & (
        time <= grasp["timing"]["release_start_s"] + 1e-9
    )
    data = mujoco.MjData(model)
    gaps = []
    for row in result[held]:
        data.qpos[:] = row
        mujoco.mj_kinematics(model, data)
        gaps.append(distances(model, data))
    gaps = np.asarray(gaps)
    active_anchors = anchors[held[anchors[:, 0].astype(int)]]
    prescribed = (
        errors[:, 0] * 0.02 <= grasp["timing"]["release_start_s"] + 1e-9
    )
    required_errors = errors[prescribed]
    consistent = bool(
        len(gaps) and (gaps >= -0.006).all() and (gaps <= 0.003).all()
    )
    report = dict(
        **audit,
        reference_clip=name,
        source_manifest=str(source.resolve()),
        source_sha256={
            str(p.resolve()): fingerprint(p)
            for p in [source, shard, urdf, *sorted(source_files)]
        },
        vertical_offset_m=vertical,
        outward_offset_per_hand_m=outward,
        timing=grasp["timing"],
        entry_ramp_s=entry_ramp,
        training_box_size_m=size.tolist(),
        evaluation_box_size_m=meta["evaluation_box"]["size_m"],
        matched_training_box_to_grasp=True,
        reference_closed_palm_gap_m=meta["box"]["size_m"][0]
        - 0.004
        + 2 * outward,
        training_grasp_contact_consistent=consistent,
        maximum_palm_error_m=float(errors[:, 2].max()),
        maximum_palm_normal_error_deg=float(errors[:, 3].max()),
        maximum_pre_release_palm_error_m=float(required_errors[:, 2].max()),
        maximum_pre_release_palm_normal_error_deg=float(
            required_errors[:, 3].max()
        ),
        point_tracking_gate_scope="Approach and complete grasp through planned touchdown and release start; release keeps joint limits, speed limits and fixed foot poses without an exact palm-offset target",
        maximum_foot_pose_error=foot_error.tolist(),
        pelvis_translation_bound_m=pelvis_bound,
        maximum_added_root_correction_m=abs(corrections[:, :3])
        .max(0)
        .tolist(),
        maximum_added_leg_correction_rad=abs(corrections[:, 3:15])
        .max(0)
        .tolist(),
        maximum_added_waist_correction_rad=abs(corrections[:, 15:17])
        .max(0)
        .tolist(),
        root_orientation_exact=root_rotation_bound == 0,
        root_rotation_bound_rad=root_rotation_bound,
        maximum_added_root_rotation_deg=float(
            np.degrees(np.linalg.norm(corrections[:, 27:], axis=1).max())
        )
        if root_rotation_bound
        else 0.0,
        maximum_added_root_translation_norm_m=float(
            np.linalg.norm(corrections[:, :3], axis=1).max()
        ),
        approach_clearance_m=approach_clearance,
        approach_close_duration_s=close_duration,
        palm_normals_aligned_during_approach=align_normals,
        foot_backoff_m_per_foot=list(foot_backoff),
        original_foot_positions_preserved=max(foot_backoff) == 0,
        foot_rotation_and_height_targets_preserved=True,
        approach_gated_by_reference_box_footprint=approach_weight is not None,
        head_and_object_exact=True,
        non_grasp_frames_exact=True,
        lower_body_reference_preserved=False,
        full_grasp_anchor_height_range_m=[
            float(active_anchors[:, 4].min()),
            float(active_anchors[:, 4].max()),
        ],
        closed_wrist_mesh_gap_min_m=gaps.min(0).tolist(),
        closed_wrist_mesh_gap_max_m=gaps.max(0).tolist(),
        interaction_rewards=False,
        dynamics_validated=False,
        training_started=False,
    )
    report["checks_passed"] = bool(
        audit["kinematic_checks_passed"]
        and consistent
        and report["maximum_pre_release_palm_error_m"] < 0.003
        and report["maximum_pre_release_palm_normal_error_deg"] < 5
        and foot_error[0] < 1e-5
        and foot_error[1] < 0.01
    )
    atomic_json(output / "validation.json", report)
    np.savez_compressed(
        output / "bounded_center_audit.npz",
        source_rows=rows,
        adjusted_rows=result,
        active_weight=weight,
        errors=errors,
        anchors_box_local=anchors,
        corrections=corrections,
        foot_target_offsets_world_m=foot_offsets,
    )
    if not report["checks_passed"]:
        raise ValueError(
            "Bounded full-grasp centering audit failed; no dataset written"
        )
    dataset = output / "dataset"
    dataset.mkdir()
    section = next(iter(meta["clips"].values()))
    selected = slice(section["start"], section["start"] + section["length"])
    with (
        h5py.File(shard) as src,
        h5py.File(dataset / "motions.h5", "w") as dst,
    ):
        for key in src:
            value = src[key][selected]
            if key == "ref_root_pos":
                value[:] = result[:, :3]
            elif key == "ref_root_rot":
                value[:] = result[:, [4, 5, 6, 3]]
            elif key == "ref_dof_pos":
                value[:, :24] = result[:, 7:31]
            dst.create_dataset(key, data=value, compression="gzip")
    packed = copy.deepcopy(meta)
    packed["box"]["size_m"] = size.tolist()
    packed["hdf5_shards"] = [dict(file="motions.h5")]
    packed["clips"][name].update(shard=0, start=0)
    packed["dataset_id"] += "_bounded_center"
    packed["provenance"]["phase_only_palm_offset"] = report
    atomic_json(dataset / "manifest.json", packed)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["source", "urdf", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--vertical", type=float, required=True)
    parser.add_argument("--outward", type=float, default=0)
    parser.add_argument("--pelvis-bound", type=float, default=0.03)
    parser.add_argument("--leg-bound", type=float, default=0.15)
    parser.add_argument(
        "--waist-bound", type=float, nargs=2, default=(0.08, 0.12)
    )
    parser.add_argument("--entry-ramp", type=float, default=0.3)
    parser.add_argument("--root-rotation-bound", type=float, default=0)
    parser.add_argument("--approach-clearance", type=float)
    parser.add_argument("--close-duration", type=float, default=0.3)
    parser.add_argument("--align-normals", action="store_true")
    parser.add_argument(
        "--foot-backoff", type=float, nargs=2, default=(0.0, 0.0)
    )
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                args.source,
                args.urdf,
                args.output,
                vertical=args.vertical,
                outward=args.outward,
                pelvis_bound=args.pelvis_bound,
                leg_bound=args.leg_bound,
                waist_bound=args.waist_bound,
                entry_ramp=args.entry_ramp,
                root_rotation_bound=args.root_rotation_bound,
                approach_clearance=args.approach_clearance,
                close_duration=args.close_duration,
                align_normals=args.align_normals,
                foot_backoff=args.foot_backoff,
            ),
            indent=2,
        )
    )
