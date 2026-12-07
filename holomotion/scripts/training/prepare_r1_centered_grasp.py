"""Fit grasp-only palm offsets while preserving the original lower body."""

import argparse
import copy
import json
from pathlib import Path

import h5py
import mujoco
import numpy as np
from scipy.optimize import least_squares

from holomotion.scripts.training.prepare_r1_fixed_contacts import (
    ContactEqualities,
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
)
from holomotion.src.deployment.supermimic_r1 import rotation_wxyz
from holomotion.src.env.reference_tracking.robot_contract import robot_contract
from holomotion.src.utils.artifacts import atomic_json, fingerprint


def read_reference(source):
    meta = json.loads(source.read_text())
    if meta.get("robot") != "r1" or len(meta["clips"]) != 1:
        raise ValueError("Require one original R1 task reference")
    name, clip = next(iter(meta["clips"].items()))
    shard = source.parent / meta["hdf5_shards"][clip["shard"]]["file"]
    with h5py.File(shard) as stream:
        section = slice(clip["start"], clip["start"] + clip["length"])
        rows = np.c_[
            stream["ref_root_pos"][section],
            stream["ref_root_rot"][section][:, [3, 0, 1, 2]],
            stream["ref_dof_pos"][section],
            stream["object_pos_w"][section],
            stream["object_quat_w"][section],
        ].astype(float)
    return meta, name, rows, shard


def fit_arms(
    rows,
    model,
    weight,
    signs,
    outward,
    vertical,
    normal_std=0.04,
    contact_interval=None,
):
    contacts = dict(
        active=np.ones((len(rows), 2), bool),
        object_points_local=np.zeros((len(rows), 2, 3)),
        object_normals_local=np.zeros((len(rows), 2, 3)),
        robot_points_local=PALM_POINTS,
        robot_normals_local=PALM_NORMALS,
    )
    selected = np.arange(14, 24)
    indices = selected + 7
    eq = ContactEqualities(model, contacts, selected)
    joint_ids = [model.joint(n).id for n in robot_contract("r1").joints[14:24]]
    limits = model.jnt_range[joint_ids]
    speed = np.asarray(robot_contract("r1").velocity)[14:24] * 0.02 * 0.98
    result = rows.copy()
    previous = np.zeros(10)
    errors, anchors, bounds_failures = [], [], []
    for f in np.flatnonzero(weight > 0):
        eq.configure(rows[f], f)
        q0 = rows[f, indices]
        r = rotation_wxyz(rows[f, 36:40])
        original = [(p.copy(), n.copy()) for _, p, n, _, _ in eq.geometry(q0)]
        targets = [
            (
                p
                + weight[f]
                * (r @ np.array([signs[h] * outward, 0.0, vertical])),
                n,
            )
            for h, (p, n) in enumerate(original)
        ]
        lower = np.maximum(limits[:, 0] + 1e-7, q0 - 1.2 * weight[f])
        upper = np.minimum(limits[:, 1] - 1e-7, q0 + 1.2 * weight[f])
        if f:
            lower = np.maximum(lower, result[f - 1, indices] - speed)
            upper = np.minimum(upper, result[f - 1, indices] + speed)
        if np.any(lower >= upper):
            bounds_failures.append(int(f))
            previous = np.zeros(10)
            continue

        contact_loss = contact_interval is not None and (
            contact_interval[0] - 1e-9
            <= f * 0.02
            <= contact_interval[1] + 1e-9
        )

        def mesh_residual(q):
            list(eq.geometry(q))
            gap = distances(model, eq.data)
            return (gap - np.clip(gap, -0.003, 0.0015)) / 0.0005

        def residual(q):
            values = []
            for h, p, n, _, _ in eq.geometry(q):
                values.extend((p - targets[h][0]) / 0.001)
                values.extend(np.cross(n, targets[h][1]) / normal_std)
                values.append(min(n @ targets[h][1] - 0.5, 0) / normal_std)
            return np.r_[
                values,
                (q - q0) * 0.02,
                (q - q0 - previous) * 0.03,
                mesh_residual(q) if contact_loss else [],
            ]

        def jacobian(q):
            values = []
            for h, _, n, jp, dn in eq.geometry(q):
                values.extend(jp / 0.001)
                values.extend(np.cross(dn.T, targets[h][1]).T / normal_std)
                values.append(
                    targets[h][1] @ dn / normal_std
                    if n @ targets[h][1] < 0.5
                    else np.zeros(10)
                )
            result = np.vstack([values, np.eye(10) * 0.02, np.eye(10) * 0.03])
            if contact_loss:
                mesh_jacobian = np.empty((2, 10))
                for joint in range(10):
                    step = np.zeros(10)
                    step[joint] = 1e-6
                    mesh_jacobian[:, joint] = (
                        mesh_residual(q + step) - mesh_residual(q - step)
                    ) / 2e-6
                result = np.vstack([result, mesh_jacobian])
            return result

        margin = np.minimum((upper - lower) / 4, 1e-10)
        solution = least_squares(
            residual,
            np.clip(q0 + previous, lower + margin, upper - margin),
            jac=jacobian,
            bounds=(lower, upper),
            max_nfev=120,
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-9,
        )
        result[f, indices] = solution.x
        previous = solution.x - q0
        for h, p, n, _, _ in eq.geometry(solution.x):
            errors.append(
                [
                    f,
                    h,
                    np.linalg.norm(p - targets[h][0]),
                    np.degrees(np.arccos(np.clip(n @ targets[h][1], -1, 1))),
                ]
            )
            anchors.append([f, h, *(r.T @ (p - rows[f, 33:36]))])
    preserved = np.r_[np.arange(21), np.arange(31, 40)]
    np.testing.assert_array_equal(result[:, preserved], rows[:, preserved])
    np.testing.assert_array_equal(result[weight == 0], rows[weight == 0])
    return result, np.asarray(errors), np.asarray(anchors), bounds_failures


def build(
    source,
    urdf,
    output,
    *,
    outward,
    vertical,
    entry_ramp=0.3,
    release_start=None,
    release_end=None,
    write_dataset=False,
    normal_std=0.04,
    mesh_contact_loss=False,
):
    if (
        not np.isfinite([outward, vertical, normal_std]).all()
        or normal_std <= 0
    ):
        raise ValueError("Offsets must be finite")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose empty output")
    output.mkdir(parents=True, exist_ok=True)
    meta, name, rows, shard = read_reference(source)
    original = meta["provenance"]["upper_side_grasp"]
    timing = dict(original["timing"])
    if release_start is not None:
        timing["release_start_s"] = release_start
    if release_end is not None:
        timing["release_end_s"] = release_end
    weight = grasp_offset_weight(len(rows), timing, entry_ramp_s=entry_ramp)
    size = np.asarray(meta["box"]["size_m"], float)
    size[0] += 2 * outward
    if not 0 < size[0] < meta["evaluation_box"]["size_m"][0]:
        raise ValueError("Training collision box must remain narrow")
    model = scene_model(urdf, output / "audit", size, meta["box"]["mass_kg"])
    result, errors, anchors, failed = fit_arms(
        rows,
        model,
        weight,
        np.asarray(original["palm_side_signs"]),
        outward,
        vertical,
        normal_std,
        (
            original["timing"]["closure_full_s"],
            original["timing"]["release_start_s"],
        )
        if mesh_contact_loss
        else None,
    )
    max_error = float(errors[:, 2].max())
    max_angle = float(errors[:, 3].max())
    anchor_frames = anchors[:, 0].astype(int)
    full = (weight[anchor_frames] == 1) & (
        anchor_frames * 0.02 >= original["timing"]["closure_full_s"] - 1e-9
    )
    core_height = anchors[full, 4]
    motion_audit = audit_motion(
        model,
        result,
        meta["provenance"]["standing_transition"]["prefix_frames"],
    )
    held = (np.arange(len(rows)) * 0.02 >= timing["closure_full_s"]) & (
        np.arange(len(rows)) * 0.02 <= original["timing"]["release_start_s"]
    )
    data = mujoco.MjData(model)
    gaps = []
    for row in result[held]:
        data.qpos[:] = row
        mujoco.mj_kinematics(model, data)
        gaps.append(distances(model, data))
    gaps = np.asarray(gaps)
    contact_consistent = bool(
        len(gaps) and (gaps >= -0.006).all() and (gaps <= 0.003).all()
    )
    report = dict(
        **motion_audit,
        reference_clip=name,
        source_manifest=str(source.resolve()),
        source_sha256={
            str(p.resolve()): fingerprint(p)
            for p in [source, shard, urdf, Path(__file__)]
        },
        outward_offset_per_hand_m=outward,
        vertical_offset_m=vertical,
        normal_residual_std_rad=normal_std,
        mesh_contact_loss=mesh_contact_loss,
        timing=timing,
        original_grasp_timing=original["timing"],
        entry_ramp_s=entry_ramp,
        centering_fades_during_placement=release_start is not None,
        baseline_training_box_size_m=meta["box"]["size_m"],
        training_box_size_m=size.tolist(),
        evaluation_box_size_m=meta["evaluation_box"]["size_m"],
        maximum_palm_error_m=max_error,
        maximum_normal_error_deg=max_angle,
        failed_bound_frames=failed,
        full_grasp_anchor_height_range_m=[
            float(core_height.min()),
            float(core_height.max()),
        ]
        if len(core_height)
        else None,
        lower_body_root_head_object_exact=True,
        non_grasp_frames_exact=True,
        first_modified_frame=int(np.flatnonzero(weight)[0]),
        last_modified_frame=int(np.flatnonzero(weight)[-1]),
        joint_velocity_limit_fraction=float(
            (
                abs(np.diff(result[:, 21:31], axis=0))
                / 0.02
                / np.asarray(robot_contract("r1").velocity)[14:24]
            ).max()
        ),
        dynamics_validated=False,
        training_started=False,
        interaction_rewards=False,
        matched_training_box_to_grasp=True,
        reference_closed_palm_gap_m=meta["box"]["size_m"][0]
        - 0.004
        + 2 * outward,
        training_grasp_contact_consistent=contact_consistent,
        closed_wrist_mesh_gap_min_m=gaps.min(0).tolist()
        if len(gaps)
        else None,
        closed_wrist_mesh_gap_max_m=gaps.max(0).tolist()
        if len(gaps)
        else None,
    )
    report["kinematic_checks_passed"] = bool(
        motion_audit["kinematic_checks_passed"]
        and not failed
        and max_error < 0.003
        and max_angle < 5.0
    )
    report["checks_passed"] = (
        report["kinematic_checks_passed"] and contact_consistent
    )
    np.savez_compressed(
        output / "arms_center_audit.npz",
        source_rows=rows,
        adjusted_rows=result,
        active_weight=weight,
        errors=errors,
        anchors_box_local=anchors,
    )
    atomic_json(output / "validation.json", report)
    if write_dataset:
        if not report["checks_passed"]:
            raise ValueError(
                "Arm reference audit failed; dataset was not written"
            )
        dataset = output / "dataset"
        dataset.mkdir()
        section = next(iter(meta["clips"].values()))
        selected = slice(
            section["start"], section["start"] + section["length"]
        )
        with (
            h5py.File(shard) as src,
            h5py.File(dataset / "motions.h5", "w") as dst,
        ):
            expected = {
                "ref_root_pos",
                "ref_root_rot",
                "ref_dof_pos",
                "object_pos_w",
                "object_quat_w",
            }
            if set(src) != expected:
                raise ValueError(
                    "Unexpected reference arrays require an explicit conversion"
                )
            for key in src:
                value = src[key][selected]
                if key == "ref_dof_pos":
                    value[:, 14:24] = result[:, 21:31].astype(value.dtype)
                dst.create_dataset(key, data=value, compression="gzip")
        packed = copy.deepcopy(meta)
        packed["box"]["size_m"] = size.tolist()
        packed["hdf5_shards"] = [dict(file="motions.h5")]
        packed["clips"][name].update(shard=0, start=0)
        packed["dataset_id"] += "_arms_only_adjusted"
        packed["provenance"]["phase_only_palm_offset"] = report
        packed["provenance"]["arms_only_reference"] = dict(
            source_manifest=str(source.resolve()),
            source_manifest_sha256=fingerprint(source),
            lower_body_root_head_object_exact=True,
            centering_fades_during_placement=release_start is not None,
        )
        atomic_json(dataset / "manifest.json", packed)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["source", "urdf", "output"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--outward", type=float, required=True)
    p.add_argument("--vertical", type=float, default=-0.04)
    p.add_argument("--entry-ramp", type=float, default=0.3)
    p.add_argument("--release-start", type=float)
    p.add_argument("--release-end", type=float)
    p.add_argument("--write-dataset", action="store_true")
    p.add_argument("--normal-std", type=float, default=0.04)
    p.add_argument("--mesh-contact-loss", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            build(
                a.source,
                a.urdf,
                a.output,
                outward=a.outward,
                vertical=a.vertical,
                entry_ramp=a.entry_ramp,
                release_start=a.release_start,
                release_end=a.release_end,
                write_dataset=a.write_dataset,
                normal_std=a.normal_std,
                mesh_contact_loss=a.mesh_contact_loss,
            ),
            indent=2,
        )
    )
