"""Retarget a physically realized box path to upper-side palm anchors."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

from holomotion.scripts.training.prepare_r1_fixed_contacts import (
    ContactEqualities,
)
from holomotion.scripts.training.prepare_r1_grip_finetune import (
    PALM_NORMALS,
    PALM_POINTS,
)
from holomotion.scripts.training.prepare_r1_stance_grip import (
    audit_motion,
    scene_model,
    smootherstep,
)
from holomotion.scripts.training.prepare_supermimic_omomo import (
    prepare as prepare_dataset,
)
from holomotion.src.deployment.supermimic_r1 import rotation_wxyz
from holomotion.src.env.reference_tracking.robot_contract import robot_contract
from holomotion.src.utils.artifacts import fingerprint


def prepare_upper_grasp(
    source_manifest, physical_rollout, physical_report, urdf, out
):
    """Prepare the 476-frame 003 plan for separate physical validation."""
    metadata = json.loads(source_manifest.read_text())
    if list(metadata["clips"]) != ["sub3_largebox_003"]:
        raise ValueError("Expected the single aligned-palm 003 source clip")
    clip = metadata["clips"]["sub3_largebox_003"]
    if clip["start"] != 0 or clip["length"] != 476:
        raise ValueError(
            "Expected the measured 125-frame prefix and 476-frame 003"
        )
    np.testing.assert_allclose(
        metadata["box"]["size_m"], [0.2245, 0.245, 0.27]
    )
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose an empty output directory")
    out.mkdir(parents=True, exist_ok=True)
    with h5py.File(
        source_manifest.parent / metadata["hdf5_shards"][0]["file"]
    ) as stream:
        raw = np.c_[
            stream["ref_root_pos"][:],
            stream["ref_root_rot"][:][:, [3, 0, 1, 2]],
            stream["ref_dof_pos"][:],
        ]
        object_quat = stream["object_quat_w"][:]
    trace = torch.load(
        physical_rollout, map_location="cpu", weights_only=False
    )
    states, boxes = trace["next_state"].numpy(), trace["box_state"].numpy()
    if states.shape != (475, 65) or boxes.shape != (475, 7):
        raise ValueError("Expected one complete 475-step physical 003 trace")
    prior = json.loads(physical_report.read_text())
    object_pos = np.zeros((len(raw), 3))
    object_pos[0] = prior["box_profile"]["initial_box_center_m"][0]
    size = np.array([0.2245, 0.245, 0.27])
    for i, (state, box) in enumerate(zip(states, boxes, strict=True)):
        frame = i + 1
        actual = rotation_wxyz(state[3:7])
        reference = rotation_wxyz(raw[frame, 3:7])
        yaw = np.arctan2(reference[1, 0], reference[0, 0]) - np.arctan2(
            actual[1, 0], actual[0, 0]
        )
        c, s = np.cos(yaw), np.sin(yaw)
        rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        object_pos[frame] = raw[frame, :3] + rz @ (box[:3] - state[:3])
        physical_bottom = box[2] - abs(rotation_wxyz(box[3:])[2]) @ (
            np.array([0.305, 0.245, 0.27]) / 2
        )
        object_pos[frame, 2] = max(0.0, physical_bottom) + abs(
            rotation_wxyz(object_quat[frame])[2]
        ) @ (size / 2)
    object_pos[1:] = savgol_filter(object_pos, 9, 3, axis=0)[1:]
    for frame in range(len(raw)):
        object_pos[frame, 2] = max(
            object_pos[frame, 2],
            abs(rotation_wxyz(object_quat[frame])[2]) @ (size / 2),
        )
    away = object_pos[-1, :2] - raw[-1, :2]
    away /= np.linalg.norm(away)
    time = np.arange(len(raw)) * 0.02
    approach = smootherstep((time - 2.5) / 0.7)
    object_pos = (
        object_pos[:1] * (1 - approach[:, None])
        + object_pos * approach[:, None]
    )
    object_pos[:, :2] += (
        smootherstep((time - 6.4) / 1.1)[:, None] * away * 0.06
    )
    weight = smootherstep((time - 2.5) / 1.1) * (
        1 - smootherstep((time - 7.55) / 0.75)
    )
    forward = rotation_wxyz(raw[0, 3:7])[:2, 0]
    forward /= np.linalg.norm(forward)
    prefix_clearance = np.where(
        (time > 0.5) & (time < 2.5), np.sin(np.pi * (time - 0.5) / 2) ** 2, 0
    )
    raw[:, :2] -= prefix_clearance[:, None] * forward * 0.04
    rows = np.c_[raw, object_pos, object_quat]
    model = scene_model(urdf, out / "audit", size, 0.1)
    selected = np.arange(12, 24)
    contacts = dict(
        active=np.ones((len(raw), 2), bool),
        object_points_local=np.zeros((len(raw), 2, 3)),
        object_normals_local=np.tile(
            [[1.0, 0, 0], [-1.0, 0, 0]], (len(raw), 1, 1)
        ),
        robot_points_local=PALM_POINTS,
        robot_normals_local=PALM_NORMALS,
    )
    eq = ContactEqualities(model, contacts, selected)
    result = rows.copy()
    errors = []
    maximum_waist = np.zeros(2)
    previous_delta = np.zeros(12)
    velocity = np.array(robot_contract("r1").velocity)[selected]
    scale = np.r_[[0.2, 0.6], np.ones(10)]
    for frame, row in enumerate(rows):
        q0 = row[selected + 7]
        if weight[frame] < 1e-8 and np.linalg.norm(previous_delta) < 1e-6:
            continue
        eq.configure(row, frame)
        source_geometry = list(eq.geometry(q0))
        rotation = rotation_wxyz(row[36:40])
        target_points, target_normals = [], []
        for hand, point, normal, _, _ in source_geometry:
            sign = 1 if hand == 0 else -1
            desired_point = row[33:36] + rotation @ np.array(
                [sign * (size[0] / 2 - 0.002), 0, 0.04]
            )
            target_points.append(
                point * (1 - weight[frame]) + desired_point * weight[frame]
            )
            target = (
                normal * (1 - weight[frame])
                - sign * rotation[:, 0] * weight[frame]
            )
            target_normals.append(target / np.linalg.norm(target))
        lower = model.jnt_range[selected + 1, 0] + 1e-6
        upper = model.jnt_range[selected + 1, 1] - 1e-6
        lower[:2] = np.maximum(lower[:2], q0[:2] - [0.2, 0.6])
        upper[:2] = np.minimum(upper[:2], q0[:2] + [0.2, 0.6])
        if frame:
            previous_q = result[frame - 1, selected + 7]
            lower = np.maximum(lower, previous_q - velocity * 0.02 * 0.9)
            upper = np.minimum(upper, previous_q + velocity * 0.02 * 0.9)

        def residual(
            q,
            target_points=target_points,
            target_normals=target_normals,
            q0=q0,
            previous_delta=previous_delta,
        ):
            values = []
            for hand, point, normal, _, _ in eq.geometry(q):
                values.extend((point - target_points[hand]) / 0.001)
                values.extend(np.cross(normal, target_normals[hand]) / 0.02)
                values.append(
                    min(normal @ target_normals[hand] - 0.5, 0) / 0.02
                )
            return np.r_[
                values,
                (q - q0) / scale * 0.005,
                (q - q0 - previous_delta) / scale * 0.02,
            ]

        def jacobian(q, target_normals=target_normals):
            values = []
            for hand, _point, normal, jp, dn in eq.geometry(q):
                values.extend(jp / 0.001)
                values.extend(np.cross(dn.T, target_normals[hand]).T / 0.02)
                values.append(
                    target_normals[hand] @ dn / 0.02
                    if normal @ target_normals[hand] < 0.5
                    else np.zeros(len(q))
                )
            return np.vstack(
                [values, np.diag(1 / scale) * 0.005, np.diag(1 / scale) * 0.02]
            )

        seed = np.clip(q0 + previous_delta, lower + 1e-9, upper - 1e-9)
        solution = least_squares(
            residual,
            seed,
            jac=jacobian,
            bounds=(lower, upper),
            max_nfev=120,
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-9,
        )
        result[frame, selected + 7] = solution.x
        previous_delta = solution.x - q0
        maximum_waist = np.maximum(maximum_waist, abs(previous_delta[:2]))
        for hand, point, normal, _, _ in eq.geometry(solution.x):
            errors.append(
                [
                    frame,
                    hand,
                    weight[frame],
                    np.linalg.norm(point - target_points[hand]),
                    np.degrees(
                        np.arccos(
                            np.clip(normal @ target_normals[hand], -1, 1)
                        )
                    ),
                ]
            )
    errors = np.asarray(errors)
    audit = audit_motion(model, result, 125)
    if not audit["kinematic_checks_passed"]:
        raise ValueError(f"Upper-grasp reference failed preflight: {audit}")
    core = errors[(errors[:, 0] >= 190) & (errors[:, 0] <= 350)]
    report = dict(
        **audit,
        maximum_point_error_m=float(errors[:, 3].max()),
        maximum_normal_error_deg=float(errors[:, 4].max()),
        core_point_error_m=float(core[:, 3].max()),
        core_normal_error_deg=float(core[:, 4].max()),
        maximum_waist_correction_rad=maximum_waist.tolist(),
        grip_box_local_yz_m=[0, 0.04],
        object_reference=(
            "Body-reanchored successful PhysX object XY and measured "
            "bottom clearance; no object replay in physics"
        ),
        final_placement_away_from_body_m=0.06,
        dynamics_validated=False,
    )
    (out / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        out / "alignment_audit.npz", errors=errors, active_weight=weight
    )
    np.savez_compressed(
        out / "reference_50hz.npz",
        fps=50,
        joint_names=robot_contract("r1").joints,
        joint_pos=result[:, :33],
        object_pos_w=result[:, 33:36],
        object_quat_w=result[:, 36:40],
    )
    metadata = prepare_dataset(
        out / "reference_50hz.npz", out / "dataset", "r1", size, 0.1
    )
    prior_metadata = json.loads(source_manifest.read_text())
    for key in ("box_axis_order", "evaluation_box"):
        metadata[key] = prior_metadata[key]
    for key in ("standing_transition", "stance_capture_sha256"):
        metadata["provenance"][key] = prior_metadata["provenance"][key]
    metadata["provenance"]["upper_grasp"] = report
    metadata["provenance"]["upper_grasp_inputs_sha256"] = {
        str(path.resolve()): fingerprint(path)
        for path in (
            source_manifest,
            physical_rollout,
            physical_report,
            urdf,
            Path(__file__),
        )
    }
    metadata["motion_imitation"] = dict(
        weight=4, position_std=0.05, orientation_std=0.2
    )
    metadata["dataset_id"] += "_upper_grasp_physref"
    (out / "dataset/manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-manifest", type=Path, required=True)
    p.add_argument("--physical-rollout", type=Path, required=True)
    p.add_argument("--physical-report", type=Path, required=True)
    p.add_argument("--robot-urdf", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report = prepare_upper_grasp(
        a.source_manifest,
        a.physical_rollout,
        a.physical_report,
        a.robot_urdf,
        a.output,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
