"""Compile scheduled outward palm offsets for an unchanged R1 ONNX policy."""

import argparse
import json
import shutil
from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from holomotion.scripts.evaluation.prepare_r1_control_offset import reference
from holomotion.scripts.training.prepare_r1_fixed_contacts import (
    ContactEqualities,
)
from holomotion.scripts.training.prepare_r1_grip_finetune import (
    PALM_NORMALS,
    PALM_POINTS,
)
from holomotion.scripts.training.prepare_r1_stance_grip import smootherstep
from holomotion.src.deployment.supermimic_r1 import OfflineActor, rotation_wxyz
from holomotion.src.utils.artifacts import atomic_json, fingerprint


def prepare(
    bundle, source, scene, output, approach_m, grip_m, fade_start, fade_end
):
    """Keep palm normals, root, legs, torso and the original policy reference."""
    values = np.array([approach_m, grip_m, fade_start, fade_end])
    if not np.isfinite(values).all() or not 0 <= grip_m <= approach_m <= 0.06:
        raise ValueError(
            "Require 0 <= grip opening <= approach opening <= 6 cm per hand"
        )
    cfg = json.loads((bundle / "manifest.json").read_text())
    if "kinematic_compensation" in cfg:
        raise ValueError(
            "Start from a bundle without an existing compensation"
        )
    rows = reference(source, cfg["reference_clip"]).astype(float)
    provenance = json.loads(source.read_text())["provenance"][
        "upper_side_grasp"
    ]
    timing = provenance["timing"]
    if not 1.9 < fade_start < fade_end <= timing["closure_full_s"]:
        raise ValueError("Approach opening must close before reference lift")
    dt = cfg["control_dt"]
    time = np.arange(len(rows)) * dt
    entry = smootherstep((time - 1.4) / 0.5)
    transition = smootherstep((time - fade_start) / (fade_end - fade_start))
    release = 1 - smootherstep(
        (time - timing["release_start_s"])
        / (timing["release_end_s"] - timing["release_start_s"])
    )
    shift = (
        entry * ((1 - transition) * approach_m + transition * grip_m) * release
    )
    shift[(time <= 1.4) | (time >= timing["release_end_s"])] = 0
    shift[shift < 1e-10] = 0
    if not np.any(shift > 0):
        raise ValueError("At least one nonzero offset is required")
    weight = shift / approach_m
    model = mujoco.MjModel.from_xml_path(str(scene.resolve()))
    contacts = dict(
        active=np.ones((len(rows), 2), bool),
        object_points_local=np.zeros((len(rows), 2, 3)),
        object_normals_local=np.zeros((len(rows), 2, 3)),
        robot_points_local=PALM_POINTS,
        robot_normals_local=PALM_NORMALS,
    )
    selected = np.arange(14, 24)
    eq = ContactEqualities(model, contacts, selected)
    indices = selected + 7
    limits = model.jnt_range[
        [model.joint(name).id for name in cfg["joint_names"][14:24]]
    ]
    delta = np.zeros((len(rows), 26))
    previous = np.zeros(10)
    errors = []
    signs = np.asarray(provenance["palm_side_signs"])
    for frame in np.flatnonzero(weight > 0):
        row = rows[frame]
        eq.configure(row, frame)
        q0 = row[indices]
        axis = rotation_wxyz(row[36:40])[:, 0]
        old = [(p.copy(), n.copy()) for _, p, n, _, _ in eq.geometry(q0)]
        desired = [
            p + signs[h] * axis * shift[frame] for h, (p, _) in enumerate(old)
        ]
        # Preserve the source pose if it sits on a joint bound; numerical
        # margins must not turn a smooth near-zero correction infeasible.
        lower = np.maximum(
            np.minimum(limits[:, 0], q0 - 1e-10), q0 - 0.65 * weight[frame]
        )
        upper = np.minimum(
            np.maximum(limits[:, 1], q0 + 1e-10), q0 + 0.65 * weight[frame]
        )

        def residual(q):
            values = []
            for hand, p, n, _, _ in eq.geometry(q):
                values.extend((p - desired[hand]) / 0.001)
                values.extend(np.cross(n, old[hand][1]) / 0.12)
                values.append(min(n @ old[hand][1] - 0.5, 0) / 0.12)
            return np.r_[values, (q - q0) * 2, (q - q0 - previous) * 5]

        def jacobian(q):
            values = []
            for hand, _, n, jp, dn in eq.geometry(q):
                values.extend(jp / 0.001)
                values.extend(np.cross(dn.T, old[hand][1]).T / 0.12)
                values.append(
                    old[hand][1] @ dn / 0.12
                    if n @ old[hand][1] < 0.5
                    else np.zeros(10)
                )
            return np.vstack([values, np.eye(10) * 2, np.eye(10) * 5])

        margin = np.minimum((upper - lower) / 4, 1e-10)
        result = least_squares(
            residual,
            np.clip(q0 + previous, lower + margin, upper - margin),
            jac=jacobian,
            bounds=(lower, upper),
            max_nfev=100,
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-9,
        )
        previous = result.x - q0
        delta[frame, selected] = previous
        for hand, p, n, _, _ in eq.geometry(result.x):
            errors.append(
                [
                    frame,
                    hand,
                    np.linalg.norm(p - desired[hand]),
                    np.degrees(np.arccos(np.clip(n @ old[hand][1], -1, 1))),
                ]
            )
    # Near straight elbows the independent IK solutions can switch branches.
    # Bound the correction's own rate, then re-audit the achieved palm poses.
    delta = gaussian_filter1d(delta, sigma=0.5, axis=0)
    inactive = weight == 0
    delta[inactive] = 0
    for _ in range(8):
        for frame in range(1, len(delta)):
            if not inactive[frame]:
                delta[frame] = np.clip(
                    delta[frame],
                    delta[frame - 1] - 0.06,
                    delta[frame - 1] + 0.06,
                )
        for frame in range(len(delta) - 2, -1, -1):
            if not inactive[frame]:
                delta[frame] = np.clip(
                    delta[frame],
                    delta[frame + 1] - 0.06,
                    delta[frame + 1] + 0.06,
                )
    errors = []
    for frame in np.flatnonzero(weight > 0):
        row = rows[frame]
        eq.configure(row, frame)
        axis = rotation_wxyz(row[36:40])[:, 0]
        original = [
            (p.copy(), n.copy()) for _, p, n, _, _ in eq.geometry(row[indices])
        ]
        for hand, p, n, _, _ in eq.geometry(
            row[indices] + delta[frame, selected]
        ):
            desired = original[hand][0] + signs[hand] * axis * shift[frame]
            errors.append(
                [
                    frame,
                    hand,
                    np.linalg.norm(p - desired),
                    np.degrees(
                        np.arccos(np.clip(n @ original[hand][1], -1, 1))
                    ),
                ]
            )
    velocity = np.gradient(delta, dt, axis=0)
    velocity[weight == 0] = 0
    errors = np.asarray(errors)
    audit = dict(
        source_bundle=str(bundle.resolve()),
        source_policy_sha256=fingerprint(bundle / "policy.onnx"),
        source_checkpoint_sha256=cfg["source_checkpoint_sha256"],
        input_sha256={
            str(p.resolve()): fingerprint(p)
            for p in [source, scene, Path(__file__)]
        },
        approach_outward_m_per_hand=approach_m,
        grip_outward_m_per_hand=grip_m,
        approach_start_s=1.4,
        approach_full_s=1.9,
        fade_start_s=fade_start,
        fade_end_s=fade_end,
        maximum_ik_position_error_m=float(errors[:, 2].max()),
        maximum_ik_normal_error_deg=float(errors[:, 3].max()),
        maximum_joint_offset_rad=float(abs(delta).max()),
        maximum_offset_rate_rad_s=float(abs(velocity).max()),
        maximum_offset_step_rad=float(abs(np.diff(delta, axis=0)).max()),
        lower_body_torso_head_offsets_exact_zero=bool(
            (delta[:, :14] == 0).all() and (delta[:, 24:] == 0).all()
        ),
        policy_weights_unchanged=True,
        phase_schedule_only=True,
        contact_detection=False,
        training_performed=False,
        robot_actions=False,
    )
    # This gate qualifies the geometric correction only, never physical grasping.
    audit["geometry_passed"] = bool(
        audit["maximum_ik_position_error_m"] <= 0.003
        and audit["maximum_ik_normal_error_deg"] <= 5
        and audit["maximum_offset_step_rad"] <= 0.08
        and audit["lower_body_torso_head_offsets_exact_zero"]
    )
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "offset_audit.json", audit)
    np.savez_compressed(
        output / "offset_audit.npz", outward_m_per_hand=shift, errors=errors
    )
    for mode in ["targets_only", "virtual_coordinates"]:
        path = output / mode
        path.mkdir()
        config = dict(cfg)
        for name in ["policy.onnx", "reference.npz", "root_rotation.npy"]:
            shutil.copyfile(bundle / name, path / name)
        name = "kinematic_offset.npz"
        np.savez_compressed(
            path / name,
            active_weight=weight,
            joint_pos_offset=delta,
            joint_vel_offset=velocity,
            root_rotation_transform=np.tile(np.eye(3), (len(rows), 1, 1)),
            gyro_offset=np.zeros((len(rows), 3)),
        )
        config["files"] = {
            n: fingerprint(path / n)
            for n in [
                "policy.onnx",
                "reference.npz",
                "root_rotation.npy",
                name,
            ]
        }
        config.update(
            simulation_passed=False,
            exported_simulation_passed=False,
            simulation_evaluation=None,
            real_robot_validated=False,
        )
        config["kinematic_compensation"] = dict(
            file=name,
            mode=mode,
            kind="scheduled_outward_palm_offset_v1",
            scope="arms",
            training_performed=False,
        )
        config["control_offset_provenance"] = audit
        atomic_json(path / "manifest.json", config)
        OfflineActor(path)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["bundle", "source", "scene", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--approach-m", type=float, required=True)
    parser.add_argument("--grip-m", type=float, default=0)
    parser.add_argument("--fade-start", type=float, default=2.35)
    parser.add_argument("--fade-end", type=float, default=2.94)
    args = parser.parse_args()
    print(json.dumps(prepare(**vars(args)), indent=2))
