"""Bind a grasp-only execution correction to unchanged final policy weights."""

import argparse
import copy
import json
import shutil
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from holomotion.src.utils.artifacts import atomic_json, fingerprint


def reference(path, clip):
    meta = json.loads(path.read_text())
    c = meta["clips"][clip]
    with h5py.File(path.parent / meta["hdf5_shards"][c["shard"]]["file"]) as f:
        s = slice(c["start"], c["start"] + c["length"])
        return np.c_[
            f["ref_root_pos"][s],
            f["ref_root_rot"][s][:, [3, 0, 1, 2]],
            f["ref_dof_pos"][s],
            f["object_pos_w"][s],
            f["object_quat_w"][s],
        ]


def angular_velocity(rotation, dt):
    out = np.zeros((len(rotation), 3))
    out[1:-1] = Rotation.from_matrix(
        rotation[2:] @ rotation[:-2].transpose(0, 2, 1)
    ).as_rotvec() / (2 * dt)
    out[0], out[-1] = out[1], out[-2]
    return out


def prepare(bundle, source, target, audit, output, mode, scope="arms"):
    cfg = json.loads((bundle / "manifest.json").read_text())
    clip = cfg["reference_clip"]
    old = reference(source, clip)
    new = reference(target, clip)
    if old.shape != new.shape:
        raise ValueError("Offset must preserve the complete motion timeline")
    with np.load(audit, allow_pickle=False) as a:
        weight = a["active_weight"].copy()
    inactive = weight == 0
    np.testing.assert_array_equal(old[inactive], new[inactive])
    np.testing.assert_array_equal(old[:, 31:], new[:, 31:])
    dt = cfg["control_dt"]
    dq = new[:, 7:33].astype(float) - old[:, 7:33]
    diagnostic = dict(scope=scope)
    if scope == "arms":
        from holomotion.scripts.evaluation.r1_arm_offset import compile_arms

        dq, diagnostic = compile_arms(
            old, new, weight, audit.parent / "audit/scene.xml"
        )
    dqd = np.gradient(dq, dt, axis=0)
    ro = Rotation.from_quat(old[:, [4, 5, 6, 3]]).as_matrix()
    rn = Rotation.from_quat(new[:, [4, 5, 6, 3]]).as_matrix()
    b = rn.transpose(0, 2, 1) @ ro
    gyro = np.einsum(
        "bij,bj->bi",
        ro.transpose(0, 2, 1),
        angular_velocity(ro, dt) - angular_velocity(rn, dt),
    )
    b[inactive] = np.eye(3)
    dq[inactive] = 0
    dqd[inactive] = 0
    gyro[inactive] = 0
    # Keep identical orientations bit-exact, including the no-rotation 032 case.
    identical = (old[:, 3:7] == new[:, 3:7]).all(1)
    b[identical] = np.eye(3)
    if scope == "arms":
        b[:] = np.eye(3)
        gyro[:] = 0
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output bundle")
    output.mkdir(parents=True, exist_ok=True)
    for name in ["policy.onnx", "reference.npz", "root_rotation.npy"]:
        shutil.copyfile(bundle / name, output / name)
    name = "kinematic_offset.npz"
    np.savez_compressed(
        output / name,
        active_weight=weight,
        joint_pos_offset=dq,
        joint_vel_offset=dqd,
        root_rotation_transform=b,
        gyro_offset=gyro,
    )
    config = copy.deepcopy(cfg)
    config["files"] = {
        n: fingerprint(output / n)
        for n in ["policy.onnx", "reference.npz", "root_rotation.npy", name]
    }
    config.update(
        simulation_passed=False,
        exported_simulation_passed=False,
        simulation_evaluation=None,
        real_robot_validated=False,
        kinematic_compensation=dict(
            file=name,
            mode=mode,
            kind="grasp_only_reference_coordinate_offset_v1",
            training_performed=False,
            scope=scope,
        ),
    )
    provenance = dict(
        source_bundle=str(bundle.resolve()),
        source_policy_sha256=fingerprint(bundle / "policy.onnx"),
        source_manifest=str(source.resolve()),
        target_manifest=str(target.resolve()),
        input_sha256={
            str(p.resolve()): fingerprint(p)
            for p in [source, target, audit, Path(__file__)]
        },
        mode=mode,
        policy_weights_unchanged=True,
        training_performed=False,
        non_grasp_offsets_exact_zero=True,
        maximum_joint_offset_rad=float(abs(dq).max()),
        maximum_root_rotation_offset_deg=float(
            np.degrees(Rotation.from_matrix(b).magnitude()).max()
        ),
        box_attachment=False,
        box_pose_replayed=False,
        extra_external_force=False,
        real_robot_validated=False,
        inverse_kinematics=diagnostic,
    )
    config["control_offset_provenance"] = provenance
    atomic_json(output / "manifest.json", config)
    atomic_json(output / "control_offset_provenance.json", provenance)
    snapshot = output / "source_snapshot"
    snapshot.mkdir()
    shutil.copyfile(Path(__file__), snapshot / Path(__file__).name)
    from holomotion.src.deployment.supermimic_r1 import OfflineActor

    OfflineActor(output)
    return provenance


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["bundle", "source", "target", "audit", "output"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--mode",
        choices=["targets_only", "virtual_coordinates"],
        required=True,
    )
    p.add_argument("--scope", choices=["arms", "whole_body"], default="arms")
    a = p.parse_args()
    print(
        json.dumps(
            prepare(
                a.bundle,
                a.source,
                a.target,
                a.audit,
                a.output,
                a.mode,
                a.scope,
            ),
            indent=2,
        )
    )
