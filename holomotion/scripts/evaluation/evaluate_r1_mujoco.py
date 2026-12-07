"""Run a deployed R1 ONNX policy with a free dynamic box in native MuJoCo."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from holomotion.scripts.evaluation.r1_box_fixture import (
    initial_penetration,
    offset_xy,
    override_box_width,
    yawed_box_quaternion,
)

from holomotion.scripts.training.export_supermimic import (
    select_reference_manifest,
)
from holomotion.scripts.training.prepare_r1_stance_grip import (
    collision_geoms,
    scene_model,
)
from holomotion.src.deployment.supermimic_r1 import OfflineActor, rotation_wxyz
from holomotion.src.env.reference_tracking.box import (
    LiftMeter,
    bottom_clearance,
)
from holomotion.src.env.reference_tracking.mdp import flatten_state
from holomotion.src.env.reference_tracking.r1_box_contract import (
    use_evaluation_box,
)
from holomotion.src.env.reference_tracking.rotations import mat_to_quat
from holomotion.src.env.reference_tracking.task import load_task
from holomotion.src.utils.artifacts import atomic_json, fingerprint


def robot_state(data):
    """Read current coordinates without consuming stale step caches."""
    rotation = rotation_wxyz(data.qpos[3:7])
    return tuple(
        torch.tensor(value[None], dtype=torch.float32)
        for value in (
            data.qpos[:3],
            rotation,
            data.qvel[:3],
            rotation @ data.qvel[3:6],
            data.qpos[7:33],
            data.qvel[6:32],
        )
    )


def deployment_state(data):
    result = np.zeros(65)
    result[3:7], result[7:33] = data.qpos[3:7], data.qpos[7:33]
    result[36:39], result[39:65] = data.qvel[3:6], data.qvel[6:32]
    return result


def run(args):
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    spec = json.loads((args.training / "specification.json").read_text())
    source = spec["arguments"]
    actor = OfflineActor(args.bundle)
    selected = select_reference_manifest(
        getattr(args, "reference_manifest", None) or Path(source["manifest"]),
        actor.config["reference_clip"],
        args.output / "reference_selection",
    )
    _, motion, mdp = load_task(
        robot_urdf=Path(source["robot_urdf"]),
        manifest=selected,
        output=args.output,
        device="cpu",
        profile=source["profile"],
    )
    box_profile = use_evaluation_box(motion)
    override_box_width(motion, box_profile, getattr(args, "box_width_m", None))
    np.testing.assert_allclose(
        motion.goal(
            torch.arange(motion.num_frames), source["goal_frames"]
        ).numpy(),
        actor.goals,
        atol=1e-5,
        rtol=1e-5,
    )
    model = scene_model(
        Path(source["robot_urdf"]),
        args.output / "scene",
        motion.box["size_m"],
        motion.box["mass_kg"],
    )
    model.opt.timestep = args.timestep
    model.opt.iterations = args.iterations
    model.opt.cone = (
        mujoco.mjtCone.mjCONE_ELLIPTIC
        if args.friction_cone == "elliptic"
        else mujoco.mjtCone.mjCONE_PYRAMIDAL
    )
    model.opt.impratio = args.friction_impedance
    model.opt.noslip_iterations = args.noslip_iterations
    substeps = round(actor.config["control_dt"] / args.timestep)
    if not np.isclose(substeps * args.timestep, actor.config["control_dt"]):
        raise ValueError(
            "Physics timestep must divide the 20 ms policy period"
        )
    box_geom = model.geom("grip_box_surface").id
    for geom in range(model.ngeom):
        if model.geom_contype[geom] or model.geom_conaffinity[geom]:
            model.geom_friction[geom, 0] = args.friction
    model.geom_friction[box_geom, 0] = motion.box["friction"]
    if args.hand_contact_dim != 3:
        for side in ("left", "right"):
            for geom in collision_geoms(model, side + "_wrist_roll_link"):
                model.geom_condim[geom] = args.hand_contact_dim
    np.testing.assert_allclose(
        model.actuator_gainprm[:, 0], actor.config["kp"]
    )
    np.testing.assert_allclose(
        model.actuator_biasprm[:, 2], -np.array(actor.config["kd"])
    )
    if args.motor_mode == "explicit_torque":
        model.actuator_gainprm[:, 0] = 1
        model.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_NONE
        model.actuator_biasprm[:] = 0
    data = mujoco.MjData(model)
    initial = motion.ref_state(torch.tensor([0]))
    data.qpos[:7] = np.r_[
        initial[0][0].numpy(), mat_to_quat(initial[1])[0].numpy()
    ]
    data.qpos[7:33] = initial[4][0].clamp(mdp.kin.q_lo, mdp.kin.q_hi).numpy()
    data.qvel[:3] = initial[2][0].numpy()
    data.qvel[3:6] = (initial[1][0].T @ initial[3][0]).numpy()
    data.qvel[6:32] = initial[5][0].numpy()
    fixture_offset = offset_xy(
        motion.root_R[0, :2, 0].numpy(),
        args.toward_robot_m,
        getattr(args, "box_lateral_m", 0.0),
    )
    data.qpos[33:36] = motion.box_p[0].numpy()
    data.qpos[33:35] += fixture_offset
    data.qpos[36:40] = yawed_box_quaternion(
        motion.box_quat[0].numpy(), getattr(args, "box_yaw_deg", 0.0)
    )
    box_profile["box_center_xy_unchanged"] = bool(np.all(fixture_offset == 0))
    box_profile["box_orientation_unchanged"] = (
        getattr(args, "box_yaw_deg", 0.0) == 0
    )
    data.ctrl[:] = data.qpos[7:33]
    mujoco.mj_forward(model, data)
    penetration = initial_penetration(model, data)
    if penetration > 0.003:
        raise ValueError(
            f"Initial fixture penetrates the robot by {penetration:.6f} m"
        )
    initial_qpos, initial_qvel = data.qpos.copy(), data.qvel.copy()
    wrists = [
        set(collision_geoms(model, side + "_wrist_roll_link"))
        for side in ("left", "right")
    ]
    frames = len(actor.goals) - 1
    trace = {
        key: []
        for key in (
            "next_state",
            "action",
            "box_state",
            "reference_frame",
            "terminated",
            "hand_normal_force_n",
            "hand_tangent_force_n",
            "box_bottom_m",
            "root_tilt_deg",
            "box_contact_bodies",
            "hand_contact_count",
            "hand_contact_height_box_m",
        )
    }
    lift = LiftMeter(1, "cpu")
    maximum_effort_fraction = 0.0
    with torch.no_grad():
        for frame in range(frames):
            target = actor.step(deployment_state(data))
            for _ in range(substeps):
                if args.motor_mode == "explicit_torque":
                    effort = (
                        np.array(actor.config["kp"])
                        * (target - data.qpos[7:33])
                        - np.array(actor.config["kd"]) * data.qvel[6:32]
                    )
                    data.ctrl[:] = np.clip(
                        effort,
                        model.actuator_forcerange[:, 0],
                        model.actuator_forcerange[:, 1],
                    )
                else:
                    data.ctrl[:] = target
                mujoco.mj_step(model, data)
                maximum_effort_fraction = max(
                    maximum_effort_fraction,
                    float(
                        np.max(
                            np.abs(data.actuator_force)
                            / model.actuator_forcerange[:, 1]
                        )
                    ),
                )
                if not np.isfinite(np.r_[data.qpos, data.qvel]).all() or any(
                    w.number for w in data.warning
                ):
                    raise FloatingPointError(
                        f"Invalid MuJoCo physics at frame {frame}"
                    )
            normal, tangent = np.zeros(2), np.zeros(2)
            contact_bodies = set()
            contact_count = np.zeros(2, dtype=int)
            weighted_height = np.zeros(2)
            box_position = data.xpos[model.body("grip_box").id].copy()
            box_rotation = (
                data.xmat[model.body("grip_box").id].reshape(3, 3).copy()
            )
            for contact_id in range(data.ncon):
                contact = data.contact[contact_id]
                geoms = {int(contact.geom1), int(contact.geom2)}
                if box_geom not in geoms:
                    continue
                force = np.zeros(6)
                mujoco.mj_contactForce(model, data, contact_id, force)
                if force[0] > 1e-3:
                    other = next(g for g in geoms if g != box_geom)
                    contact_bodies.add(
                        model.body(model.geom_bodyid[other]).name or "world"
                    )
                for hand, hand_geoms in enumerate(wrists):
                    if geoms & hand_geoms:
                        contact_count[hand] += int(force[0] > 1e-3)
                        normal[hand] += max(force[0], 0)
                        tangent[hand] += np.linalg.norm(force[1:3])
                        weighted_height[hand] += (
                            max(force[0], 0)
                            * (box_rotation.T @ (contact.pos - box_position))[
                                2
                            ]
                        )
            # Refresh transforms without changing constraint warm starts.
            mujoco.mj_kinematics(model, data)
            state = robot_state(data)
            next_frame = torch.tensor([frame + 1])
            terminated = bool(mdp.termination(state, next_frame)[0])
            box = torch.from_numpy(data.qpos[33:40].copy()).float()[None]
            bottom = bottom_clearance(
                box[:, :3], box[:, 3:], motion.box["size_m"]
            )
            lift.update(bottom, torch.tensor([True]))
            trace["next_state"].append(flatten_state(state)[0])
            trace["action"].append(
                torch.from_numpy(actor.applied_action.copy())
            )
            trace["box_state"].append(box[0])
            trace["reference_frame"].append(frame + 1)
            trace["terminated"].append(terminated)
            trace["hand_normal_force_n"].append(normal)
            trace["hand_tangent_force_n"].append(tangent)
            trace["box_contact_bodies"].append(sorted(contact_bodies))
            trace["hand_contact_count"].append(contact_count)
            trace["hand_contact_height_box_m"].append(
                np.divide(
                    weighted_height,
                    normal,
                    out=np.full(2, np.nan),
                    where=normal > 1e-6,
                )
            )
            trace["box_bottom_m"].append(float(bottom[0]))
            trace["root_tilt_deg"].append(
                float(np.degrees(np.arccos(np.clip(state[1][0, 2, 2], -1, 1))))
            )
            if terminated:
                break
    for key in ("next_state", "action", "box_state"):
        trace[key] = torch.stack(trace[key])
    for key in (
        "hand_normal_force_n",
        "hand_tangent_force_n",
        "box_bottom_m",
        "root_tilt_deg",
        "hand_contact_height_box_m",
    ):
        trace[key] = np.asarray(trace[key])
    trace.update(
        control_interval_s=0.02,
        clip_names=motion.names,
        state_convention=(
            "root XYZ, WXYZ, world linear/angular velocities, "
            "named robot joints, joint velocities"
        ),
    )
    torch.save(trace, args.output / "rollout_mujoco.pt")
    np.savez_compressed(
        args.output / "initial_state.npz", qpos=initial_qpos, qvel=initial_qvel
    )
    report = dict(
        engine="native_mujoco",
        kinematic_compensation=actor.config.get("kinematic_compensation"),
        mujoco_version=mujoco.__version__,
        actor_runtime=actor.session.get_providers(),
        inference_precision="fp32",
        artifact_sha256=hashlib.sha256(
            (args.bundle / "policy.onnx").read_bytes()
        ).hexdigest(),
        experiment_source_sha256=fingerprint(Path(__file__)),
        robot_urdf_sha256=fingerprint(Path(source["robot_urdf"])),
        policy_dt_s=0.02,
        physics_dt_s=args.timestep,
        motor_mode=args.motor_mode,
        hand_contact_dim=args.hand_contact_dim,
        robot_and_floor_friction=args.friction,
        box=motion.box,
        box_initial_center_m=initial_qpos[33:36].tolist(),
        box_initial_quaternion_wxyz=initial_qpos[36:40].tolist(),
        box_yaw_deg=getattr(args, "box_yaw_deg", 0.0),
        fixture_offset_world_xy_m=fixture_offset.tolist(),
        initial_robot_box_penetration_m=penetration,
        toward_robot_m=args.toward_robot_m,
        box_lateral_m=getattr(args, "box_lateral_m", 0.0),
        reference_manifest=str(selected),
        box_reference_replayed=False,
        box_profile=box_profile,
        initial_robot_mass_kg=float(
            model.body_mass.sum() - motion.box["mass_kg"]
        ),
        maximum_effort_fraction=maximum_effort_fraction,
        solver=dict(
            iterations=model.opt.iterations,
            ls_iterations=model.opt.ls_iterations,
            integrator=int(model.opt.integrator),
            cone=int(model.opt.cone),
            friction_impedance=model.opt.impratio,
            noslip_iterations=model.opt.noslip_iterations,
        ),
        playback=dict(
            planned_steps=frames,
            executed_steps=len(trace["action"]),
            failed=terminated,
            box_lift=lift.report(torch.tensor([terminated]))[0],
        ),
        maximum_root_tilt_deg=float(trace["root_tilt_deg"].max()),
        physics_warnings={
            str(i): int(w.number)
            for i, w in enumerate(data.warning)
            if w.number
        },
        reset_noise=False,
        observation_noise=False,
        domain_randomization=False,
        real_robot_actions=False,
        elapsed_s=time.monotonic() - started,
        contact_force_sampling=(
            "Last physics substep of each policy step; "
            "both hands include wrist collision geometry"
        ),
    )
    atomic_json(args.output / "report.json", report)
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-manifest", type=Path)
    parser.add_argument("--box-lateral-m", type=float, default=0.0)
    parser.add_argument("--box-yaw-deg", type=float, default=0.0)
    parser.add_argument("--box-width-m", type=float)
    parser.add_argument("--timestep", type=float, default=0.005)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument(
        "--friction-cone",
        choices=("pyramidal", "elliptic"),
        default="pyramidal",
    )
    parser.add_argument("--friction-impedance", type=float, default=1.0)
    parser.add_argument("--noslip-iterations", type=int, default=0)
    parser.add_argument("--friction", type=float, default=1.0)
    parser.add_argument(
        "--hand-contact-dim", type=int, choices=(3, 4, 6), default=3
    )
    parser.add_argument(
        "--toward-robot-m", type=float, default=0.08018163964151884
    )
    parser.add_argument(
        "--motor-mode",
        choices=("implicit_position", "explicit_torque"),
        default="implicit_position",
    )
    args = parser.parse_args()
    if (
        not 0 < args.timestep <= 0.02
        or args.iterations <= 0
        or not np.isfinite(args.friction)
        or args.friction < 0
        or not np.isfinite(args.friction_impedance)
        or args.friction_impedance <= 0
        or args.noslip_iterations < 0
    ):
        parser.error(
            "Require a positive finite timestep and solver iterations, "
            "and nonnegative finite friction"
        )
    torch.set_num_threads(4)
    run(args)


if __name__ == "__main__":
    main()
