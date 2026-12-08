"""Check one R1 articulation and optionally exercise standing in Isaac Lab."""

import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = ROOT / "holomotion/config"
ROBOT_CFG = (
    CONFIG_DIR / "robot/unitree/R1/26dof" / "26dof_training_isaaclab.yaml"
)


def check_articulation(
    device: str,
    cache_dir: str,
    standing: bool = False,
    reference_out: Path | None = None,
) -> None:
    import torch
    from easydict import EasyDict
    from hydra import compose, initialize_config_dir
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import GroundPlaneCfg, SimulationCfg, SimulationContext
    from omegaconf import OmegaConf

    from holomotion.src.env.isaaclab_components.isaaclab_scene import (
        build_scene_config,
    )

    recipe = (
        "r1_scripted_tracking_v0_1" if standing else "r1_motion_tracking_v0_1"
    )
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        config = compose(config_name=f"training/motion_tracking/{recipe}")
    robot_cfg = EasyDict(OmegaConf.to_container(config.robot, resolve=False))
    robot_cfg.asset.urdf_file = str(ROOT / robot_cfg.asset.urdf_file)
    robot_cfg.asset.usd_cache_root = cache_dir
    sim = SimulationContext(SimulationCfg(device=device, dt=1 / 200))
    if standing:
        ground = GroundPlaneCfg()
        ground.func("/World/ground", ground)
    scene = InteractiveScene(
        build_scene_config(
            {"robot": robot_cfg, "num_envs": 1, "contact_sensor": {}}
        )
    )
    sim.reset()
    robot = scene["robot"]
    for label, expected, actual in (
        ("joints", robot_cfg.dof_names, robot.joint_names),
        ("bodies", robot_cfg.body_names, robot.body_names),
    ):
        if len(actual) != len(expected) or set(actual) != set(expected):
            raise RuntimeError(
                f"R1 {label} mismatch. "
                f"Missing: {sorted(set(expected) - set(actual))}. "
                f"Extra: {sorted(set(actual) - set(expected))}."
            )
    actuator = robot.actuators["all_joints"]
    if set(actuator.joint_names) != set(robot_cfg.dof_names):
        raise RuntimeError("R1 actuator joint coverage differs from config")
    root = ET.parse(robot_cfg.asset.urdf_file).getroot()
    limits = {
        joint.attrib["name"]: joint.find("limit").attrib
        for joint in root.findall("joint")
        if joint.attrib["type"] == "revolute"
    }
    if list(limits) != robot_cfg.dof_names:
        raise RuntimeError("R1 reference joint order differs from URDF")
    if robot.num_joints != robot_cfg.actions_dim or (
        robot.num_joints != robot_cfg.dof_obs_size
    ):
        raise RuntimeError("R1 action or joint observation dimension mismatch")
    for field, limit in (
        ("effort_limit_sim", "effort"),
        ("velocity_limit_sim", "velocity"),
    ):
        actual = getattr(actuator, field)
        expected = actual.new_tensor(
            [float(limits[name][limit]) for name in actuator.joint_names]
        )
        torch.testing.assert_close(
            actual, expected.expand_as(actual), msg=f"R1 {field} mismatch"
        )
    if not torch.isfinite(robot.data.joint_pos).all().item():
        raise RuntimeError("R1 initialized with non-finite joint positions")
    contact_names = set(scene.sensors["contact_forces"].body_names)
    expected_contacts = {
        f"{side}_{part}_roll_link"
        for side in ("left", "right")
        for part in ("ankle", "wrist")
    }
    if missing := expected_contacts - contact_names:
        raise RuntimeError(f"R1 contact bodies missing: {sorted(missing)}")
    actions = OmegaConf.to_container(config.env.config.actions, resolve=True)
    _check_action_targets(scene, sim, robot_cfg, actions)
    print(f"Isaac Lab R1 joints ({robot.num_joints}): {robot.joint_names}")
    print(f"Isaac Lab R1 bodies ({robot.num_bodies}): {robot.body_names}")
    print("R1_ARTICULATION_OK")
    if standing:
        _check_standing(scene, sim, robot_cfg, reference_out)


def _check_action_targets(scene, sim, robot_cfg, actions: dict) -> None:
    import torch
    from isaaclab.managers import ActionManager

    from holomotion.src.env.isaaclab_components.isaaclab_actions import (
        build_actions_config,
    )

    robot = scene["robot"]
    env = SimpleNamespace(
        scene=scene, sim=sim, device=robot.device, num_envs=scene.num_envs
    )
    manager = ActionManager(build_actions_config(actions), env)
    if manager.active_terms != ["dof_pos"]:
        raise RuntimeError("Expected the R1 training joint position action")

    defaults = robot.data.default_joint_pos
    by_name = {
        name: (index + 1) / 100
        for index, name in enumerate(robot_cfg.dof_names)
    }
    action = defaults.new_tensor(
        [[by_name[name] for name in robot.joint_names]]
    )
    manager.process_action(action)
    manager.apply_action()
    expected = defaults + robot_cfg.actuators.action_scale * action
    torch.testing.assert_close(robot.data.joint_pos_target, expected)
    robot.set_joint_position_target(defaults)
    print(f"R1_ACTION_MAPPING_OK {manager.total_action_dim} distinct targets")


def _check_standing(scene, sim, robot_cfg, reference_out: Path | None) -> None:
    import torch
    from isaaclab.utils.math import quat_apply

    robot = scene["robot"]
    sensor = scene.sensors["contact_forces"]
    sides = ("left", "right")
    feet = [
        sensor.body_names.index(f"{side}_ankle_roll_link") for side in sides
    ]
    ankle_pitch = [
        robot.joint_names.index(f"{s}_ankle_pitch_joint") for s in sides
    ]
    ankle_roll = [
        robot.joint_names.index(f"{s}_ankle_roll_joint") for s in sides
    ]
    elbows = [robot.joint_names.index(f"{s}_elbow_joint") for s in sides]

    stance = robot.data.default_joint_pos.clone()
    initial_height = robot_cfg.init_state.pos[2]
    root_state = robot.data.default_root_state.clone()
    root_state[:, :3] += scene.env_origins
    robot.write_root_state_to_sim(root_state)
    robot.write_joint_state_to_sim(stance, torch.zeros_like(stance))
    scene.reset()

    up = stance.new_tensor([[0.0, 0.0, 1.0]])
    limit_lo, limit_hi = robot.data.soft_joint_pos_limits.unbind(-1)
    dt = sim.get_physics_dt()
    sample_stride = 10
    sample_hz = 1.0 / (dt * sample_stride)
    reference_fps = 50
    reference_stride = round(1.0 / (dt * reference_fps))
    reference_joints = [
        robot.joint_names.index(n) for n in robot_cfg.dof_names
    ]
    reference = []
    samples = []
    for step in range(round(8.0 / dt)):
        root_up = quat_apply(robot.data.root_quat_w, up)
        pitch = torch.atan2(root_up[:, 0], root_up[:, 2])
        roll = torch.atan2(-root_up[:, 1], root_up[:, 2])
        omega = robot.data.root_ang_vel_b
        target = stance.clone()
        target[:, ankle_pitch] += (1.8 * pitch + 0.22 * omega[:, 1]).clamp(
            -0.22, 0.22
        )[:, None]
        target[:, ankle_roll] += (1.8 * roll + 0.22 * omega[:, 0]).clamp(
            -0.12, 0.12
        )[:, None]
        t = step * dt
        elbow_offset = 0.0
        if 2.0 <= t < 6.0:
            elbow_offset = 0.10 * (1.0 - math.cos(math.tau * (t - 2) / 4))
        target[:, elbows] += elbow_offset
        target = target.clamp(limit_lo, limit_hi)
        robot.set_joint_position_target(target)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt)
        if reference_out is not None and (step + 1) % reference_stride == 0:
            reference.append(
                torch.cat(
                    (
                        robot.data.root_link_pos_w - scene.env_origins,
                        robot.data.root_link_quat_w[:, [1, 2, 3, 0]],
                        robot.data.joint_pos[:, reference_joints],
                    ),
                    dim=-1,
                )
            )
        if (step + 1) % sample_stride == 0:
            root_up = quat_apply(robot.data.root_quat_w, up)
            height = robot.data.root_pos_w[:, 2] - scene.env_origins[:, 2]
            tilt = torch.rad2deg(torch.acos(root_up[:, 2].clamp(-1.0, 1.0)))
            forces = sensor.data.net_forces_w[:, feet, 2]
            positions = robot.data.joint_pos[:, elbows]
            samples.append(
                torch.cat(
                    (
                        height[:, None],
                        tilt[:, None],
                        forces,
                        positions,
                        target[:, elbows],
                    ),
                    dim=-1,
                )
            )

    trace = torch.cat(samples)
    if not torch.isfinite(trace).all():
        raise RuntimeError("R1 standing trace contains non-finite values")
    min_height = float(trace[:, 0].min())
    max_tilt = float(trace[:, 1].max())
    settled_forces = trace[round(sample_hz) :, 2:4]
    support = (settled_forces > 5.0).all(dim=1).float().mean().item()
    motion = trace[round(2 * sample_hz) : round(6 * sample_hz)]
    arm_trace = motion[:, 4:6]
    elbow_range = (arm_trace.amax(dim=0) - arm_trace.amin(dim=0)).tolist()
    elbow_mae = (arm_trace - motion[:, 6:8]).abs().mean(dim=0).tolist()
    print(f"R1 minimum pelvis height (m): {min_height:.3f}")
    print(f"R1 maximum pelvis inclination (deg): {max_tilt:.2f}")
    print(f"R1 double support after settling: {support:.1%}")
    print(f"R1 elbow travel during the motion (rad): {elbow_range}")
    print(f"R1 mean absolute elbow tracking error (rad): {elbow_mae}")
    if min_height < initial_height - 0.10 or max_tilt > 15.0 or support < 0.8:
        raise RuntimeError("R1 did not maintain standing during the check")
    if min(elbow_range) < 0.12 or max(elbow_mae) > 0.05:
        raise RuntimeError("R1 did not track the scripted elbow motion")
    if reference_out is not None:
        from holomotion.scripts.tools.make_r1_smoke_reference import (
            write_reference_clip,
        )

        frames = torch.cat(reference)
        if not torch.isfinite(frames).all():
            raise RuntimeError("R1 reference contains non-finite joint states")
        frames = frames.cpu().numpy()
        write_reference_clip(
            reference_out,
            "r1_standing_elbow",
            root_pos=frames[:, :3],
            root_rot=frames[:, 3:7],
            dof_pos=frames[:, 7:],
            dof_names=list(robot_cfg.dof_names),
            body_names=list(robot_cfg.body_names),
            fps=reference_fps,
        )
        print(f"R1 reference saved to {reference_out} ({len(frames)} frames)")
    print("R1_STANDING_AND_ARM_MOTION_OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--standing",
        action="store_true",
        help="Run the eight-second standing and elbow-motion check.",
    )
    parser.add_argument(
        "--reference-out",
        type=Path,
        help="Write the standing trace as a compact HDF5 reference dataset.",
    )
    args = parser.parse_args()
    if args.reference_out is not None and not args.standing:
        parser.error("--reference-out requires --standing")

    import torch
    from isaaclab.app import AppLauncher

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable to the Isaac Lab process")
    app = AppLauncher(headless=True, device=str(device), multi_gpu=False).app
    from isaaclab.sim import SimulationContext

    with TemporaryDirectory(prefix="holomotion-r1-usd-") as cache_dir:
        try:
            check_articulation(
                str(device),
                cache_dir,
                standing=args.standing,
                reference_out=args.reference_out,
            )
        finally:
            sim = SimulationContext.instance()
            if sim is not None:
                sim.clear_all_callbacks()
                sim.clear_instance()
            app.close(wait_for_replicator=False)


if __name__ == "__main__":
    main()
