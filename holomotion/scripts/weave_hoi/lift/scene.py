"""Isaac Lab scene for one box and one or two G1s."""

import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import patch

import torch

from holomotion.scripts.weave_hoi.inputs import DT
from holomotion.scripts.weave_hoi.lift.reference import PACKAGE, ROBOT, Clip


def weave_robot():
    # Load the pinned asset module without registering WEAVE's single-agent
    # Gym tasks or requiring its optional RSL runner and UI extensions.
    name = "g1_hoi_learning"
    pkg = types.ModuleType(name)
    pkg.__path__ = [str(PACKAGE)]
    spec = importlib.util.spec_from_file_location(
        name + ".robots.g1_inspire", PACKAGE / "robots/g1_inspire.py"
    )
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {name: pkg, spec.name: mod}):
        spec.loader.exec_module(mod)
    return mod.G1_INSPIRE_CFG


def launch(device):
    from isaaclab.app import AppLauncher

    return AppLauncher(headless=True, device=device, multi_gpu=False).app


def build_scene(clip, device, cache):
    import isaaclab.sim as sim
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sensors import ContactSensorCfg

    context = sim.SimulationContext(
        sim.SimulationCfg(
            dt=DT / 4,
            render_interval=4,
            device=device,
            physx=sim.PhysxCfg(
                gpu_max_rigid_patch_count=2**21,
                gpu_max_rigid_contact_count=2**24,
            ),
            physics_material=sim.RigidBodyMaterialCfg(
                static_friction=1.0, dynamic_friction=1.0, restitution=0.0
            ),
        )
    )
    cfg = InteractiveSceneCfg(
        num_envs=4096, env_spacing=8.0, replicate_physics=True
    )
    floor = sim.CuboidCfg(
        size=(600.0, 600.0, 0.2), collision_props=sim.CollisionPropertiesCfg()
    )
    cfg.floor = AssetBaseCfg(
        prim_path="/World/floor",
        spawn=floor,
        collision_group=-1,
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.1)),
    )
    robot = weave_robot()
    robot.spawn.usd_dir = str(Path(cache).resolve())
    robot.spawn.force_usd_conversion = False
    robot.spawn.convert_mimic_joints_to_normal_joints = True
    robot.spawn.asset_path = str(ROBOT)
    targets = []
    for i in range(clip.agents):
        base = "{ENV_REGEX_NS}/Robot" + str(i)
        inst = robot.replace(prim_path=base)
        inst.init_state.pos = (1.5 * (-1) ** i, 0.0, 0.8)
        setattr(cfg, "robot" + str(i), inst)
        setattr(
            cfg,
            "feet" + str(i),
            ContactSensorCfg(
                prim_path=base + "/.*_ankle_roll_link",
                history_length=3,
                track_air_time=True,
            ),
        )
        targets.extend(base + "/" + name for name in clip.hand_names)
    cfg.box = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Box",
        spawn=sim.CuboidCfg(
            size=clip.size,
            mass_props=sim.MassPropertiesCfg(mass=clip.mass),
            rigid_props=sim.RigidBodyPropertiesCfg(
                linear_damping=0.0,
                angular_damping=0.0,
                max_depenetration_velocity=1.0,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=1,
            ),
            collision_props=sim.CollisionPropertiesCfg(contact_offset=0.005),
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.08)),
    )
    cfg.contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Box",
        filter_prim_paths_expr=targets,
        history_length=0,
    )
    print("Initializing 4096 worlds", clip.agents, device, flush=True)
    scene = InteractiveScene(cfg)
    context.reset()
    scene.update(DT)
    return context, scene


class Physics:
    def __init__(self, clip: Clip, device, cache):
        self.clip = clip
        self.device = device
        self.n = 4096
        self.ids = torch.arange(self.n, device=device)
        self.sim, self.scene = build_scene(clip, device, cache)
        self.robots = [
            self.scene["robot" + str(i)] for i in range(clip.agents)
        ]
        self.box = self.scene["box"]
        self.origin = self.scene.env_origins
        self.sensor = self.scene["contact"]
        self.feet = [self.scene[f"feet{i}"] for i in range(clip.agents)]
        names = ["left_ankle_roll_link", "right_ankle_roll_link"]
        self.foot_ids = [clip.bodies.index(name) for name in names]
        self.sensor_ids = [
            [sensor.body_names.index(name) for name in names]
            for sensor in self.feet
        ]
        for r in self.robots:
            if (
                list(r.body_names) != clip.bodies
                or list(r.joint_names) != clip.joints
            ):
                raise RuntimeError(
                    f"Incompatible G1 import {r.body_names} {r.joint_names}"
                )
        print(
            "G1 bindings",
            len(r.joint_names),
            len(r.body_names),
            self.sensor.data.force_matrix_w.shape,
            flush=True,
        )
        if self.sensor.data.force_matrix_w.shape != (
            4096,
            1,
            12 * clip.agents,
            3,
        ):
            raise RuntimeError("WEAVE fingertip contact layout mismatch")
        self.lower, self.upper = r.data.joint_pos_limits[0].unbind(-1)
        torch.testing.assert_close(
            r.data.soft_joint_pos_limits[0, :29],
            clip.soft_limits,
            atol=1e-4,
            rtol=1e-4,
        )
        self.frame = torch.zeros(self.n, device=device, dtype=torch.long)
        self.last_action = torch.zeros(self.n, clip.agents, 41, device=device)

    def reset(self, ids, frames, noise=None):
        if not ids.numel():
            return
        c = self.clip
        self.frame[ids] = frames
        origin = self.origin[ids]
        box = c.box[frames].clone()
        box[:, :3] += origin
        if noise is not None:
            box[:, :2] += noise["box"][ids]
        self.box.write_root_state_to_sim(box, env_ids=ids)
        self.scene.reset(ids)
        for i, r in enumerate(self.robots):
            root = c.root[frames, i].clone()
            root[:, :3] += origin
            q = c.q[frames, i]
            if noise is not None:
                from holomotion.src.env.reference_tracking.rotations import (
                    mat_to_quat,
                    quat_to_mat,
                    so3_exp,
                )

                root[:, :2] += noise["pos"][ids, i]
                yaw = torch.zeros_like(root[:, :3])
                yaw[:, 2] = noise["yaw"][ids, i]
                root[:, 3:7] = mat_to_quat(
                    so3_exp(yaw) @ quat_to_mat(root[:, 3:7])
                )
                q = q + noise["q"][ids, i]
            q = q.clamp(self.lower, self.upper)
            r.write_root_state_to_sim(root, env_ids=ids)
            r.write_joint_state_to_sim(q, c.qd[frames, i], env_ids=ids)
            r.set_joint_position_target(q, env_ids=ids)
            self.last_action[ids, i] = q[:, c.active]
        self.scene.write_data_to_sim()
        self.sim.forward()
        self.scene.update(0.0)

    def paired_intervention(self):
        # Re-write BOTH branches. Warm contact dynamics diverge even when
        # reset to the same clip frame in distant PhysX world coordinates.
        n = self.n // 2
        s = self.state()[:n].repeat(2, 1)
        self.scene.reset(self.ids)

        def place(asset, root):
            state = root.clone()
            state[:, :3] += self.origin
            asset.write_root_state_to_sim(state)

        place(self.box, s[:, :13])
        for robot, r in zip(
            self.robots,
            s[:, 13:].unflatten(-1, (self.clip.agents, -1)).unbind(1),
            strict=True,
        ):
            place(robot, r[:, :13])
            robot.write_joint_state_to_sim(r[:, 13:66], r[:, 66:119])
        self.sim.forward()
        # The paired scene reset clears contact history in both branches.
        s[:, 13:].unflatten(-1, (self.clip.agents, -1))[..., 169:175] = 0
        return s

    def state(self):
        c = self.clip
        box = self.box.data.root_state_w.clone()
        box[:, :3] -= self.origin
        robot = []
        for r, sensor, ids in zip(
            self.robots, self.feet, self.sensor_ids, strict=True
        ):
            d = r.data
            root = d.root_state_w.clone()
            root[:, :3] -= self.origin
            points = d.body_pos_w[:, c.key_ids] - self.origin[:, None]
            # Same history, speed, touchdown and swing timer as WEAVE.
            foot = sensor.data
            speed = d.body_lin_vel_w[:, self.foot_ids, :2].norm(dim=-1)
            history = foot.net_forces_w_history[:, :, ids]
            support = history.norm(dim=-1).amax(1) > 0.5
            air = foot.current_air_time[:, ids]
            landed = sensor.compute_first_contact(DT)[:, ids] & (
                foot.last_air_time[:, ids] >= 0.3
            )
            robot.append(
                torch.cat(
                    [
                        root,
                        d.joint_pos,
                        d.joint_vel,
                        points.flatten(1),
                        speed,
                        support,
                        air,
                        landed,
                    ],
                    -1,
                )
            )
        force = (
            self.sensor.data.force_matrix_w[:, 0]
            .norm(dim=-1)
            .reshape(self.n, c.agents, 12)
        )
        return torch.cat(
            (box, torch.cat((torch.stack(robot, 1), force), -1).flatten(1)), 1
        )

    def step(self, action):
        return self.step_targets(
            self.clip.expand(action).clamp(self.lower, self.upper)
        )

    def step_targets(self, targets):
        """Apply PD setpoints. The actuator enforces its configured effort limit."""
        for i, r in enumerate(self.robots):
            r.set_joint_position_target(targets[:, i])
        self.last_action = targets[:, :, self.clip.active]
        for _ in range(4):
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(DT / 4)
        self.frame += 1
        return self.state()
