"""Vectorized Isaac Lab static lifting with one or two R1 EDU articulations."""

from dataclasses import dataclass

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils.math import (
    matrix_from_quat,
    quat_apply,
    quat_apply_inverse,
    quat_conjugate,
    quat_mul,
)

from holomotion.src.env.box_carrying.config import CarryConfig
from holomotion.src.env.box_carrying.task import LiftOutcome, score_lift
from holomotion.src.env.isaaclab_components.isaaclab_scene import (
    SceneFunctions,
)


@dataclass
class CarryObservation:
    actor: torch.Tensor
    critic: torch.Tensor
    object_features: torch.Tensor
    raw_context: torch.Tensor
    palm_in_box: torch.Tensor
    palm_in_env: torch.Tensor
    support_force: torch.Tensor


@dataclass
class CarryStep:
    observation: CarryObservation
    outcome: LiftOutcome
    metrics: dict[str, torch.Tensor]


class CarryScene(InteractiveScene):
    """A separate USD namespace for each population in the same simulator."""

    def __init__(self, cfg, namespace):
        self._namespace = namespace
        super().__init__(cfg)

    @property
    def env_ns(self) -> str:
        return self._namespace


class BoxCarryEnv:
    """One task population in a simulation shared by both populations."""

    def __init__(
        self,
        simulation,
        robot_cfg,
        cfg: CarryConfig,
        label: str,
        x_offset: float,
    ):
        self.cfg = cfg
        self.sim = simulation
        self.device = torch.device(simulation.device)
        self.label = label
        self.x_offset = x_offset
        self.dof_names = list(robot_cfg.dof_names)
        self.action_dim = len(self.dof_names)
        self.action_scale = float(robot_cfg.actuators.action_scale)
        self.generator = torch.Generator(device=self.device).manual_seed(
            cfg.seed
        )

        scene_cfg = InteractiveSceneCfg(
            num_envs=cfg.num_envs,
            env_spacing=cfg.env_spacing,
            replicate_physics=False,
            filter_collisions=False,
        )
        self.box_rest_z = cfg.stand_height + cfg.box_size[2] / 2
        robot_base = SceneFunctions.build_robot_config(robot_cfg)
        arm_offsets = {
            "shoulder_pitch": -0.30,
            "shoulder_roll": 0.27,
            "shoulder_yaw": -0.20,
            "elbow": 0.10,
            "wrist_roll": -0.25,
        }
        ready = dict(robot_base.init_state.joint_pos)
        for side, sign in (("left", 1), ("right", -1)):
            for name, angle in arm_offsets.items():
                ready[f"{side}_{name}_joint"] = (
                    angle
                    if name in ("shoulder_pitch", "elbow")
                    else sign * angle
                )
        distance = (
            cfg.solo_distance if cfg.num_agents == 1 else cfg.co_distance
        )
        for agent in range(cfg.num_agents):
            yaw = (1.0, 0.0, 0.0, 0.0) if agent == 0 else (0.0, 0.0, 0.0, 1.0)
            robot = robot_base.replace(
                prim_path=f"{{ENV_REGEX_NS}}/R1_{agent}",
                init_state=robot_base.init_state.replace(
                    pos=(
                        x_offset + (2 * agent - 1) * distance,
                        0.0,
                        robot_base.init_state.pos[2],
                    ),
                    rot=yaw,
                    joint_pos=ready,
                ),
            )
            setattr(scene_cfg, f"robot_{agent}", robot)
            for side in ("left", "right"):
                setattr(
                    scene_cfg,
                    f"wrist_{agent}_{side}",
                    ContactSensorCfg(
                        prim_path=f"{{ENV_REGEX_NS}}/R1_{agent}/{side}_wrist_roll_link",
                        filter_prim_paths_expr=["{ENV_REGEX_NS}/Box"],
                    ),
                )
        material = sim_utils.RigidBodyMaterialCfg(
            static_friction=1.1,
            dynamic_friction=0.9,
            restitution=0.0,
        )
        scene_cfg.box = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Box",
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=(x_offset, 0.0, self.box_rest_z)
            ),
            spawn=sim_utils.CuboidCfg(
                size=cfg.box_size,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=cfg.box_mass),
                physics_material=material,
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.60, 0.37, 0.20)
                ),
            ),
        )
        for side, sign in (("left", 1), ("right", -1)):
            setattr(
                scene_cfg,
                f"stand_{side}",
                AssetBaseCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/Stand_{side}",
                    init_state=AssetBaseCfg.InitialStateCfg(
                        pos=(
                            x_offset,
                            sign * (cfg.box_size[1] / 2 - 0.027),
                            cfg.stand_height / 2,
                        ),
                    ),
                    spawn=sim_utils.CuboidCfg(
                        size=(cfg.box_size[0] * 0.9, 0.026, cfg.stand_height),
                        collision_props=sim_utils.CollisionPropertiesCfg(),
                        physics_material=material,
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(0.23, 0.28, 0.33)
                        ),
                    ),
                ),
            )
        self.scene = CarryScene(scene_cfg, f"/World/{label}")

    def initialize(self):
        """Bind simulation views once the common simulator has been reset."""
        self.robots = [
            self.scene[f"robot_{i}"] for i in range(self.cfg.num_agents)
        ]
        self.box = self.scene["box"]
        self.contacts = [
            [self.scene[f"wrist_{i}_{side}"] for side in ("left", "right")]
            for i in range(self.cfg.num_agents)
        ]
        self.to_articulation = []
        self.from_articulation = []
        self.wrists = []
        self.ankles = []
        self.joint_scales = []
        for robot in self.robots:
            self.joint_scales.append(
                torch.tensor(
                    [
                        0.48
                        if any(
                            part in name
                            for part in ("_shoulder_", "_elbow_", "_wrist_")
                        )
                        else self.action_scale
                        for name in robot.joint_names
                    ],
                    device=self.device,
                )
            )
            self.to_articulation.append(
                [self.dof_names.index(name) for name in robot.joint_names]
            )
            self.from_articulation.append(
                [robot.joint_names.index(name) for name in self.dof_names]
            )
            self.wrists.append(
                [
                    robot.body_names.index(f"{side}_wrist_roll_link")
                    for side in ("left", "right")
                ]
            )
            self.ankles.append(
                [
                    [
                        robot.joint_names.index(f"{side}_ankle_{axis}_joint")
                        for side in ("left", "right")
                    ]
                    for axis in ("pitch", "roll")
                ]
            )
        shape = (self.cfg.num_envs, self.cfg.num_agents, self.action_dim)
        self.actions = torch.zeros(shape, device=self.device)
        self.previous_actions = torch.zeros_like(self.actions)
        self.progress = torch.zeros(
            self.cfg.num_envs, dtype=torch.long, device=self.device
        )
        self.held_steps = torch.zeros_like(self.progress)
        self.first_support = torch.full(
            (self.cfg.num_envs, self.cfg.num_agents),
            -1,
            device=self.device,
            dtype=torch.long,
        )
        self.box_start = torch.zeros(self.cfg.num_envs, 3, device=self.device)
        self.up = self.actions.new_tensor([0.0, 0.0, 1.0])
        self.palm_offset = self.actions.new_tensor([0.085, 0.0, 0.027])
        self.box_support = self.actions.new_tensor(
            [
                [
                    [
                        -0.02 if self.cfg.num_agents == 1 else -0.11,
                        0.15,
                        -self.cfg.box_size[2] / 2,
                    ],
                    [
                        -0.02 if self.cfg.num_agents == 1 else -0.11,
                        -0.15,
                        -self.cfg.box_size[2] / 2,
                    ],
                ],
                [
                    [0.11, -0.15, -self.cfg.box_size[2] / 2],
                    [0.11, 0.15, -self.cfg.box_size[2] / 2],
                ],
            ][: self.cfg.num_agents]
        )
        self.reset()

    def reset(self, env_ids: torch.Tensor | None = None):
        if env_ids is None:
            env_ids = torch.arange(self.cfg.num_envs, device=self.device)
        if env_ids.numel() == 0:
            return
        origins = self.scene.env_origins[env_ids]
        for robot in self.robots:
            root = robot.data.default_root_state[env_ids].clone()
            root[:, :3] += origins
            robot.write_root_state_to_sim(root, env_ids)
            robot.write_joint_state_to_sim(
                robot.data.default_joint_pos[env_ids],
                robot.data.default_joint_vel[env_ids],
                env_ids=env_ids,
            )
        box = self.box.data.default_root_state[env_ids].clone()
        box[:, :3] += origins
        noise = torch.rand(
            (env_ids.numel(), 2), device=self.device, generator=self.generator
        )
        box[:, :2] += (noise * 2 - 1) * self.cfg.reset_xy_noise
        self.box.write_root_state_to_sim(box, env_ids)
        self.scene.reset(env_ids)
        self.actions[env_ids] = 0
        self.previous_actions[env_ids] = 0
        self.progress[env_ids] = 0
        self.held_steps[env_ids] = 0
        self.first_support[env_ids] = -1
        self.box_start[env_ids] = box[:, :3]

    def set_actions(self, actions: torch.Tensor):
        if actions.shape != self.actions.shape:
            raise ValueError(
                f"{self.label}: expected action shape {self.actions.shape}"
            )
        self.previous_actions.copy_(self.actions)
        self.actions.copy_(actions.clamp(-1.0, 1.0))

    def apply_targets(self):
        # The validated ankle stabilizer is common to both tasks. The policy
        # supplies residual joint position commands, including at the ankles.
        for agent, robot in enumerate(self.robots):
            up = quat_apply(
                robot.data.root_link_quat_w,
                self.up.expand(self.cfg.num_envs, 3),
            )
            pitch = torch.atan2(up[:, 0], up[:, 2])
            roll = torch.atan2(-up[:, 1], up[:, 2])
            omega = robot.data.root_ang_vel_b
            target = (
                robot.data.default_joint_pos
                + self.joint_scales[agent]
                * self.actions[:, agent, self.to_articulation[agent]]
            )
            pitch_ids, roll_ids = self.ankles[agent]
            target[:, pitch_ids] += (1.8 * pitch + 0.22 * omega[:, 1]).clamp(
                -0.22, 0.22
            )[:, None]
            target[:, roll_ids] += (1.8 * roll + 0.22 * omega[:, 0]).clamp(
                -0.12, 0.12
            )[:, None]
            lo, hi = robot.data.soft_joint_pos_limits.unbind(-1)
            robot.set_joint_position_target(target.clamp(lo, hi))
        self.scene.write_data_to_sim()

    def _observe(self) -> CarryObservation:
        n = self.cfg.num_envs
        origins = self.scene.env_origins
        box_pos = self.box.data.root_link_pos_w
        box_rot = self.box.data.root_link_quat_w
        box_lin = self.box.data.root_com_lin_vel_w
        box_ang = self.box.data.root_com_ang_vel_w
        goal = self.box_start + self.actions.new_tensor(
            [0.0, 0.0, self.cfg.lift_height]
        )
        box_up = quat_apply(box_rot, self.up.expand(n, 3))
        box_orientation = matrix_from_quat(box_rot)[..., :2].flatten(1)
        object_features = torch.cat(
            (
                quat_apply_inverse(box_rot, goal - box_pos),
                quat_apply_inverse(box_rot, box_lin),
                quat_apply_inverse(box_rot, box_ang),
                box_up[:, 2:3],
            ),
            dim=-1,
        )
        raw_context = torch.cat(
            (box_pos - self.box_start, box_orientation, box_lin, box_ang),
            dim=-1,
        )
        actor_inputs, roots, contact_points, world_palms, forces = (
            [],
            [],
            [],
            [],
            [],
        )
        for index, robot in enumerate(self.robots):
            root_pos = robot.data.root_link_pos_w
            root_rot = robot.data.root_link_quat_w
            order = self.from_articulation[index]
            wrist_pos = robot.data.body_link_pos_w[:, self.wrists[index]]
            wrist_rot = robot.data.body_link_quat_w[:, self.wrists[index]]
            palms = wrist_pos + quat_apply(
                wrist_rot.reshape(-1, 4), self.palm_offset.expand(2 * n, 3)
            ).reshape(n, 2, 3)
            box_quat_hands = box_rot[:, None].expand(-1, 2, -1).reshape(-1, 4)
            palm_in_box = quat_apply_inverse(
                box_quat_hands, (palms - box_pos[:, None]).reshape(-1, 3)
            ).reshape(n, 2, 3)
            contact_points.append(palm_in_box)
            world_palms.append(palms - origins[:, None])
            support = torch.stack(
                [
                    (-sensor.data.force_matrix_w[:, 0, 0, 2]).clamp_min(0.0)
                    for sensor in self.contacts[index]
                ],
                dim=-1,
            )
            forces.append(support)
            palm_error = self.box_support[index] - palm_in_box
            rel_box_rotation = quat_mul(quat_conjugate(root_rot), box_rot)
            actor_inputs.append(
                torch.cat(
                    (
                        quat_apply_inverse(root_rot, -self.up.expand(n, 3)),
                        (root_pos - origins)[:, 2:3],
                        robot.data.root_lin_vel_b,
                        robot.data.root_ang_vel_b,
                        robot.data.joint_pos[:, order]
                        - robot.data.default_joint_pos[:, order],
                        robot.data.joint_vel[:, order] * 0.1,
                        self.actions[:, index],
                        quat_apply_inverse(root_rot, box_pos - root_pos),
                        matrix_from_quat(rel_box_rotation)[..., :2].flatten(1),
                        quat_apply_inverse(root_rot, box_lin),
                        quat_apply_inverse(root_rot, box_ang),
                        quat_apply_inverse(root_rot, goal - box_pos),
                        palm_error.reshape(n, 6),
                        (support / 20.0).clamp_max(3.0),
                    ),
                    dim=-1,
                )
            )
            roots.append(torch.cat((root_pos - box_pos, root_rot), dim=-1))
        actor = torch.stack(actor_inputs, dim=1)
        critic = torch.cat((actor.flatten(1), *roots, raw_context), dim=-1)
        return CarryObservation(
            actor,
            critic,
            object_features,
            raw_context,
            torch.stack(contact_points, dim=1),
            torch.stack(world_palms, dim=1),
            torch.stack(forces, dim=1),
        )

    def observe(self) -> CarryObservation:
        obs = self._observe()
        return self._sanitize(obs)

    @staticmethod
    def _sanitize(obs: CarryObservation) -> CarryObservation:
        return CarryObservation(
            *(
                torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
                for x in vars(obs).values()
            )
        )

    def finish_step(self) -> CarryStep:
        self.progress += 1
        obs = self._observe()
        invalid = ~torch.isfinite(obs.critic).all(dim=-1) | ~torch.isfinite(
            obs.support_force
        ).all(dim=(-1, -2))
        box_pos = self.box.data.root_link_pos_w
        n = self.cfg.num_envs
        box_up = quat_apply(
            self.box.data.root_link_quat_w, self.up.expand(n, 3)
        )
        tilt = torch.acos(box_up[:, 2].clamp(-1.0, 1.0))
        lift = box_pos[:, 2] - self.box_start[:, 2]
        xy_error = (box_pos[:, :2] - self.box_start[:, :2]).norm(dim=-1)
        robot_height = torch.stack(
            [r.data.root_link_pos_w[:, 2] for r in self.robots], dim=1
        )
        robot_tilt = torch.stack(
            [
                torch.acos(
                    quat_apply(r.data.root_link_quat_w, self.up.expand(n, 3))[
                        :, 2
                    ].clamp(-1.0, 1.0)
                )
                for r in self.robots
            ],
            dim=1,
        )
        palm_error = (obs.palm_in_box - self.box_support).norm(dim=-1)
        result = score_lift(
            self.cfg,
            progress=self.progress,
            held_steps=self.held_steps,
            lift=lift,
            xy_error=xy_error,
            box_tilt=tilt,
            box_speed=self.box.data.root_com_lin_vel_w.norm(dim=-1),
            palm_error=palm_error,
            support_force=obs.support_force,
            robot_height=robot_height,
            robot_tilt=robot_tilt,
            action_rate=(self.actions - self.previous_actions)
            .square()
            .mean(dim=(1, 2)),
            invalid=invalid,
        )
        self.held_steps.copy_(result.held_steps)
        agent_support = obs.support_force.sum(dim=-1)
        imbalance = (
            agent_support[:, 0] - agent_support[:, -1]
        ).abs() / agent_support.sum(dim=1).clamp_min(1.0)
        bilateral = (obs.support_force > 0.5).all(dim=-1)
        self.first_support.copy_(
            torch.where(
                bilateral & (self.first_support < 0),
                self.progress[:, None],
                self.first_support,
            )
        )
        support_time = torch.where(
            self.first_support >= 0, self.first_support, self.progress[:, None]
        )
        lag = (
            support_time[:, 0] - support_time[:, -1]
        ).abs() * self.cfg.control_dt
        metrics = {
            "coordination_lag_seconds": lag,
            "min_robot_height": robot_height.min(dim=1).values,
            "box_position_error_m": torch.sqrt(
                xy_error.square() + (lift - self.cfg.lift_height).square()
            ),
            "box_tilt_rad": tilt,
            "lift_m": lift,
            "contact_fraction": (obs.support_force > 0.5)
            .float()
            .mean(dim=(1, 2)),
            "support_imbalance": imbalance,
            "invalid": invalid.float(),
        }
        metrics = {
            key: torch.where(invalid, 0.0, value)
            if key != "invalid"
            else value
            for key, value in metrics.items()
        }
        return CarryStep(self._sanitize(obs), result, metrics)


def step_populations(
    sim, populations: list[BoxCarryEnv], actions: list[torch.Tensor]
) -> list[CarryStep]:
    """Advance physics once per substep for both independent populations."""
    for env, action in zip(populations, actions, strict=True):
        env.set_actions(action)
    dt = populations[0].cfg.physics_dt
    for _ in range(populations[0].cfg.decimation):
        for env in populations:
            env.apply_targets()
        sim.step(render=False)
        for env in populations:
            env.scene.update(dt)
    return [env.finish_step() for env in populations]
