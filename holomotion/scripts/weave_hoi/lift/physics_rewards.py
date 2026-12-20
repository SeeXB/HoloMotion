"""Bind the pinned WEAVE reward functions to each actual G1 and its sensors."""

import sys
from types import ModuleType, SimpleNamespace

import torch

from holomotion.scripts.weave_hoi.inputs import DT
from holomotion.scripts.weave_hoi.lift.dynamics import points, rows
from holomotion.scripts.weave_hoi.lift.reference import PACKAGE
from holomotion.scripts.weave_hoi.lift.weave_rewards import (
    MDP,
    TERMS,
    upstream,
)
from holomotion.src.env.reference_tracking.rotations import (
    mat_to_quat,
    quat_to_mat,
)


def load_physical_rewards():
    # Namespace packages avoid Gym registration, while relative imports
    # continue to resolve to WEAVE's actual commands and geometry modules.
    for name, folder in [("g1_hoi_learning", PACKAGE), ("_lift_hoi_mdp", MDP)]:
        if name not in sys.modules:
            module = ModuleType(name)
            module.__path__ = [str(folder)]
            sys.modules[name] = module
    return upstream("_lift_hoi_mdp.rewards", MDP / "rewards.py")


class CommandManager:
    def __init__(self, command):
        self.motion = command

    def get_term(self, name):
        if name != "motion":
            raise KeyError(name)
        return self.motion


class Scene(dict):
    @property
    def sensors(self):
        return self


class PhysicalRewards:
    def __init__(self, env, recipe):
        from isaaclab.envs.mdp import rewards as lab

        self.weave = load_physical_rewards()
        recipe.upstream_opposition = self.weave.hand_opposition_reward.__call__
        self.lab = lab
        self.env = env
        self.recipe = recipe
        self.body_ids = recipe.kin.tracked_idx + 1
        self.ref_q = mat_to_quat(recipe.body_rot)
        self.hand = slice(None)
        self.nearest = torch.empty(env.n, 10, 3, device=env.device)
        self.verify = False
        self.parity_max = None

    def role(self, i, s, t, a, prev):
        w = self.weave
        env = self.env
        recipe = self.recipe
        c = env.clip
        robot = env.robots[i]
        data = robot.data
        r = rows(s)[:, i]
        # The contact sensor in this scene has only the 12 hand entries.
        # Place these first, followed by the 13 tracked body links.
        pos = (
            data.body_pos_w.index_select(1, self.body_ids)
            - env.origin[:, None]
        )
        quat = data.body_quat_w.index_select(1, self.body_ids)
        tips = points(r)[:, :12]
        # WEAVE indexes position and orientation by the same body list.
        hand_q = data.body_quat_w[:, c.hand_ids]
        cmd = SimpleNamespace(
            anchor_pos_w=c.root[t, i, :3],
            anchor_quat_w=c.root[t, i, 3:7],
            robot_anchor_pos_w=r[:, :3],
            robot_anchor_quat_w=r[:, 3:7],
            body_indices=slice(12, None),
            body_pos_w=torch.cat(
                (c.points[t, i, :12], recipe.body_pos[t, i]), 1
            ),
            body_quat_w=torch.cat((hand_q, self.ref_q[t, i]), 1),
            robot_body_pos_w=torch.cat((tips, pos), 1),
            robot_body_quat_w=torch.cat((hand_q, quat), 1),
            ref_obj_pos_w=recipe.obj_pos[t],
            obj_pos_w=recipe.object_origin(s, quat_to_mat(s[:, 3:7])),
            ref_obj_quat_w=c.box[t, 3:7],
            obj_quat_w=s[:, 3:7],
            ref_contact_label=c.contacts[t],
        )
        # Preserve the per-G1 slice of WEAVE's measured force matrix.
        contact = SimpleNamespace(
            data=SimpleNamespace(
                force_matrix_w=env.sensor.data.force_matrix_w[
                    :, :, i * 12 : (i + 1) * 12
                ]
            )
        )
        scene = Scene(
            robot=robot,
            contact_sensor=contact,
            feet_contact_sensor=env.feet[i],
        )
        view = SimpleNamespace(
            command_manager=CommandManager(cmd),
            scene=scene,
            step_dt=DT,
            action_manager=SimpleNamespace(
                action=a[:, i], prev_action=prev[:, i]
            ),
        )
        feet_sensor = SimpleNamespace(
            name="feet_contact_sensor", body_ids=env.sensor_ids[i]
        )
        foot_links = SimpleNamespace(name="robot", body_ids=env.foot_ids)
        body_joints = SimpleNamespace(name="robot", joint_ids=slice(0, 29))
        # These manager terms normally cache the selected indices at init.
        # Pass the exact indices for our packed tensor layout.
        opposition = SimpleNamespace(
            command=cmd,
            finger_idx=recipe.tip_ids[:, 1:],
            tips_by_hand=recipe.tip_ids,
            tip_indices=recipe.tip_ids.flatten(),
            surface_query=recipe.nearest,
            nearest_o=self.nearest,
        )
        params = recipe.params
        return dict(
            motion_anchor_pos=w.motion_anchor_position_error_exp(
                view, **params["motion_anchor_pos"]
            ),
            motion_anchor_ori=w.motion_anchor_orientation_error_exp(
                view, **params["motion_anchor_ori"]
            ),
            motion_body_pos=w.motion_body_position_error_exp(
                view, **params["motion_body_pos"]
            ),
            motion_body_ori=w.motion_body_orientation_error_exp(
                view, **params["motion_body_ori"]
            ),
            object_pos=w.object_position_error_exp(
                view, **params["object_pos"]
            ),
            object_ori=w.object_orientation_error_exp(
                view, **params["object_ori"]
            ),
            hand_opposition=w.hand_opposition_reward.__call__(
                opposition, view, **params["hand_opposition"]
            ),
            contact=w.contact_reward.__call__(
                SimpleNamespace(hand_idx=self.hand), view, **params["contact"]
            ),
            feet_air_time=w.feet_air_time(view, feet_sensor, threshold=0.3),
            feet_slide=w.feet_slide(
                view, feet_sensor, foot_links, force_threshold=0.5
            ),
            action_rate_l2=self.lab.action_rate_l2(view),
            joint_limit=self.lab.joint_pos_limits(view, body_joints),
        )

    def __call__(self, s, t, a, prev):
        values = [
            self.role(i, s, t, a, prev) for i in range(self.env.clip.agents)
        ]
        terms = {k: torch.stack([x[k] for x in values], 1) for k in TERMS}
        if self.verify:
            # Compare per role, before aggregation, on the same measured state.
            alt = self.recipe.terms(s, t, a, prev)
            diffs = torch.stack(
                [(terms[k] - alt[k]).abs().amax() for k in TERMS]
            )
            if self.parity_max is None:
                self.parity_max = diffs
            else:
                self.parity_max = torch.maximum(self.parity_max, diffs)
        return self.recipe.vector(terms)
