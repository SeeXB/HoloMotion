"""WEAVE tensors for HoloMotion's PyTorch SuperMimic learner.

A replay row is one scene. Only the actor folds the role axis into its batch.
The critic and world model each see one box and all robots in that scene.
"""

import torch
from torch import nn
from torch.nn import functional as F

from holomotion.scripts.weave_hoi.inputs import DT
from holomotion.scripts.weave_hoi.lift.dynamics import (
    Dynamics,
    feature,
    parts,
    points,
    rows,
)
from holomotion.scripts.weave_hoi.lift.reference import LENGTH
from holomotion.scripts.weave_hoi.lift.task import Task, matrix
from holomotion.src.algo.supermimic.critic_transformer import (
    DenseTransformerCritic,
)
from holomotion.src.algo.supermimic.learner import ReferenceLearner
from holomotion.src.algo.supermimic.networks import RunningNorm
from holomotion.src.algo.supermimic.transformer import SharedTransformerPolicy
from holomotion.src.env.reference_tracking.robot import action_scale
from holomotion.src.env.reference_tracking.rotations import (
    mat_to_quat,
    so3_exp,
)


class Actuation(nn.Module):
    """Convert raw policy actions to PD setpoints."""

    def __init__(self, clip, default):
        super().__init__()
        scale = [action_scale(name) for name in clip.joints[:29]] + [1.0] * 12
        self.register_buffer("scale", default.new_tensor(scale))
        self.register_buffer("offset", default.detach().clone())

    def forward(self, action):
        return self.offset + self.scale * action


class LiftMDP(Task):
    def __init__(self, clip, default):
        super().__init__(clip)
        self.drive = Actuation(clip, default)
        self.n = clip.agents
        self.width = clip.states.size(-1)
        self.obs_dim = (self.obs_dim - self.preview.size(-1)) * self.n
        # Future goals at 5, 10, 15 and 20 frames. No measured future states.
        self.goals = self.preview[..., 50:].flatten(1)
        self.goal_dim = self.goals.size(-1)
        self.clip_id = torch.zeros(
            LENGTH, dtype=torch.long, device=clip.device
        )
        self.clip_end = self.clip_id.new_tensor([LENGTH - 1])
        self.max_step_reward = (
            float(self.rewards.weights.clamp_min(0).sum()) * 0.02
        )

    def goal(self, frame, count):
        if count != 4:
            raise ValueError("WEAVE goal offsets require four frames")
        return self.goals[frame]

    def unpack_state(self, packed):
        # Store the contact-loss timer across replay starts. Predicted logits
        # are only used in world supervision and never read from the future.
        state, lost, frame = packed.split([self.width, self.n, 1], dim=-1)
        return (
            state,
            lost,
            frame.squeeze(-1).long(),
            state.new_zeros((*state.shape[:-1], self.n, 16)),
        )

    def obs(self, state, previous, xi, f):
        s = state[0].reshape(-1, self.width)
        prev = previous.reshape(-1, self.n, 41)
        obs = self.observe(s, f.reshape(-1), prev, raw_action=True)
        return obs.reshape(*f.shape, self.obs_dim)

    @staticmethod
    def add_noise(obs):
        # No second source of exploration beyond SuperMimic's collection noise.
        return obs

    def critic_features(self, state, f, xi):
        return torch.cat((state[0], state[1]), dim=-1)

    def reward(self, state, f, a, prev):
        return super().reward(
            state[0],
            f,
            a.reshape(-1, self.n, 41),
            prev.reshape(-1, self.n, 41),
        )

    def soft_termination(self, state, f):
        s, lost = state[:2]
        r = rows(s)
        severity = torch.stack(
            (
                (r[..., :3] - self.c.root[f, :, :3]).norm(dim=-1).amax(-1)
                / 0.25,
                (matrix(r)[..., 2, 2] - matrix(self.c.root[f])[..., 2, 2])
                .abs()
                .amax(-1)
                / 0.8,
                (points(r)[..., 12:, 2] - self.c.points[f, :, 12:, 2])
                .abs()
                .flatten(1)
                .amax(-1)
                / 0.25,
                (s[:, :3] - self.c.box[f, :3]).norm(dim=-1) / 0.25,
                (matrix(s)[:, 2, 2] - matrix(self.c.box[f])[:, 2, 2]).abs()
                / 0.3,
            ),
            -1,
        ).amax(-1)
        return torch.where(
            lost.amax(-1) >= 10, 1.0, torch.sigmoid((severity - 1) / 0.05)
        )


class RoleNorm(RunningNorm):
    def update(self, x, **kwargs):
        super().update(x.reshape(-1, self.mean.numel()), **kwargs)


class LiftActor(SharedTransformerPolicy):
    """Shared weights with one independent HoloMotion KV history per G1."""

    def __init__(self, args, mdp):
        n = mdp.n
        super().__init__(
            mdp.obs_dim // n,
            mdp.goal_dim // n,
            args.hist,
            action_dim=41,
            kv_reuse=True,
            action_head_scale=args.actor_head_scale,
        )
        self.n = n
        self.obs_norm = RoleNorm(mdp.obs_dim // n)
        self.goal_norm = RoleNorm(mdp.goal_dim // n)

    def _roles(self, x):
        if x.ndim == 2:
            return x.reshape(len(x) * self.n, -1)
        return x.unflatten(-1, (self.n, -1)).transpose(1, 2).flatten(0, 1)

    def _token(self, obs, goal):
        return super()._token(self._roles(obs), self._roles(goal))

    def rollout_action(self, obs, goal, fresh=None):
        fresh = None if fresh is None else fresh.repeat_interleave(self.n)
        return super().rollout_action(obs, goal, fresh).reshape(len(obs), -1)

    def training_step(self, token, state):
        action, cache = super().training_step(token, state)
        return action.reshape(-1, self.n * 41), cache


class PreviewActor(LiftActor):
    """Residual over the nearest visible G1 goal, in native action units."""

    gain = 0.75
    excluded = ("waist_", "_wrist_pitch_", "_wrist_yaw_")

    @classmethod
    def exclusions(cls, mdp):
        if getattr(mdp, "wrist_pitch_preview", False):
            return tuple(k for k in cls.excluded if k != "_wrist_pitch_")
        return cls.excluded

    def __init__(self, args, mdp):
        super().__init__(args, mdp)
        # Both roles use the same actuator names and preview mask.
        self.excluded = self.exclusions(mdp)
        names = [mdp.c.joints[j] for j in mdp.c.active]
        mask = mdp.drive.scale.new_tensor(
            [not any(part in name for part in self.excluded) for name in names]
        )
        self.register_buffer(
            "base", mdp.drive.offset.clone(), persistent=False
        )
        self.register_buffer(
            "gain_per_rad",
            mask * self.gain / mdp.drive.scale,
            persistent=False,
        )

    def _preview(self, token):
        # The policy token already contains the four normalized previews.
        # Invert only the 41 joint coordinates of its first one. The same
        # live normalization buffers are used during graph capture and replay.
        norm = self.goal_norm
        goal = token[..., -norm.mean.numel() :][..., :41]
        command = goal * norm.std()[:41] + norm.mean[:41]
        return (command - self.base) * self.gain_per_rad

    def _step(self, token, state):
        action, memory = super()._step(token, state)
        return action + self._preview(token), memory

    def training_step(self, token, state):
        action, memory = super().training_step(token, state)
        return action + self._preview(token).reshape_as(action), memory

    def forward(self, obs_hist, goal):
        action = super().forward(obs_hist, goal)
        command = self._roles(goal)[..., :41]
        raw = action + (command - self.base) * self.gain_per_rad
        return raw.reshape(len(goal), -1)


class _VelocityHead(nn.Module):
    """Keep the original head layout and use only one rotation predictor."""

    def forward(self, outputs):
        return torch.cat(
            (
                outputs[..., :3],
                torch.zeros_like(outputs[..., 3:7]),
                outputs[..., 7:],
            ),
            -1,
        )


def rotation_residual(prediction, target):
    """Use the equivalent target quaternion closest to the prediction."""
    opposite = (prediction * target).sum(-1, keepdim=True) < 0
    return prediction - torch.where(opposite, -target, target)


class LiftWorld(Dynamics):
    def __init__(self, args, mdp):
        super().__init__(
            mdp.n, prediction_mode=args.wm_prediction, hidden=(2048,) * 3
        )
        self.mdp = mdp
        self.drive = mdp.drive
        self.integrate_pelvis = (
            mdp.n == 1 and args.wm_prediction == "velocity_integrator"
        )
        if self.integrate_pelvis:
            self.extra.append(_VelocityHead())

    def forward(self, s, action, with_body=False, *, targets=None):
        scene, aux = super().forward(s, action, with_body, targets=targets)
        if not self.integrate_pelvis:
            return scene, aux
        # The head predicts world angular velocity. The same semi-implicit
        # substep weighting as the box integrator gives a world rotation
        # increment, which acts from the left. FK has already advanced all
        # joints about the previous orientation at the new pelvis position.
        old, new = rows(s), rows(scene)
        omega = torch.lerp(
            old[..., 10:13], new[..., 10:13], self.core.substep_coeff
        )
        turn = so3_exp(omega * DT)
        q = mat_to_quat(turn @ matrix(old))
        origin = new[..., None, :3]

        def advance(x):
            return (x - origin) @ turn.transpose(-1, -2) + origin

        sites = advance(points(new)).flatten(-2)
        body = torch.cat(
            (new[..., :3], q, new[..., 7:119], sites, new[..., 167:]), -1
        )
        if with_body:
            pos, rot = aux
            aux = advance(pos), turn.unsqueeze(-3) @ rot
        return torch.cat((scene[..., :13], body.flatten(-2)), -1), aux

    @property
    def in_norm(self):
        return self.core.in_norm

    @property
    def out_norm(self):
        return self.core.out_norm

    def muon_hidden_layers(self):
        return [
            m
            for net in (self.core.net, self.extra)
            for m in [layer for layer in net if isinstance(layer, nn.Linear)][
                1:-1
            ]
        ]

    def inputs(self, state, action, xi):
        targets = self.drive(action.reshape(-1, self.n, 41))
        return self.core.inputs(
            parts(state[0]), action, feature(state[0], targets)
        )

    def targets(self, state, after):
        return self.core.targets(parts(state[0]), parts(after[0]))

    def step(self, state, action, xi):
        s, lost, frame, _ = state
        raw = action.reshape(-1, self.n, 41)
        pred, logits = self(s, raw, targets=self.drive(raw))
        f = (frame + 1).clamp_max(LENGTH - 1)
        _, lost = self.mdp.failed(pred, f, lost)
        return pred, lost, f, logits

    def state_error(self, prediction, target):
        return self.core.state_error(parts(prediction[0]), parts(target[0]))


class LiftCritic(DenseTransformerCritic):
    """Evaluate independent time rows without a 25 x 4096 attention batch."""

    def forward(self, x):
        if not torch.is_grad_enabled() and x.ndim == 3:
            # The attention tokens are state and goal within one scene.
            # Keep the time axis for the original lambda returns.
            value = super().forward
            return torch.stack([value(row) for row in x])
        return super().forward(x)

    def _value(self, x):
        if (
            torch.is_grad_enabled()
            and self.token_types.requires_grad
            and hasattr(self, "compiled_training_value")
        ):
            return self.compiled_training_value(x)
        return super()._value(x)

    def compile_training(self):
        self.compiled_training_value = torch.compile(
            super()._value, dynamic=False, fullgraph=True
        )


class LiftLearner(ReferenceLearner):
    """G1 and object dimensions and additional supervised labels."""

    def _build_models(self, args, mdp):
        self.actor_regularizer = getattr(mdp, "exchange", None)
        self.wm = LiftWorld(args, mdp).to(self.dev)
        self.pi = PreviewActor(args, mdp).to(self.dev)
        self.critic = LiftCritic(mdp.width + mdp.n, mdp.goal_dim).to(self.dev)

    def _configure_kernels(self, args):
        if not args.training_cuda_graph:
            return super()._configure_kernels(args)
        from holomotion.scripts.weave_hoi.lift.graphs import Rollout

        # The length-8 model loss uses ReferenceLearner's FixedStepGraph.
        # The WEAVE surface query is a Warp kernel, captured directly by CUDA.
        rollout = Rollout(self)
        self.imag_step = rollout.imagine
        self.reward_term = rollout.reward
        self.world_loss = self._world_loss
        self.critic_input_c = self._critic_input
        self.critic.compile_training()

    def _configure_training(self, args, mdp):
        super()._configure_training(args, mdp)
        floor = self.ERR_FLOOR
        self.ERR_FLOOR = torch.cat(
            (
                floor[:12],
                floor[12].expand(53 * mdp.n),
                floor[-1].expand(53 * mdp.n),
            )
        )

    def _wm_err(self, prediction, s1, mask):
        loss, last = super()._wm_err(prediction, s1, mask)
        r = rows(prediction[0])
        t = rows(s1[..., : self.mdp.width])
        # Apply the same replay mask to auxiliary physical labels.
        feet = torch.cat((t[..., 169:171], (t[..., 171:173] == 0).float()), -1)
        labels = torch.cat(((t[..., -12:] > 1).float(), feet), -1)
        aux = F.binary_cross_entropy_with_logits(
            prediction[3], labels, reduction="none"
        ).mean(-1)
        aux += ((r[..., :3] - t[..., :3]) / 0.03).square().mean(-1)
        aux += (
            (rotation_residual(r[..., 3:7], t[..., 3:7]) / 0.08)
            .square()
            .mean(-1)
        )
        aux += ((r[..., 7:13] - t[..., 7:13]) / 1.5).square().mean(-1)
        aux += ((r[..., 167:169] - t[..., 167:169]) / 1.0).square().mean(-1)
        aux += (
            ((r[..., -12:] - t[..., -12:].clamp(0, 5)) / 5).square().mean(-1)
        )
        return loss + (aux.mean(-1) * mask).mean(), last
