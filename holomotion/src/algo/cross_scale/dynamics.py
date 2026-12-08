"""One-step SuperMimic box dynamics, conditioned on one or two R1s."""

import torch
from torch import nn

from holomotion.src.algo.supermimic.networks import WorldModel, mlp
from holomotion.src.env.reference_tracking.rotations import so3_log


def box_state(raw):
    """Interpret the box pose/velocity as a rigid body with zero joints."""
    xy = raw[..., 3:9].reshape(*raw.shape[:-1], 3, 2)
    x, y = xy.unbind(dim=-1)
    rotation = torch.stack((x, y, torch.cross(x, y, dim=-1)), dim=-1)
    joints = raw[..., :0]
    return (
        raw[..., :3],
        rotation,
        raw[..., 9:12],
        raw[..., 12:15],
        joints,
        joints,
    )


class BoxDynamics(nn.Module):
    def __init__(self, observation_dim, action_dim, num_agents, device):
        super().__init__()
        self.robot_encoder = mlp(observation_dim, [64], 16)
        self.model = WorldModel(
            hidden=(128, 128),
            num_joints=0,
            action_dim=num_agents * action_dim,
            context_dim=num_agents * 16,
        )
        self.to(device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)

    def learn(self, experience, num_envs):
        valid_ids = experience.valid.nonzero(as_tuple=True)[0]
        # Keep a fixed subset of slots out of the fitting data for multi-env
        # runs. Single-env debug uses every fifth transition as a holdout.
        holdout = (
            (experience.env_slot[valid_ids] == num_envs - 1)
            if num_envs > 1
            else (valid_ids % 5 == 0)
        )
        train_ids = valid_ids[~holdout][-1024:]
        validation_ids = valid_ids[holdout][-1024:]
        if not train_ids.numel() or not validation_ids.numel():
            return {}

        before = box_state(experience.box_before[train_ids])
        after = box_state(experience.box_after[train_ids])
        context = self.robot_encoder(
            experience.observation[train_ids]
        ).flatten(1)
        actions = experience.action[train_ids].flatten(1)
        features = self.model.inputs(before, actions, context)
        target = self.model.targets(before, after)
        # Update moments on the fitting slice. Held-out transitions do not
        # affect the learned weights or either normalizer.
        self.model.in_norm.update(features.detach(), inputs_finite=True)
        self.model.out_norm.update(target, inputs_finite=True)
        prediction = self.model.net(self.model.in_norm(features))
        loss = (prediction - self.model.out_norm(target)).square().mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            self.parameters(), 1.0, error_if_nonfinite=True
        )
        self.optimizer.step()

        with torch.no_grad():
            val0 = box_state(experience.box_before[validation_ids])
            val1 = box_state(experience.box_after[validation_ids])
            val_context = self.robot_encoder(
                experience.observation[validation_ids]
            ).flatten(1)
            pred = self.model.step(
                val0, experience.action[validation_ids].flatten(1), val_context
            )
            position_error = (pred[0] - val1[0]).norm(dim=-1)
            persistence_error = (val0[0] - val1[0]).norm(dim=-1)
            rotation_error = so3_log(pred[1].transpose(-1, -2) @ val1[1]).norm(
                dim=-1
            )
        return {
            "regression_loss": loss.item(),
            "position_mae_m": position_error.mean().item(),
            "orientation_mae_rad": rotation_error.mean().item(),
            "persistence_mae_m": persistence_error.mean().item(),
        }

    @torch.no_grad()
    def reweight(self, experience, batch):
        # Weight physically observed target actions by how consistently the
        # model predicts their box velocity and pose. Keep the original
        # weights when prediction metrics are unavailable.
        chosen = batch.chosen_ids
        before = box_state(experience.box_before[chosen])
        after = box_state(experience.box_after[chosen])
        context = self.robot_encoder(batch.observations).flatten(1)
        predicted = self.model.step(before, batch.actions.flatten(1), context)
        error = self.model.state_error(predicted, after)
        normalized = error / self.model.out_norm.std()
        confidence = (-normalized.square().mean(dim=-1).clamp_max(4)).exp()
        weights = batch.weights * confidence
        batch.weights = weights / weights.mean().clamp_min(1e-8)
