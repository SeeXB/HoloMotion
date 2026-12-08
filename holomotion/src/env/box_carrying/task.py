"""Tensorized reward and success criteria for static box lifting."""

from dataclasses import dataclass

import torch

from holomotion.src.env.box_carrying.config import CarryConfig


@dataclass
class LiftOutcome:
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    success: torch.Tensor
    failure: torch.Tensor
    drop: torch.Tensor
    fall: torch.Tensor
    held_steps: torch.Tensor


def score_lift(
    cfg: CarryConfig,
    *,
    progress: torch.Tensor,
    held_steps: torch.Tensor,
    lift: torch.Tensor,
    xy_error: torch.Tensor,
    box_tilt: torch.Tensor,
    box_speed: torch.Tensor,
    palm_error: torch.Tensor,
    support_force: torch.Tensor,
    robot_height: torch.Tensor,
    robot_tilt: torch.Tensor,
    action_rate: torch.Tensor,
    invalid: torch.Tensor,
) -> LiftOutcome:
    supporting = support_force > 0.5
    supported = supporting.all(dim=(-1, -2))
    fell = ((robot_height < 0.51) | (robot_tilt > 0.9)).any(dim=-1)
    drop = (lift < -0.045) | (box_tilt > 0.9)
    failure = fell | drop | invalid | (xy_error > 0.30)
    stable_lift = (lift >= cfg.lift_height - 0.012) & (xy_error < 0.05)
    stable_lift &= (
        (box_tilt < 0.22) & (box_speed < 0.12) & supported & ~failure
    )
    held_steps = torch.where(stable_lift, held_steps + 1, 0)
    success = held_steps >= max(1, round(cfg.hold_seconds / cfg.control_dt))
    terminated = failure | success
    truncated = (
        progress >= round(cfg.episode_seconds / cfg.control_dt)
    ) & ~terminated

    lift_fraction = (lift / cfg.lift_height).clamp(0.0, 1.0)
    approach = torch.exp(-12.0 * palm_error.mean(dim=(-1, -2)))
    hand_support = (support_force / 2.0).clamp(0.0, 1.0)
    contact = hand_support.mean(dim=(-1, -2))
    weakest_agent = hand_support.mean(dim=-1).min(dim=-1).values
    level_lift = lift_fraction * torch.exp(-3.0 * box_tilt)
    reward = (
        0.8 * approach
        + 0.5 * contact
        + (0.5 + 2.0 * weakest_agent) * level_lift
        + 0.6 * stable_lift.float()
        - 1.5 * xy_error
        - 0.8 * box_tilt
        - 0.08 * action_rate
        + 6.0 * success.float()
        - 4.0 * failure.float()
    )
    reward = torch.where(invalid, -4.0, reward)
    return LiftOutcome(
        reward, terminated, truncated, success, failure, drop, fell, held_steps
    )
