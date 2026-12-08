"""Shared physical task settings for SoloCarry and CoCarry."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CarryConfig:
    num_envs: int
    num_agents: int
    seed: int
    physics_dt: float = 0.005
    decimation: int = 4
    episode_seconds: float = 5.0
    box_size: tuple[float, float, float] = (0.32, 0.48, 0.11)
    box_mass: float = 1.5
    stand_height: float = 0.867
    lift_height: float = 0.065
    hold_seconds: float = 0.35
    reset_xy_noise: float = 0.008
    env_spacing: float = 4.0
    solo_distance: float = 0.318
    co_distance: float = 0.415

    def __post_init__(self):
        if self.num_envs < 1 or self.num_agents not in (1, 2):
            raise ValueError(
                "Carry requires at least one environment and one or two agents"
            )
        physical = (
            self.physics_dt,
            self.episode_seconds,
            self.hold_seconds,
            self.box_mass,
            self.lift_height,
            self.env_spacing,
            self.stand_height,
            self.solo_distance,
            self.co_distance,
            *self.box_size,
        )
        if not all(math.isfinite(x) and x > 0 for x in physical):
            raise ValueError(
                "Carry dimensions, mass and time must be positive"
            )
        if (
            self.decimation < 1
            or self.episode_seconds < self.control_dt
            or not math.isfinite(self.reset_xy_noise)
            or self.reset_xy_noise < 0
        ):
            raise ValueError("Invalid carry timing or reset noise")

    @property
    def control_dt(self) -> float:
        return self.physics_dt * self.decimation
