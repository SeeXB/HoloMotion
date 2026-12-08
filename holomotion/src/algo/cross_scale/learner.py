"""Independent actors with per-agent PPO ratios and an environment critic."""

from dataclasses import dataclass

import torch
from tensordict import TensorDict, tensorclass
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from holomotion.src.algo.algo_utils import PpoTransition, RolloutStorage


@dataclass(frozen=True)
class LearnerConfig:
    horizon: int = 32
    epochs: int = 4
    batches: int = 4
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2


def _mlp(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, 128),
        nn.ELU(),
        nn.Linear(128, 128),
        nn.ELU(),
        nn.Linear(128, outputs),
    )


class CarryActor(nn.Module):
    def __init__(self, inputs: int, actions: int):
        super().__init__()
        self.policy = _mlp(inputs, actions)
        nn.init.orthogonal_(self.policy[-1].weight, gain=0.01)
        nn.init.zeros_(self.policy[-1].bias)
        self.log_std = nn.Parameter(torch.full((actions,), -2.3))

    def forward(self, local_obs):
        return self.policy(local_obs)

    def distribution(self, local_obs):
        return Normal(self(local_obs), self.log_std.clamp(-4.0, 0.5).exp())


class CoordinationActor(CarryActor):
    """Local residual on a frozen independently trained single R1 actor."""

    def __init__(self, inputs, actions, solo_weights):
        super().__init__(inputs, actions)
        self.base = CarryActor(inputs, actions)
        self.base.load_state_dict(solo_weights)
        self.base.requires_grad_(False)
        nn.init.zeros_(self.policy[-1].weight)

    def forward(self, local_obs):
        return self.base(local_obs) + super().forward(local_obs)


@dataclass
class Sample:
    actions: torch.Tensor
    log_prob: torch.Tensor
    value: torch.Tensor


@tensorclass(shadow=True)
class CarryTransition:
    FIELD_SPECS = {
        k: PpoTransition.FIELD_SPECS[k]
        for k in (
            "obs",
            "actions",
            "values",
            "rewards",
            "dones",
            "returns",
            "advantages",
        )
    }

    obs: TensorDict
    actions: torch.Tensor
    values: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor


class CarryLearner:
    def __init__(self, task, obs, cfg: LearnerConfig, solo_weights=None):
        self.cfg = cfg
        self.device = task.device
        self.num_envs = task.cfg.num_envs
        self.num_agents = task.cfg.num_agents
        self.action_dim = task.action_dim
        actor_args = (obs.actor.shape[-1], self.action_dim)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(task.cfg.seed)
            self.actor = (
                CarryActor(*actor_args)
                if solo_weights is None
                else CoordinationActor(*actor_args, solo_weights)
            ).to(self.device)
            self.critic = _mlp(obs.critic.shape[-1], 1).to(self.device)
        self.actor_optimizer = torch.optim.Adam(
            [p for p in self.actor.parameters() if p.requires_grad],
            lr=cfg.learning_rate,
        )
        self.transfer_optimizer = None
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=cfg.learning_rate
        )
        self.rng = torch.Generator(device=self.device).manual_seed(
            task.cfg.seed
        )
        template = TensorDict(
            {
                "actor": obs.actor,
                "critic": obs.critic,
                "agent_log_prob": obs.actor.new_zeros(obs.actor.shape[:2]),
            },
            batch_size=[self.num_envs],
        )
        self.storage = RolloutStorage(
            self.num_envs,
            cfg.horizon,
            template,
            (self.num_agents * self.action_dim,),
            device=self.device,
            transition_cls=CarryTransition,
        )

    @torch.no_grad()
    def sample(self, obs):
        dist = self.actor.distribution(obs.actor)
        noise = torch.randn(
            dist.loc.shape, device=self.device, generator=self.rng
        )
        actions = dist.loc + dist.scale * noise
        return Sample(
            actions,
            dist.log_prob(actions).sum(dim=-1),
            self.critic(obs.critic),
        )

    @torch.no_grad()
    def record(self, obs, sample: Sample, step):
        outcome = step.outcome
        # GAE stops at a reset. Timeout transitions bootstrap from the state
        # before the reset and terminal successes/failures bootstrap with zero.
        next_value = self.critic(step.observation.critic).squeeze(-1)
        reward = outcome.reward + self.cfg.gamma * torch.where(
            outcome.truncated, next_value, 0.0
        )
        td = TensorDict(
            {
                "actor": obs.actor,
                "critic": obs.critic,
                "agent_log_prob": sample.log_prob,
            },
            batch_size=[self.num_envs],
        )
        self.storage.add(
            CarryTransition(
                obs=td,
                actions=sample.actions.flatten(1),
                values=sample.value,
                returns=torch.zeros_like(sample.value),
                advantages=torch.zeros_like(sample.value),
                rewards=reward[:, None],
                dones=(outcome.terminated | outcome.truncated)[:, None],
                batch_size=[self.num_envs],
            )
        )

    def update(self, obs):
        cfg = self.cfg
        with torch.no_grad():
            self.storage.compute_returns(
                self.critic(obs.critic), cfg.gamma, cfg.gae_lambda
            )
            raw_advantage = self.storage.data["advantages"].flatten().clone()
            self.storage.normalize_advantages_global()
        totals = torch.zeros(2, device=self.device)
        batches = 0
        for batch in self.storage.iter_minibatches(
            cfg.batches, cfg.epochs, generator=self.rng
        ):
            dist = self.actor.distribution(batch.obs["actor"])
            actions = batch.actions.reshape(
                -1, self.num_agents, self.action_dim
            )
            log_prob = dist.log_prob(actions).sum(dim=-1)
            ratio = (log_prob - batch.obs["agent_log_prob"]).exp()
            advantage = batch.advantages
            surrogate = torch.minimum(
                ratio * advantage,
                ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * advantage,
            )
            actor_loss = (
                -surrogate.mean() - 0.001 * dist.entropy().sum(-1).mean()
            )
            critic_loss = F.mse_loss(
                self.critic(batch.obs["critic"]), batch.returns
            )
            self.actor_optimizer.zero_grad(set_to_none=True)
            self.critic_optimizer.zero_grad(set_to_none=True)
            (actor_loss + critic_loss).backward()
            nn.utils.clip_grad_norm_(
                self.actor.parameters(), 1.0, error_if_nonfinite=True
            )
            nn.utils.clip_grad_norm_(
                self.critic.parameters(), 1.0, error_if_nonfinite=True
            )
            self.actor_optimizer.step()
            self.critic_optimizer.step()
            totals += torch.stack((actor_loss.detach(), critic_loss.detach()))
            batches += 1
        self.storage.clear()
        actor_loss, critic_loss = (totals / batches).tolist()
        return raw_advantage, {
            "actor_loss": actor_loss,
            "critic_loss": critic_loss,
        }

    def imitate(self, batch, coefficient: float):
        if self.transfer_optimizer is None:
            self.transfer_optimizer = torch.optim.Adam(
                [p for p in self.actor.parameters() if p.requires_grad],
                lr=coefficient * self.cfg.learning_rate,
            )
        self.transfer_optimizer.zero_grad(set_to_none=True)
        error = (
            self.actor(batch.observations).tanh() - batch.actions
        ).square()
        error = error.mean(dim=(1, 2))
        loss = (batch.weights * error).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(
            self.actor.parameters(), 1.0, error_if_nonfinite=True
        )
        self.transfer_optimizer.step()
        return loss.item()

    def state_dict(self):
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "transfer_optimizer": (
                self.transfer_optimizer.state_dict()
                if self.transfer_optimizer
                else None
            ),
        }
