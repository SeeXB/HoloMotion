"""Task-local PPO/MAPPO and differentiable HoloMotion SuperMimic updates."""

import torch
from torch import nn

from holomotion.scripts.weave_hoi.lift.accelerate import Backward, apply_grad
from holomotion.scripts.weave_hoi.lift.collect import H
from holomotion.scripts.weave_hoi.lift.proxy import FEATURES, plan_loss
from holomotion.scripts.weave_hoi.lift.reference import LENGTH, WINDOW
from holomotion.scripts.weave_hoi.lift.task import Task
from holomotion.src.algo.supermimic.imagination import set_requires_grad
from holomotion.src.algo.supermimic.networks import mlp
from holomotion.src.algo.supermimic.value_bound import torch_lambda_returns

GAMMA, LAM, CLIP = 0.99, 0.95, 0.2
ROLLOUT, EPOCHS, MINIBATCHES = 32, 3, 4
REPLAY_STEPS = 1000
UTD = "0.4"
MONITOR = 400
UPDATES = 30000
SAVE = 2000
EVAL = 10000
ENVIRONMENTS = 4096


class Actor(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.planner = mlp(dim, [256, 128], WINDOW * FEATURES)
        self.controller = mlp(dim + WINDOW * FEATURES, [512, 256, 128], 41)
        with torch.no_grad():
            self.controller[-1].weight.mul_(0.02)
            self.controller[-1].bias.zero_()
        self.log_sigma = nn.Parameter(torch.full((41,), -1.7))

    def forward(self, obs):
        plan = self.planner(obs)
        # The PD target is bounded once, at the actual joint limits. Do not
        # kill the gradient of both hips with an extra output tanh.
        return self.controller(torch.cat((obs, plan.tanh()), -1))

    def std(self):
        return self.log_sigma.clamp(-3.8, -1.2).exp()


def optimize(model, opt, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grad = nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    opt.step()
    return grad


def logp(draw, mean, sigma):
    return (-0.5 * ((draw - mean) / sigma).square() - sigma.log()).sum(-1)


class Learner:
    def __init__(self, c, world):
        self.task = Task(c)
        self.c = c
        self.world = world
        self.actor = Actor(self.task.obs_dim).to(c.device)
        self.critic = mlp(self.task.obs_dim * c.agents, [512, 256, 128], 1).to(
            c.device
        )
        self.scale = c.q.new_tensor([0.3] * 29 + [0.22] * 12)

        def adam(model, lr):
            return torch.optim.AdamW(
                model.parameters(), lr=lr, fused=c.q.is_cuda
            )

        self.policy_opt = adam(self.actor, 3e-4)
        self.value_opt = adam(self.critic, 5e-4)
        self.imagine_opt = adam(self.actor, 1.0e-5)
        self.world_opt = adam(world, 2.5e-6)
        self.trajectory_grad = Backward(
            self._trajectory_loss, self.actor, self.critic
        )
        self.model_grad = Backward(self._world_loss, self.world)

    def value(self, obs):
        return self.critic(obs.flatten(-2)).squeeze(-1)

    def command(self, t, draw):
        return (self.c.command[t + 1] + self.scale * draw).clamp(
            self.c.lower, self.c.upper
        )

    def _world_loss(self, s, a):
        return (self.world.loss(s, a),)

    def fit_world(self, s, a):
        (loss,) = self.model_grad(s, a)
        apply_grad(self.world, self.world_opt)
        return loss

    def imagined(self, s, t, prev, lost):
        _, policy_loss = self.trajectory_grad(s, t, prev, lost)
        grad = apply_grad(self.actor, self.imagine_opt)
        apply_grad(self.critic, self.value_opt)
        return policy_loss, grad

    def _trajectory_loss(self, s, t, prev, lost):
        set_requires_grad(self.world, False)
        set_requires_grad(self.critic, False)
        try:
            obs = self.task.observe(s, t, prev)
            observations = [obs.detach()]
            rewards = []
            dones = []
            for _ in range(H):
                mean = self.actor(obs)
                draw = (
                    mean + torch.randn_like(mean) * self.actor.std().detach()
                )
                a = self.command(t, draw)
                s, body = self.world(s, a, with_body=True)
                t = t + 1
                reward = self.task.reward(s, t, a, prev, body)
                flags, lost = self.task.failed(s, t, lost)
                done = flags.any(-1) | (t == LENGTH - 1)
                rewards.append(reward)
                dones.append(done.float())
                obs = self.task.observe(s, t, a)
                observations.append(obs.detach())
                prev = a
            rew = torch.stack(rewards)
            done = torch.stack(dones)
            alive = (1 - done).cumprod(0)
            survival = torch.cat((torch.ones_like(rew[:1]), alive[:-1]))
            discount = GAMMA ** torch.arange(H, device=t.device, dtype=s.dtype)
            objective = (discount[:, None] * survival * rew).sum(0)
            # Bootstrap from the resulting pose without a direct gradient
            # shortcut through the critic's previous-action input.
            last = self.task.observe(s, t, prev.detach())
            objective = objective + GAMMA**H * alive[-1] * self.value(
                last
            ).clamp_max(26.0)
            loss = -objective.mean()
        finally:
            set_requires_grad(self.critic, True)
            set_requires_grad(self.world, True)
        x = torch.stack(observations)
        values = self.value(x)
        target = torch_lambda_returns(
            rew.detach(), done, values.detach(), GAMMA, LAM
        )
        error = (target - values[:-1]).square() * survival
        value_loss = error.sum() / survival.sum().clamp_min(1.0)
        return loss + value_loss, loss

    def ppo(self, b, aux):
        values = torch.cat((b["value"], b["bootstrap"][None]))
        returns = torch_lambda_returns(
            b["reward"], b["done"].float(), values, GAMMA, LAM
        )
        adv = (returns - b["value"]).flatten()
        adv = (adv - adv.mean()) / adv.std().clamp_min(1.0e-6)
        dev = adv.device
        means = []
        for _ in range(EPOCHS):
            for idx in torch.randperm(len(adv), device=dev).chunk(MINIBATCHES):
                obs = b["obs"].flatten(0, 1)[idx]
                sigma = self.actor.std()
                mean = self.actor(obs)
                delta = (
                    logp(b["draw"].flatten(0, 1)[idx], mean, sigma)
                    - b["logp"].flatten(0, 1)[idx]
                )
                ratio = delta.exp()
                policy = -torch.minimum(
                    ratio * adv[idx, None],
                    ratio.clamp(1 - CLIP, 1 + CLIP) * adv[idx, None],
                ).mean()
                entropy = sigma.log().sum()
                auxloss = policy.new_zeros(())
                if aux is not None:
                    states, targets, _ = aux
                    ids = torch.randint(len(states), (1024,), device=dev)
                    pred = self.actor.planner(states[ids]).unflatten(
                        -1, (WINDOW, FEATURES)
                    )
                    auxloss = plan_loss(pred, targets[ids])
                loss = policy - 0.005 * entropy + 0.1 * auxloss
                optimize(self.actor, self.policy_opt, loss)
                v = self.value(obs)
                old = b["value"].flatten()[idx]
                vclip = old + (v - old).clamp(-CLIP, CLIP)
                y = returns.flatten()[idx]
                vf = torch.maximum(
                    (v - y).square(), (vclip - y).square()
                ).mean()
                optimize(self.critic, self.value_opt, vf)
                with torch.no_grad():
                    kl = ((ratio - 1) - delta).mean()
                    rate = self.policy_opt.param_groups[0]["lr"]
                    if kl > 0.02:
                        rate = max(1e-6, rate / 1.2)
                    elif kl < 0.005:
                        rate = min(3e-4, rate * 1.2)
                    self.policy_opt.param_groups[0]["lr"] = rate
                    means.append(torch.stack((policy, vf, kl, auxloss)))
        return torch.stack(means).mean(0)

    def checkpoint(self):
        return {
            attr: getattr(self, attr).state_dict()
            for attr in (
                "actor",
                "critic",
                "world",
                "policy_opt",
                "value_opt",
                "imagine_opt",
                "world_opt",
            )
        }

    def restore(self, state):
        for key, value in state.items():
            getattr(self, key).load_state_dict(value)
