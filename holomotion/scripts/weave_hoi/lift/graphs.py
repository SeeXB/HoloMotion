"""Bounded-memory CUDA graphs for the native differentiable rollout.

Keep the full scene batch at every time step. Retain only boundary tensors
between steps. Recompute the local forward in the reverse pass, with the same
policy weights, running statistics, observations, noise and KV history.
"""

import torch

from holomotion.src.env.reference_tracking.fixed_step_graph import (
    FixedStepGraph,
)


class _Recompute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, op, *args):
        ctx.op = op
        inputs = args[: op.arity]
        ctx.save_for_backward(*inputs)
        outputs = op.forward_graph(*inputs)
        ctx.mark_non_differentiable(
            *(t for i, t in enumerate(outputs) if i not in op.outputs)
        )
        return outputs

    @staticmethod
    def backward(ctx, *cotangents):
        op = ctx.op
        upstream = tuple(cotangents[i].contiguous() for i in op.outputs)
        gradients = op.reverse_graph(*ctx.saved_tensors, *upstream)
        result = [None] * op.arity
        for index, grad in zip(
            op.inputs, gradients[: len(op.inputs)], strict=True
        ):
            result[index] = grad
        return (None, *result, *gradients[len(op.inputs) :])


class _LocalStep(torch.nn.Module):
    def __init__(self, fn, actor):
        super().__init__()
        self.fn, self.actor = fn, actor

    def forward(self, *xs):
        return self.fn(*xs)


class Step:
    """Two reusable graphs. Never expose graph-owned outputs across replays."""

    def __init__(self, name, fn, arity, inputs, outputs, actor=None):
        self.fn = fn
        self.arity, self.inputs, self.outputs = arity, inputs, outputs
        self.local = _LocalStep(fn, actor)
        self.weights = {
            k: p for k, p in self.local.named_parameters() if p.requires_grad
        }
        self.params = tuple(self.weights.values())
        self.forward_graph = FixedStepGraph(name, fn, clone_outputs=True)
        self.reverse_graph = FixedStepGraph(
            name + "_backward", self._reverse, clone_outputs=True
        )

    @torch.enable_grad()
    def _reverse(self, *args):
        inputs = [t.detach() for t in args[: self.arity]]
        variables = [inputs[i].requires_grad_() for i in self.inputs]
        # Share live storage but give the inner VJP its own leaf nodes. The
        # outer actor graph also owns the prefix on the collection stream.
        weights = {
            k: p.detach().requires_grad_() for k, p in self.weights.items()
        }
        results = torch.func.functional_call(
            self.local, weights, tuple(inputs)
        )
        return torch.autograd.grad(
            tuple(results[i] for i in self.outputs),
            (*variables, *weights.values()),
            args[self.arity :],
        )

    def __call__(self, *inputs):
        if len(inputs) != self.arity:
            raise ValueError("Wrong number of graph inputs")
        contiguous = tuple(t.contiguous() for t in inputs)
        return _Recompute.apply(self, *contiguous, *self.params)


class Rollout:
    """Use native SuperMimic step, rewards and autograd for each transition."""

    def __init__(self, learner):
        self.learner = learner
        self.transition = Step(
            "lift_imagine",
            self._transition,
            10,
            (0, 2, 7, 8),
            (0, 1, 2, 3, 4),
            learner.pi,
        )
        self.scoring = Step("lift_reward", self._score, 5, (0, 3, 4), (0, 1))
        for norm in (
            learner.pi.obs_norm,
            learner.pi.goal_norm,
            learner.critic.norm,
        ):
            norm.keep_variance_storage = True

    def _transition(self, scene, lost, obs, frame, xi, goal, noise, k, v, pos):
        # Lift has no auxiliary actuator context. The raw previous action is
        # already part of obs. Only the most recent token is read in KV mode.
        nxt, action, history, f, g, kv = (
            self.learner._imag_step_with_policy_state(
                (scene, lost, frame, None),
                obs[:, None],
                None,
                frame,
                xi,
                xi,
                goal,
                noise,
                (k, v, pos),
            )
        )
        return (
            nxt[0],
            action,
            history[:, 0],
            kv[0],
            kv[1],
            nxt[1],
            nxt[3],
            f,
            g,
            kv[2],
        )

    def imagine(self, state, obs, prev, f, xi, xi_n, goal, noise, kv):
        # training_step appends one token then retains the latest H tokens.
        keep = self.learner.Hh - 1
        k, v, pos = kv
        s, a, o, k, v, lost, logits, f1, g, pos = self.transition(
            state[0],
            state[1],
            obs[:, -1],
            f,
            xi,
            goal,
            noise,
            k[:, :, -keep:],
            v[:, :, -keep:],
            pos,
        )
        return (s, lost, f1, logits), a, o[:, None], f1, g, (k, v, pos)

    def _score(self, scene, lost, frame, action, prev):
        return self.learner._reward_term(
            (scene, lost, frame, None), frame, action, prev
        )

    def reward(self, state, frames, actions, prev):
        # FK and the original WEAVE surface query are independent across time.
        steps = self.learner.HZ
        temporal = [
            v.chunk(steps) for v in (*state[:2], frames, actions, prev)
        ]
        scored = [self.scoring(*xs) for xs in zip(*temporal, strict=True)]
        return tuple(torch.cat(v) for v in zip(*scored, strict=True))
