"""HoloMotion SuperMimic dynamics with a free rigid body as its root."""

import torch

from holomotion.scripts.weave_hoi.inputs import DT, PREVIEW
from holomotion.src.algo.supermimic.networks import WorldModel

ACTION_DIM = 84 + 48 * len(PREVIEW)


def build(action_dim=ACTION_DIM):
    # A rigid box has no joint coordinates. Empty q and qd preserve the
    # six-tensor SuperMimic state and its native frame-local integration.
    model = WorldModel(
        num_joints=0,
        action_dim=action_dim,
        context_dim=84,
        hidden=(256, 256, 256),
        control_dt=DT,
    )
    model.action_dim = action_dim
    return model


def hand_features(position, velocity, contact, state):
    p, rotation = state[:2]
    rel = (position - p[..., None, :]) @ rotation
    vel = velocity @ rotation
    return torch.cat((rel.flatten(-2), vel.flatten(-2), contact), -1)


def initial_context(data, start, state):
    # Measured hands and contact are visible only at the rollout origin.
    return hand_features(
        data.hands[start], data.velocity[start], data.contact[start], state
    )


def command(plan, index, state, width):
    if plan is None:
        return state[0].new_zeros(len(index), width)
    hands, labels = plan[:2]
    current = hands[index]
    velocity = (hands[index + 1] - current) / DT
    features = hand_features(current, velocity, labels[index], state)
    if len(plan) == 2:
        return torch.nn.functional.pad(features, (0, width - 84))
    offsets = (plan[2][index] @ state[1]).flatten(1)
    return torch.cat((features, offsets, plan[3][index]), -1)


def predict(model, data, start, horizon):
    state = data.at(start)
    context = initial_context(data, start, state)
    states = []
    for k in range(horizon):
        action = command(data.plan, start + k, state, model.action_dim)
        state = model.step(state, action, context)
        states.append(state)
    return tuple(torch.stack(seq, 1) for seq in zip(*states, strict=True))


@torch.no_grad()
def calibrate(model, data):
    # Freeze normalization statistics learned exclusively on the train split.
    for t in data.windows(1).split(16384):
        state = data.at(t)
        context = initial_context(data, t, state)
        action = command(data.plan, t, state, model.action_dim)
        model.in_norm.update(model.inputs(state, action, context))
        model.out_norm.update(model.targets(state, data.at(t + 1)))


def error_scale(model):
    # Free-root components of ReferenceLearner.ERR_FLOOR.
    floor = model.out_norm.mean.new_tensor(
        [0.003] * 3 + [0.005] * 3 + [0.02] * 3 + [0.05] * 3
    )
    return model.out_norm.std().clamp_min(floor)


def loss(model, data, start, horizon, scale):
    pred = predict(model, data, start, horizon)
    target = data.at(
        start[:, None] + torch.arange(1, horizon + 1, device=start.device)
    )
    return (model.state_error(pred, target) / scale).square().mean()
