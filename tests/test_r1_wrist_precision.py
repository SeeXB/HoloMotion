"""Wrist precision preserves actor inputs and the default motion reward."""

from types import SimpleNamespace

import pytest
import torch

from holomotion.src.env.reference_tracking.mdp import MDP


class Kin:
    q_lo, q_hi = -torch.ones(26), torch.ones(26)
    body_names = ["pelvis", "left_wrist_roll_link", "right_wrist_roll_link"]
    tracked_idx = [0, 1, 2]

    def forward(self, p, rotation, v, w, q, qd):
        points = torch.stack((p, p + q[:, :3], p + q[:, :3]), 1)
        cosine, sine = q[:, 1].cos(), q[:, 1].sin()
        zero, one = torch.zeros_like(cosine), torch.ones_like(cosine)
        rz = torch.stack(
            (cosine, -sine, zero, sine, cosine, zero, zero, zero, one), -1
        ).reshape(-1, 3, 3)
        rotations = torch.stack((rotation, rotation @ rz, rotation @ rz), 1)
        return (
            points,
            rotations,
            v[:, None].repeat(1, 3, 1),
            w[:, None].repeat(1, 3, 1),
        )


motion = SimpleNamespace(
    root_p=torch.tensor([[0.0, 0, 0.7]]),
    root_R=torch.eye(3)[None],
    body_p=torch.tensor([[[0.0, 0, 0.7]] * 3]),
    body_R=torch.eye(3)[None, None].repeat(1, 3, 1, 1),
    body_v=torch.zeros(1, 3, 3),
    body_w=torch.zeros(1, 3, 3),
)


def reward(mdp, q):
    count = len(q)
    state = (
        motion.root_p.repeat(count, 1),
        motion.root_R.repeat(count, 1, 1),
        torch.zeros(count, 3),
        torch.zeros(count, 3),
        q,
        torch.zeros_like(q),
    )
    return mdp.reward(
        state,
        torch.zeros(count, dtype=torch.long),
        torch.zeros_like(q),
        torch.zeros_like(q),
    )


def test_wrist_precision_gradient_and_observation_contract():
    baseline = MDP(Kin(), motion, torch.zeros(26))
    precise = MDP(Kin(), motion, torch.zeros(26))
    precise.configure_wrist_tracking(
        weight=4, position_std=0.05, orientation_std=0.2
    )
    q = torch.zeros(1, 26, requires_grad=True)
    with torch.no_grad():
        q[0, 0] = 0.05
    old, new = reward(baseline, q), reward(precise, q)
    g_old = torch.autograd.grad(old.sum(), q, retain_graph=True)[0][0, 0].abs()
    g_new = torch.autograd.grad(new.sum(), q)[0][0, 0].abs()
    assert new < old and g_new > 5 * g_old
    torch.testing.assert_close(
        reward(baseline, torch.zeros(1, 26)),
        reward(precise, torch.zeros(1, 26)),
        atol=1e-6,
        rtol=0,
    )
    state = (
        motion.root_p,
        motion.root_R,
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        q.detach(),
        torch.zeros(1, 26),
    )
    args = (
        state,
        torch.zeros(1, 26),
        torch.zeros(1, 30),
        torch.zeros(1, dtype=torch.long),
    )
    assert torch.equal(baseline.obs(*args), precise.obs(*args))


def test_default_pose_precision_matches_uniform_configured_tracking():
    baseline = MDP(Kin(), motion, torch.zeros(26))
    uniform = MDP(Kin(), motion, torch.zeros(26))
    uniform.configure_wrist_tracking(
        weight=1,
        position_std=uniform.cfg.body_pos_std,
        orientation_std=uniform.cfg.body_ori_std,
    )
    q = torch.rand(12, 26, generator=torch.Generator().manual_seed(42)) * 0.2
    torch.testing.assert_close(
        reward(baseline, q), reward(uniform, q), atol=1e-8, rtol=0
    )


@pytest.mark.parametrize(
    "parameters",
    [
        dict(weight=-1),
        dict(position_std=0),
        dict(orientation_std=float("nan")),
    ],
)
def test_invalid_precision_rejects_before_configuration(parameters):
    mdp = MDP(Kin(), motion, torch.zeros(26))
    with pytest.raises(ValueError, match="finite and positive"):
        mdp.configure_wrist_tracking(**parameters)
    assert mdp.wrist_tracking is None
