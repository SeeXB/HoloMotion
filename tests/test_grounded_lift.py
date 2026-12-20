"""Fixed-clip checks for the paired reset and grip loss."""

import pytest
import torch

from holomotion.scripts.weave_hoi.inputs import DATA
from holomotion.scripts.weave_hoi.lift.dynamics import points, rows
from holomotion.scripts.weave_hoi.lift.paired.grounded import (
    ApproachSampler,
    SupportTracking,
)
from holomotion.scripts.weave_hoi.lift.reference import ROBOT, Clip
from holomotion.src.algo.supermimic.official_return_sampler import (
    OfficialReturnSampler,
    ReturnSamplerConfig,
)


@pytest.fixture(scope="module")
def clip():
    if not ROBOT.exists() or not (DATA / "reference/train").exists():
        pytest.skip("Pinned WEAVE clip unavailable")
    return Clip(2)


def test_reset_schedule_and_recovery(clip):
    base = OfficialReturnSampler(
        ReturnSamplerConfig(),
        8,
        380,
        16,
        0.28,
        frame_to_bin=torch.arange(380) // 50,
    )
    sampler = ApproachSampler(base, clip, 0.28)
    for step, expected in [
        (2000, [0.125] * 8),
        (
            4000,
            [0.125, 0.2125, 0.2125, 0.08125, 0.08125, 0.08125, 0.08125, 0.125],
        ),
        (6000, [0.125, 0.3, 0.3, 0.0375, 0.0375, 0.0375, 0.0375, 0.125]),
    ]:
        sampler.updates = step // sampler.cfg.horizon - 1
        weights = sampler._distribution()
        torch.testing.assert_close(weights, torch.tensor(expected))
        torch.testing.assert_close(weights.sum(), torch.tensor(1.0))
    sampler.value.copy_(torch.linspace(0, sampler.v_max, 8))
    sampler.weights = sampler._distribution()
    assert bool((sampler.weights > 0).all())
    replica = ApproachSampler(base, clip, 0.28)
    replica.load_state_dict(sampler.state_dict())
    torch.testing.assert_close(replica.weights, sampler.weights)
    torch.testing.assert_close(
        replica._distribution(), sampler._distribution()
    )
    with pytest.raises(ValueError, match="format"):
        base.load_state_dict(sampler.state_dict())


def batch(clip, frame):
    t = frame[None] + torch.arange(1, 25)[:, None]
    return clip.states[t], torch.ones_like(t, dtype=torch.float32)


def compute(loss, frame, states, live):
    x = states.flatten(0, 1)
    return loss((states[0],), (x,), frame, live, 1 - live)


def test_unchanged_reference_and_masks(clip):
    loss = SupportTracking(clip)
    frame = torch.arange(356)
    states, live = batch(clip, frame)
    states.requires_grad_(True)
    exact = compute(loss, frame, states, live)
    assert exact.shape == frame.shape and not exact.any()
    exact.sum().backward()
    assert not states.grad.any()
    frame = torch.tensor([15, 175, 350, 175])
    states, live = batch(clip, frame)
    states[..., 2] -= 0.1
    live[:, -1] = 0
    off = compute(loss, frame, states, live)
    assert off[1] > 0 and not off[[0, 2, 3]].any()


def test_hand_and_box_gradients_and_combination(clip):
    loss = SupportTracking(clip)
    frame = torch.tensor([180, 180, 180])
    states, live = batch(clip, frame)
    states[:, 0, 2] -= 0.06
    tips = points(rows(states))
    tips[:, 1, 1, loss.ids[1], 2] += 0.06
    states[:, 2, 2] -= 0.06
    tips[:, 2, :, :, 2] -= 0.06
    states.requires_grad_(True)
    lag = compute(loss, frame, states, live)
    assert lag[0] > lag[2] > 0 and lag[1] > 0
    lag.sum().backward()
    assert (
        states.grad.isfinite().all()
        and (states.grad[:, :, 2].sum(0) < 0).all()
    )
    grad = points(rows(states.grad))[:, :, :, :12, 2].sum((0, 3))
    assert grad[1, 0] == 0 and grad[1, 1] > 0
    assert not grad[2].any()
    calls = []

    def exchange(*args):
        calls.append(args)
        return live.new_full(frame.shape, 0.37)

    joint = SupportTracking(clip, exchange)
    torch.testing.assert_close(compute(joint, frame, states, live), lag + 0.37)
    assert len(calls) == 1


def test_upward_slip_over_four_steps(clip):
    loss = SupportTracking(clip)
    frame = torch.tensor([180, 180])
    states, live = batch(clip, frame)
    # Less than the absolute tolerance, but a rapid upward slip in one case.
    tips = points(rows(states))
    tips[4:, 0, :, :, 2] += 0.018
    tips[:, 1, :, :, 2] += 0.018
    score = compute(loss, frame, states, live)
    assert score[0] > 0 and score[1] == 0
