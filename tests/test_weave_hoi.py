"""Checks for the offline Weave and HoloMotion object dynamics interface."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from holomotion.scripts.weave_hoi.__main__ import conditioned
from holomotion.scripts.weave_hoi.evaluate import cohorts, evaluate
from holomotion.scripts.weave_hoi.inputs import (
    Clips,
    check_disjoint,
    match_frames,
)
from holomotion.scripts.weave_hoi.model import (
    build,
    calibrate,
    error_scale,
    loss,
    predict,
)
from holomotion.src.algo.supermimic.networks import WorldModel


def example():
    t = torch.arange(80, dtype=torch.float32) % 40
    p = torch.zeros(80, 3)
    p[:, 0] = t * 0.01
    matrices = torch.eye(3).repeat(80, 1, 1)
    vel = torch.zeros_like(p)
    vel[:, 0] = 0.5
    state = (p, matrices, vel, p * 0, p[:, :0], p[:, :0])
    hands = p[:, None].repeat(1, 12, 1)
    hands[:, 0, 2] = 0.25
    labels = torch.ones(80, 12)
    return Clips(
        ["a_v00", "b_v00"],
        np.array([40, 40]),
        state,
        hands,
        hands * 0,
        labels,
        (hands.clone(), labels.clone()),
    )


def test_match_by_name_reorders_and_drops_unexecuted():
    names = ["a", "b", "c"]
    lengths = np.array([2, 4, 3])
    match = match_frames(
        names, lengths, ["c__policy_rollout", "a__policy_rollout"], [3, 2]
    )
    assert match.tolist() == [6, 7, 8, 0, 1]
    with pytest.raises(ValueError, match="aligned reference"):
        match_frames(names, lengths, ["b__policy_rollout"], [3])


def test_augmented_clips_cannot_cross_split():
    clips = example()
    with pytest.raises(ValueError, match="both splits"):
        check_disjoint(clips, replace(clips, names=["b_v05__policy_rollout"]))


def test_windows_and_preview_stop_at_clip_boundary():
    data = example().with_preview()
    assert data.windows(32).tolist() == [*range(8), *range(40, 48)]
    offsets = data.plan[2]
    assert offsets[39].abs().max() == 0
    assert offsets[38, -1, 0].item() == pytest.approx(0.01)
    assert offsets[0, -1, 0].item() == pytest.approx(0.2)


def test_contact_cohorts_use_all_frames_and_one_first_per_clip():
    data = example()
    data.contact[2] = 0
    rows = data.windows(32)
    groups = cohorts(data, rows)
    assert rows[groups["first_contact_32"]].tolist() == [3, 40]
    assert groups["contact_32"].sum() == 13


@pytest.mark.parametrize("condition", ["initial", "plan", "preview"])
def test_no_future_measured_input(condition):
    data = conditioned(example(), condition)
    model = build()
    assert isinstance(model, WorldModel)
    calibrate(model, data)
    with torch.no_grad():
        model.net[-1].weight.normal_(std=0.001)
    starts = torch.tensor([0, 40])
    before = predict(model, data, starts, 8)
    for values in (*data.state, data.hands, data.velocity, data.contact):
        values[1:40] = float("nan")
        values[41:] = float("nan")
    after = predict(model, data, starts, 8)
    for left, right in zip(before, after, strict=True):
        torch.testing.assert_close(left, right)


def test_native_multistep_gradient_and_frozen_stats():
    data = example().with_preview()
    model = build()
    calibrate(model, data)
    before = model.in_norm.count.clone()
    data.state[0][5, 0] += 0.01
    value = loss(model, data, torch.tensor([0, 1]), 8, error_scale(model))
    value.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.net[-1].weight.grad.abs().sum() > 0
    assert model.in_norm.count == before


def test_metrics_include_units_and_simple_controls():
    data = example()
    report = evaluate(build(), data)
    end = report["contact_32"]["32"]
    assert end["position_cm"] == pytest.approx(32.0)
    assert end["stationary_cm"] == pytest.approx(32.0)
    assert end["constant_velocity_cm"] < 1e-4
    assert end["hand_shift_cm"] < 1e-4
    assert end["rotation_deg"] == 0
