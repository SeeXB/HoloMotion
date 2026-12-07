"""Bind deployment replay to complete named clips in mixed training traces."""

import numpy as np
import pytest

from holomotion.scripts.deployment.prepare_r1_replay import select_clip_states


def mixed_rollout():
    return dict(
        clip_names=["box003", "standing"],
        clip_start=np.array([0, 3]),
        clip_id=np.array([0, 1, 0, 1, 1]),
        reference_frame=np.array([1, 4, 2, 5, 6]),
        next_state=np.arange(5 * 65).reshape(5, 65),
    )


def test_mixed_replay_keeps_only_requested_clip_in_transition_order():
    data = mixed_rollout()
    states, clip = select_clip_states(data, "box003", 2)
    assert clip == "box003"
    np.testing.assert_array_equal(states, data["next_state"][[0, 2]])
    states, clip = select_clip_states(data, "standing", 3)
    np.testing.assert_array_equal(states, data["next_state"][[1, 3, 4]])


def test_mixed_replay_requires_explicit_clip():
    with pytest.raises(ValueError, match="requires a reference clip"):
        select_clip_states(mixed_rollout(), None, 2)


def test_replay_rejects_duplicate_or_missing_transitions():
    data = mixed_rollout()
    data["reference_frame"][2] = 1
    with pytest.raises(ValueError, match="every selected clip transition"):
        select_clip_states(data, "box003", 2)


def test_single_clip_standing_evaluation_replay_needs_no_mixed_clip_ids():
    data = dict(
        clip_names=["sub10_largebox_087"],
        reference_frame=np.arange(1, 4),
        next_state=np.arange(3 * 65).reshape(3, 65),
    )
    states, clip = select_clip_states(data, "sub10_largebox_087", 3)
    assert clip == "sub10_largebox_087"
    np.testing.assert_array_equal(states, data["next_state"])
