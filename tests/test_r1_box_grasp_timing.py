"""Different pickup durations retain grip until the intended touchdown."""

import numpy as np
import pytest

from holomotion.scripts.training.prepare_r1_box_grasp import grasp_timing
from holomotion.scripts.training.prepare_r1_grasp_offset import (
    grasp_offset_weight,
)


@pytest.mark.parametrize(
    "peak,release", [(0.255, 5.4), (0.578, 7.1), (0.644, 6.4)]
)
def test_grip_covers_carry_and_releases_only_after_touchdown(peak, release):
    time = np.arange(500) * 0.02
    clearance = 0.001 + peak * np.clip(time - 3, 0, 1) * np.clip(
        release - time, 0, 1
    )
    weight, timing = grasp_timing(clearance)
    carrying = clearance > 0.025
    assert (weight[carrying] == 1).all()
    assert timing["release_start_s"] >= timing["touchdown_s"]
    assert np.all(weight[time < 0.5] == 0)
    assert weight[-1] == 0


def test_incomplete_placement_reference_is_rejected():
    with pytest.raises(ValueError, match="complete pickup and placement"):
        grasp_timing(np.linspace(0.001, 0.5, 300))


def test_extra_offset_is_absent_before_grasp_and_after_release():
    timing = dict(
        closure_start_s=2.94 - 1.1,
        closure_full_s=2.94,
        release_start_s=5.44,
        release_end_s=5.89,
    )
    time = np.arange(377) * 0.02
    weight = grasp_offset_weight(len(time), timing)
    assert np.all(weight[time <= timing["closure_start_s"]] == 0)
    assert weight[92] == 0
    assert np.all(weight[time >= timing["release_end_s"]] == 0)
    assert np.all(weight[(time >= 2.94) & (time <= 5.44)] == 1)
    # 032 already touches the real box at 2.1s, before closure completes.
    assert weight[round(2.1 / 0.02)] > 0
    # Both closure directions share the same interval and retain exact zero
    # displacement outside grasp, even with a nonzero requested offset.
    for displacement in (0.01, 0.02, -0.01, -0.02):
        shift = displacement * weight
        assert np.all(shift[weight == 0] == 0)
        assert np.isclose(shift[weight == 1], displacement).all()


def test_fast_offset_entry_is_ready_before_first_hand_contact():
    timing = dict(
        closure_start_s=2.94 - 1.1,
        closure_full_s=2.94,
        release_start_s=5.44,
        release_end_s=5.89,
    )
    weight = grasp_offset_weight(377, timing, entry_ramp_s=0.2)
    assert np.all(weight[:93] == 0)
    assert weight[round(2.1 / 0.02)] == 1
    assert np.all(weight[np.arange(377) * 0.02 >= 5.89] == 0)
