"""Initial box rotation must preserve baseline resets and placement meaning."""

from types import SimpleNamespace

import numpy as np
import pytest

from holomotion.scripts.evaluation.r1_box_fixture import (
    override_box_width,
    yawed_box_quaternion,
)
from holomotion.src.deployment.supermimic_r1 import rotation_wxyz


def test_nominal_yaw_keeps_float32_reset_exact():
    quaternion = np.array([0.70710677, 0, 0, 0.70710677], dtype=np.float32)
    result = yawed_box_quaternion(quaternion, 0)
    np.testing.assert_array_equal(result, quaternion)
    assert result.dtype == quaternion.dtype


def test_counterclockwise_yaw_brings_robot_left_corner_closer():
    quaternion = np.array([2**-0.5, 0, 0, 2**-0.5])
    rotation = rotation_wxyz(yawed_box_quaternion(quaternion, 15))
    corners = np.array([[0.1525, 0.1225, 0], [-0.1525, 0.1225, 0]])
    world = corners @ rotation.T
    left = world[np.argmax(world[:, 1])]
    right = world[np.argmin(world[:, 1])]
    assert left[0] < right[0]
    np.testing.assert_allclose(rotation[:, 2], [0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)


@pytest.mark.parametrize("yaw", [np.nan, np.inf, 181])
def test_invalid_yaw_is_rejected(yaw):
    with pytest.raises(ValueError, match="box yaw"):
        yawed_box_quaternion([1, 0, 0, 0], yaw)


def test_width_study_preserves_mass_depth_height_and_reference_storage():
    original = dict(size_m=[0.305, 0.245, 0.27], mass_kg=0.1, friction=0.8)
    motion = SimpleNamespace(
        box=original,
        box_vertices=None,
        box_p=np.ones((2, 3)),
        box_quat=np.ones((2, 4)),
    )
    positions, rotations = motion.box_p, motion.box_quat
    profile = dict(evaluation_box=original)
    override_box_width(motion, profile, 0.275)
    assert motion.box["size_m"] == [0.275, 0.245, 0.27]
    assert motion.box["mass_kg"] == 0.1 and motion.box["friction"] == 0.8
    assert original["size_m"] == [0.305, 0.245, 0.27]
    assert motion.box_p is positions and motion.box_quat is rotations
    assert profile["declared_evaluation_box"]["size_m"][0] == 0.305


def test_no_width_override_leaves_existing_profile_untouched():
    motion = SimpleNamespace(box=dict(size_m=[0.305, 0.245, 0.27]))
    profile = {}
    original = motion.box
    override_box_width(motion, profile)
    assert motion.box is original and not profile


@pytest.mark.parametrize("width", [0, np.nan, np.inf, 24.5])
def test_width_study_rejects_invalid_values_and_centimeter_units(width):
    with pytest.raises(ValueError, match="box width"):
        override_box_width(SimpleNamespace(), {}, width)
