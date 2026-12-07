"""Reference-coordinate correction preserves reference feedback and empty hands."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from holomotion.src.deployment.r1_kinematic_offset import (
    KinematicOffset,
    quaternion_wxyz,
)
from holomotion.src.deployment.supermimic_r1 import rotation_wxyz


def test_inverse_reference_coordinates_include_body_gyro():
    p = object.__new__(KinematicOffset)
    p.mode = "virtual_coordinates"
    p.active = np.array([False, True])
    old = Rotation.from_euler("xyz", [0.1, 0.2, 0.3]).as_matrix()
    new = Rotation.from_euler("xyz", [0.18, 0.15, 0.32]).as_matrix()
    p.q = np.zeros((2, 26))
    p.q[1, :24] = 0.02
    p.qd = np.zeros((2, 26))
    p.qd[1, :24] = 0.03
    p.rotation = np.tile(np.eye(3), (2, 1, 1))
    p.rotation[1] = new.T @ old
    wo = np.array([0.1, 0.2, 0.3])
    wn = np.array([0.2, 0.1, 0.4])
    p.gyro = np.zeros((2, 3))
    p.gyro[1] = old.T @ (wo - wn)
    s = np.zeros(65)
    s[3:7] = quaternion_wxyz(new)
    s[7:33] = p.q[1]
    s[39:65] = p.qd[1]
    s[36:39] = new.T @ wn
    v = p.observation_state(s, 1)
    np.testing.assert_allclose(v[7:33], 0, atol=1e-12)
    np.testing.assert_allclose(v[39:65], 0, atol=1e-12)
    np.testing.assert_allclose(rotation_wxyz(v[3:7]), old, atol=1e-12)
    np.testing.assert_allclose(v[36:39], old.T @ wo, atol=1e-12)
    assert p.observation_state(s, 0) is s


def test_rotation_conversion_handles_a_half_turn():
    for angle in [0, 90, 180, 270]:
        matrix = Rotation.from_euler("z", angle, degrees=True).as_matrix()
        np.testing.assert_allclose(
            rotation_wxyz(quaternion_wxyz(matrix)), matrix, atol=1e-12
        )


@pytest.mark.parametrize("weight", [float("nan"), -0.1, 1.1])
def test_invalid_grasp_weight_is_rejected_before_boolean_conversion(
    tmp_path, weight
):
    name = "kinematic_offset.npz"
    np.savez(
        tmp_path / name,
        active_weight=[weight],
        joint_pos_offset=np.zeros((1, 26)),
        joint_vel_offset=np.zeros((1, 26)),
        root_rotation_transform=np.eye(3)[None],
        gyro_offset=np.zeros((1, 3)),
    )
    config = dict(
        files={name: "checked-by-actor"},
        kinematic_compensation=dict(file=name, mode="virtual_coordinates"),
    )
    with pytest.raises(ValueError):
        KinematicOffset(tmp_path, config, 1)
