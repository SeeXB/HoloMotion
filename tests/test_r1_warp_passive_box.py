"""Optional MuJoCo Warp scene contracts, exercised without GPU simulation."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

pytest.importorskip("mujoco_warp")
from holomotion.src.env.reference_tracking.warp_backend import (
    WarpTrackingBackend,
    passive_box_model,
)


def test_repeated_box_builds_keep_one_free_box_and_correct_inertia():
    robot = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <body name="robot"><freejoint/>
        <geom type="sphere" size=".1" mass="1"/></body>
      </worldbody></mujoco>""")
    for width in (0.2245, 0.305, 0.2245):
        size = np.array([width, 0.245, 0.27])
        model = passive_box_model(
            robot, dict(size_m=size, mass_kg=0.1, friction=0.8)
        )
        assert (model.nq, model.nv, model.nu) == (14, 12, 0)
        np.testing.assert_allclose(
            model.geom("grip_box_surface").size, size / 2
        )
        np.testing.assert_allclose(
            model.body("grip_box").inertia,
            0.1
            / 12
            * np.array(
                [
                    size[1] ** 2 + size[2] ** 2,
                    size[0] ** 2 + size[2] ** 2,
                    size[0] ** 2 + size[1] ** 2,
                ]
            ),
        )
        state = mujoco.MjData(model)
        state.qpos[:3] = [0, 0, 0.5]
        state.qpos[7:10] = [0, 0, 1.5]
        state.qpos[3] = state.qpos[10] = 1
        for _ in range(10):
            mujoco.mj_step(model, state)
        assert state.qpos[9] < 1.5 and state.qvel[8] < 0


@pytest.mark.parametrize("num_joints", [26, 29])
def test_robot_state_excludes_passive_box_coordinates(num_joints):
    qpos = torch.zeros(2, 7 + num_joints + 7)
    qvel = torch.ones(2, 6 + num_joints + 6)
    qpos[:, 3] = 1
    qpos[:, 7 : 7 + num_joints] = 0.2
    qpos[:, 7 + num_joints :] = 100
    qvel[:, 6 + num_joints :] = 100
    state = WarpTrackingBackend.state(
        SimpleNamespace(qpos=qpos, qvel=qvel, num_j=num_joints)
    )
    assert state[4].shape == state[5].shape == (2, num_joints)
    torch.testing.assert_close(state[4], torch.full((2, num_joints), 0.2))
    torch.testing.assert_close(state[5], torch.ones(2, num_joints))
