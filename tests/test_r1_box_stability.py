"""Reject premature drops even when the peak-lift criterion passes."""

from types import SimpleNamespace

import numpy as np

from holomotion.scripts.evaluation.assess_r1_box_stability import (
    assess,
    palm_anchor_drift,
)
from holomotion.scripts.evaluation.evaluate_r1_mujoco import (
    deployment_state,
    robot_state,
)


def carry_fixture():
    time = np.arange(476) * 0.02
    height = 0.5 * np.clip(time - 1, 0, 1) - 0.5 * np.clip(time - 7, 0, 1)
    reference = dict(
        object_pos_w=np.column_stack(
            (np.full(476, 0.35), np.zeros(476), 0.135 + height)
        ),
        object_quat_w=np.tile([1.0, 0, 0, 0], (476, 1)),
        ref_root_pos=np.tile([0.0, 0, 0.75], (476, 1)),
        ref_root_rot=np.tile([0.0, 0, 0, 1], (476, 1)),
    )
    state = np.zeros((475, 65))
    state[:, 2:4] = [0.75, 1]
    trace = dict(
        next_state=state,
        box_state=np.c_[
            reference["object_pos_w"][1:], reference["object_quat_w"][1:]
        ],
        reference_frame=np.arange(1, 476),
        terminated=np.zeros(475, bool),
    )
    return trace, reference


def test_full_carry_and_deliberate_placement_pass():
    trace, reference = carry_fixture()
    result = assess(trace, reference, [0.3, 0.245, 0.27], [0.3, 0.245, 0.27])
    assert result["passed"]
    assert result["carry_clearance_success_fraction"] == 1
    assert 0.4 < result["touchdown_down_speed_m_s"] < 0.6


def test_consistently_tilted_box_is_rejected_even_without_orientation_drift():
    trace, reference = carry_fixture()
    angle = np.radians(30)
    trace["box_state"][:, 3:] = [np.cos(angle / 2), np.sin(angle / 2), 0, 0]
    trace["box_state"][:, 2] += (
        0.245 * np.sin(angle) + 0.27 * np.cos(angle) - 0.27
    ) / 2
    result = assess(
        trace,
        reference,
        [0.3, 0.245, 0.27],
        [0.3, 0.245, 0.27],
        maximum_core_tilt_deg=20,
    )
    assert result["checks"]["orientation_stable"]
    assert not result["checks"]["box_tilt_stable"]
    assert not result["passed"]


def test_peak_lift_does_not_hide_a_premature_free_fall():
    trace, reference = carry_fixture()
    time = np.arange(1, 476) * 0.02
    falling = time >= 6
    trace["box_state"][falling, 2] = np.maximum(
        0.135, 0.635 - 0.5 * 9.81 * (time[falling] - 6) ** 2
    )
    result = assess(trace, reference, [0.3, 0.245, 0.27], [0.3, 0.245, 0.27])
    assert not result["passed"]
    assert not result["checks"]["no_premature_grounding"]
    assert not result["checks"]["controlled_touchdown"]
    assert result["last_lift_s"] < 6.5


def test_failure_before_pickup_returns_a_failed_assessment():
    trace, reference = carry_fixture()
    trace = {key: value[:20] for key, value in trace.items()}
    trace["terminated"][-1] = True
    result = assess(trace, reference, [0.3, 0.245, 0.27], [0.3, 0.245, 0.27])
    assert not result["passed"]
    assert result["frames"] == 20
    assert not result["checks"]["full_clip"]


def test_lower_lift_clip_uses_its_own_carry_interval_and_still_rejects_drop():
    trace, reference = carry_fixture()
    reference["object_pos_w"][:, 2] = (
        0.135 + (reference["object_pos_w"][:, 2] - 0.135) * 0.5
    )
    trace["box_state"][:, 2] = reference["object_pos_w"][1:, 2]
    options = dict(
        reference_carry_clearance_m=0.125, core_reference_clearance_m=0.20
    )
    good = assess(
        trace,
        reference,
        [0.305, 0.245, 0.27],
        [0.2245, 0.245, 0.27],
        **options,
    )
    assert good["passed"]
    trace["box_state"][200:250, 2] = 0.135
    bad = assess(
        trace,
        reference,
        [0.305, 0.245, 0.27],
        [0.2245, 0.245, 0.27],
        **options,
    )
    assert not bad["passed"]
    assert not bad["checks"]["no_premature_grounding"]


def test_mujoco_body_gyro_and_world_angular_velocity_are_distinct():
    data = SimpleNamespace(qpos=np.zeros(40), qvel=np.zeros(38))
    data.qpos[3:7] = [2**-0.5, 0, 0, 2**-0.5]
    data.qvel[3] = 1
    world_angular = robot_state(data)[3].numpy()[0]
    body_gyro = deployment_state(data)[36:39]
    np.testing.assert_allclose(world_angular, [0, 1, 0], atol=1e-6)
    np.testing.assert_allclose(body_gyro, [1, 0, 0], atol=1e-6)


def test_palm_slip_uses_moving_box_frame(tmp_path):
    children = []
    for i in range(26):
        name = (
            ("left_wrist_roll_link", "right_wrist_roll_link")[i - 24]
            if i >= 24
            else f"dummy_{i}"
        )
        children.append(
            f'<body name="{name}"><joint name="joint_{i}"/>'
            '<geom type="sphere" size=".001" mass=".01"/></body>'
        )
    path = tmp_path / "model.xml"
    path.write_text(
        "<mujoco><worldbody><body><freejoint/>"
        '<geom type="sphere" size=".01" mass="1"/>'
        + "".join(children)
        + "</body></worldbody></mujoco>"
    )
    state = np.zeros((2, 65))
    state[:, 3] = 1
    state[1, :2] = [0.02, 0.03]
    state[1, 3:7] = [2**-0.5, 0, 0, 2**-0.5]
    box = np.array(
        [
            [0.4, 0, 0.15, 1, 0, 0, 0],
            [0.02, 0.43, 0.15, 2**-0.5, 0, 0, 2**-0.5],
        ]
    )
    core = np.ones(2, bool)
    np.testing.assert_allclose(
        palm_anchor_drift(state, box, core, path), 0, atol=1e-8
    )
    box[1, 2] -= 0.04
    np.testing.assert_allclose(
        palm_anchor_drift(state, box, core, path), 0.04, atol=1e-8
    )
