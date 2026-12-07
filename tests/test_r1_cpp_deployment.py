"""Verify operator transitions and C++ mode RPC error handling without SDK."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from holomotion.src.deployment import supermimic_r1
from holomotion.src.deployment.r1_cpp_hardware import CppModeClient
from holomotion.src.deployment.r1_hardware_config import R1HardwareConfig


@pytest.mark.parametrize("keys", [512, 512 | 256, 8, 8 | 1024, 3, 3 | 256])
def test_stop_bitmasks_work_with_other_buttons(keys):
    assert supermimic_r1.stop_requested(SimpleNamespace(keys=keys))


@pytest.mark.parametrize("keys", [0, 1, 2, 256, 1024])
def test_other_buttons_do_not_stop(keys):
    assert not supermimic_r1.stop_requested(SimpleNamespace(keys=keys))


def test_official_stance_requires_fresh_a_press_and_release(monkeypatch):
    monkeypatch.setattr(supermimic_r1.time, "sleep", lambda _: None)
    events = iter([256, 256, 0, 256, 0])
    count = []

    def message():
        keys = next(events)
        count.append(keys)
        return SimpleNamespace(keys=keys)

    hardware = SimpleNamespace(
        get_joystick_msg=message,
        get_joystick_key=lambda msg: "A" if msg.keys == 256 else None,
    )
    supermimic_r1.wait_for_grounded_stance_confirmation(hardware)
    assert count == [256, 256, 0, 256, 0]


def test_stance_stop_never_takes_over(monkeypatch):
    monkeypatch.setattr(supermimic_r1.time, "sleep", lambda _: None)
    hardware = SimpleNamespace(
        get_joystick_msg=lambda: SimpleNamespace(keys=512 | 256),
        get_joystick_key=lambda _: None,
    )
    with pytest.raises(KeyboardInterrupt):
        supermimic_r1.wait_for_grounded_stance_confirmation(hardware)


@pytest.mark.parametrize("status,code", [(0, 0), (12, 2)])
def test_cpp_rpc_propagates_sdk_status(monkeypatch, status, code):
    def run(argv, **kwargs):
        assert argv[-1] == "check"
        assert argv[2] == "eth10"
        return SimpleNamespace(
            returncode=code,
            stdout="SDK initialization\n"
            + json.dumps(dict(status=status, name="stance")),
            stderr="",
        )

    monkeypatch.setattr("subprocess.run", run)
    result, report = CppModeClient("/fake/cpp", "eth10").CheckMode()
    assert result == status
    assert report["name"] == "stance"


def test_cpp_rpc_rejects_crashed_process_even_if_status_was_zero(monkeypatch):
    monkeypatch.setattr(
        "subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=-11, stdout='{"status":0}', stderr="crashed"
        ),
    )
    with pytest.raises(RuntimeError, match="abnormally"):
        CppModeClient("/fake/cpp", "eth10").CheckMode()


def test_virtual_pd_target_is_preserved_for_cpp_torque_projection():
    actor = object.__new__(supermimic_r1.OfflineActor)
    actor.config = dict(
        obs_dim=84,
        reference_orientation=False,
        default_joint_pos=[0.0] * 26,
        action_scale=[1.0] * 26,
        joint_lower=[-1.0] * 26,
        joint_upper=[1.0] * 26,
        history=2,
    )
    actor.goals = np.zeros((2, 2), dtype=np.float32)
    actor.root_rotation = np.repeat(np.eye(3)[None], 2, axis=0)
    actor.frame, actor.history = 0, None
    actor.previous = np.zeros(26, dtype=np.float32)
    actor.session = SimpleNamespace(run=lambda *_: [np.full((1, 26), 1.5)])
    state = np.zeros(65)
    state[3] = 1
    np.testing.assert_array_equal(actor.step(state), np.full(26, 1.5))


def test_standalone_constructor_only_starts_read_only_cpp_bridge(monkeypatch):
    from holomotion.src.deployment import r1_cpp_hardware

    events = []

    class Bridge:
        def __init__(self, executable, **kwargs):
            events.append((executable, kwargs))

        def close(self):
            events.append("close")

    monkeypatch.setattr(r1_cpp_hardware, "R1RealtimeBridgeClient", Bridge)
    monkeypatch.setattr(
        r1_cpp_hardware.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("Constructor issued a mode RPC"),
    )
    controller = r1_cpp_hardware.R1CppInterface(
        R1HardwareConfig(),
        interface_str="not-a-real-nic",
        mode_rpc="absent-rpc",
        bridge_executable="fake-bridge",
    )
    assert not controller.low_level_active
    assert events[0][0] == "fake-bridge"
    assert events[0][1]["joint_slots"] == R1HardwareConfig().joint2motor
    controller.close()
    assert events[-1] == "close"


def test_actor_clock_uses_source_tick_without_wall_clock_sleep(monkeypatch):
    monkeypatch.setattr(
        supermimic_r1.time,
        "sleep",
        lambda _: pytest.fail("Source clock must not add another 20 ms sleep"),
    )
    events, advances = [], []
    buttons = iter([0, 256, 0, 512])

    class Actor:
        frame = 0
        goals = [None] * 5

        def step(self, state, *, advance):
            advances.append(advance)
            return np.zeros(26)

    hardware = SimpleNamespace(
        enable_policy_clock=lambda hz: events.append(hz),
        get_low_state=lambda: np.zeros(65),
        get_joystick_msg=lambda: SimpleNamespace(keys=next(buttons)),
        get_joystick_key=lambda msg: {256: "A", 512: "B"}.get(msg.keys),
        send_low_command=lambda *_: None,
    )
    supermimic_r1.stream_policy(hardware, Actor(), np.zeros(26))
    assert events == [50]
    assert advances == [False, False, True]


def test_confirmed_start_advances_reference_without_second_a(monkeypatch):
    monkeypatch.setattr(supermimic_r1.time, "sleep", lambda _: None)
    buttons = iter([0, 0, 512])
    advances = []

    class Actor:
        frame = 0
        goals = [None] * 5

        def step(self, state, *, advance):
            advances.append((self.frame, advance))
            if advance:
                self.frame += 1
            return np.zeros(26)

    hardware = SimpleNamespace(
        get_low_state=lambda: np.zeros(65),
        get_joystick_msg=lambda: SimpleNamespace(keys=next(buttons)),
        get_joystick_key=lambda _: None,
        send_low_command=lambda *_: None,
    )
    supermimic_r1.stream_policy(
        hardware, Actor(), np.zeros(26), start_playing=True
    )
    assert advances == [(0, True), (1, True)]
