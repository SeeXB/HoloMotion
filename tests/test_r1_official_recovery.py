"""Check official-service recovery sequencing without any robot SDK calls."""

import pytest

from holomotion.src.deployment import r1_cpp_hardware as hardware


class FakeClient:
    def __init__(self, replies):
        self.replies = {key: iter(values) for key, values in replies.items()}
        self.calls = []
        self.timeouts = []

    def Init(self):  # noqa: N802
        pass

    def SetTimeout(self, value):  # noqa: N802
        self.timeouts.append(value)

    def CheckMode(self):  # noqa: N802
        return self.call("check")

    def call(self, operation):
        self.calls.append(operation)
        return next(self.replies[operation])


def install(monkeypatch, replies):
    client = FakeClient(replies)
    monkeypatch.setattr(hardware, "CppModeClient", lambda *_: client)
    monkeypatch.setattr(hardware.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        hardware, "ensure_no_existing_controller", lambda: None
    )
    return client


def test_released_mode_confirms_zero_torque_before_stance(
    monkeypatch,
):
    client = install(
        monkeypatch,
        dict(
            check=[(0, {"name": ""}), (0, {"name": ""}), (0, {"name": "ai"})],
            **{"select-ai": [(0, {})]},
            state=[(0, {"fsm_id": 1}), (0, {"fsm_id": 1}), (0, {"fsm_id": 0})],
            **{"zero-torque": [(0, {})]},
            stance=[(0, {})],
        ),
    )
    assert hardware.request_official_stance("cpp", "eth10") is client
    assert client.calls == [
        "check",
        "select-ai",
        "check",
        "check",
        "state",
        "zero-torque",
        "state",
        "state",
        "stance",
    ]
    assert client.timeouts == [2, 10, 2, 10]


def test_active_service_is_preserved_and_readiness_timeout_only_repeats_reads(
    monkeypatch,
):
    client = install(
        monkeypatch,
        dict(
            check=[(0, {"name": "ai"})] * 3,
            state=[(3104, {}), (0, {"fsm_id": 4})],
            stance=[(0, {})],
        ),
    )
    hardware.request_official_stance("cpp", "eth10")
    assert client.calls == [
        "check",
        "check",
        "state",
        "check",
        "state",
        "stance",
    ]
    assert "select-ai" not in client.calls
    assert "zero-torque" not in client.calls


def test_failed_mode_query_never_changes_mode(monkeypatch):
    client = install(monkeypatch, dict(check=[(3104, {})]))
    with pytest.raises(RuntimeError, match="3104.*RPC API timeout"):
        hardware.request_official_stance("cpp", "eth10")
    assert client.calls == ["check"]


def test_ambiguous_select_timeout_is_not_retried(monkeypatch):
    client = install(
        monkeypatch, {"check": [(0, {"name": ""})], "select-ai": [(3104, {})]}
    )
    with pytest.raises(RuntimeError, match="not retrying"):
        hardware.request_official_stance("cpp", "eth10")
    assert client.calls == ["check", "select-ai"]


def test_sport_never_ready_prevents_stance_and_low_level_takeover(monkeypatch):
    client = install(
        monkeypatch, dict(check=[(0, {"name": "ai"})] * 2, state=[(3104, {})])
    )
    ticks = iter([0, 0.6, 1.2])
    monkeypatch.setattr(hardware.time, "monotonic", lambda: next(ticks))
    with pytest.raises(TimeoutError, match="Stance and LowCmd were not sent"):
        hardware.request_official_stance("cpp", "eth10", readiness_timeout=1)
    assert "stance" not in client.calls


def test_stance_timeout_never_triggers_a_second_stance_request(monkeypatch):
    client = install(
        monkeypatch,
        dict(
            check=[(0, {"name": "ai"})] * 2,
            state=[(0, {"fsm_id": 1})],
            stance=[(3104, {})],
        ),
    )
    with pytest.raises(RuntimeError, match="3104.*RPC API timeout"):
        hardware.request_official_stance("cpp", "eth10")
    assert client.calls.count("stance") == 1


def released_replies(zero_status=0, final_fsm=0):
    return {
        "check": [(0, {"name": ""}), (0, {"name": "ai"})],
        "select-ai": [(0, {})],
        "state": [(0, {"fsm_id": 1}), (0, {"fsm_id": final_fsm})],
        "zero-torque": [(zero_status, {})],
        "stance": [(0, {})],
    }


def test_failed_zero_torque_never_requests_stance(monkeypatch):
    client = install(monkeypatch, released_replies(zero_status=3104))
    with pytest.raises(RuntimeError, match="ZeroTorque request failed: 3104"):
        hardware.request_official_stance("cpp", "eth10")
    assert client.calls.count("zero-torque") == 1
    assert "stance" not in client.calls


def test_zero_torque_ack_without_fsm_zero_does_not_allow_stance(monkeypatch):
    client = install(monkeypatch, released_replies(final_fsm=1))
    ticks = iter([0, 0.1, 0.2, 0.8, 1.4])
    monkeypatch.setattr(hardware.time, "monotonic", lambda: next(ticks))
    with pytest.raises(TimeoutError, match="FSM 0 was not confirmed"):
        hardware.request_official_stance("cpp", "eth10", readiness_timeout=1)
    assert "stance" not in client.calls
    assert client.calls.count("zero-torque") == 1


def test_existing_controller_blocks_all_rpc_before_startup(monkeypatch):
    client = install(monkeypatch, {})

    def blocked():
        raise RuntimeError("Existing robot controller detected")

    monkeypatch.setattr(hardware, "ensure_no_existing_controller", blocked)
    with pytest.raises(RuntimeError, match="Existing robot controller"):
        hardware.request_official_stance("cpp", "eth10")
    assert not client.calls


def test_process_guard_detects_old_bridge_and_ignores_own_pid(tmp_path):
    for pid, argv in {
        101: b"python\0-m\0holomotion.src.deployment.supermimic_r1\0",
        102: b"/robot/r1_realtime_bridge\0--interface\0eth10\0",
        103: b"python\0-m\0holosoma_inference.run_policy\0",
    }.items():
        process = tmp_path / str(pid)
        process.mkdir()
        (process / "cmdline").write_bytes(argv)
    with pytest.raises(RuntimeError, match="PID 102.*PID 103") as result:
        hardware.ensure_no_existing_controller(tmp_path, current_pid=101)
    assert "PID 101" not in str(result.value)
    (tmp_path / "102/cmdline").unlink()
    (tmp_path / "103/cmdline").unlink()
    hardware.ensure_no_existing_controller(tmp_path, current_pid=101)
