"""R1 hardware adapter using C++ SDK for both mode RPC and realtime DDS."""

import json
import os
import struct
import subprocess
import threading
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from holomotion.src.deployment.r1_bridge_client import R1RealtimeBridgeClient
from holomotion.src.deployment.r1_hardware_config import (
    R1_EFFORT_LIMITS,
    R1_LOWER_LIMITS,
    R1_TRAINING_KD,
    R1_UPPER_LIMITS,
)


class CppModeClient:
    def __init__(self, executable, interface, domain=0):
        self.executable = Path(executable)
        self.interface, self.domain, self.timeout = interface, domain, 5.0

    def SetTimeout(self, value):  # noqa: N802
        self.timeout = float(value)

    def Init(self):  # noqa: N802
        if not self.executable.is_file():
            raise FileNotFoundError(self.executable)

    def call(self, operation):
        result = subprocess.run(
            [
                str(self.executable),
                "--interface",
                self.interface,
                "--domain",
                str(self.domain),
                "--timeout",
                str(self.timeout),
                operation,
            ],
            capture_output=True,
            text=True,
            timeout=self.timeout + 10,
        )
        for line in reversed(result.stdout.splitlines()):
            try:
                report = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(report, dict) and "status" in report:
                if result.returncode != 0 and report["status"] == 0:
                    raise RuntimeError("C++ mode RPC exited abnormally")
                return int(report["status"]), report
        raise RuntimeError(
            f"C++ mode RPC {operation} failed: "
            f"{result.stderr[-1000:]} {result.stdout[-1000:]}"
        )

    def CheckMode(self):  # noqa: N802
        return self.call("check")

    def ReleaseMode(self):  # noqa: N802
        return self.call("release")


def rpc_error(status):
    return {
        3102: "Send request error",
        3103: "API is not registered",
        3104: "RPC API timeout",
    }.get(status, "SDK RPC error")


def ensure_no_existing_controller(proc_root=Path("/proc"), current_pid=None):
    """Reject known leftover writers without killing or commanding them."""
    current_pid = os.getpid() if current_pid is None else current_pid
    controller_names = {
        "r1_realtime_bridge",
        "run_policy",
        "run_policy.py",
        "holosoma_inference.run_policy",
        "holomotion.src.deployment.supermimic_r1",
    }
    active = []
    for process in proc_root.iterdir():
        if not process.name.isdigit() or int(process.name) == current_pid:
            continue
        try:
            argv = (process / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        names = {
            Path(arg.decode(errors="replace")).name for arg in argv if arg
        }
        matched = names & controller_names
        if matched:
            active.append(f"PID {process.name}: {', '.join(sorted(matched))}")
    if active:
        raise RuntimeError(
            "Existing robot controller detected; stop it before restarting: "
            + "; ".join(active)
            + ". No mode change was sent."
        )


def confirm_zero_torque(client, timeout, poll_interval):
    """Issue ZeroTorque once and require a readback of official FSM 0."""
    print("进入官方零力矩模式（FSM 0），确认后再请求站立。", flush=True)
    client.SetTimeout(10)
    status, _ = client.call("zero-torque")
    if status != 0:
        raise RuntimeError(
            f"Official ZeroTorque request failed: {status} "
            f"({rpc_error(status)}); Stance was not sent"
        )
    client.SetTimeout(2)
    deadline = time.monotonic() + timeout
    last_status, last_fsm = None, None
    while time.monotonic() < deadline:
        last_status, report = client.call("state")
        last_fsm = report.get("fsm_id")
        if last_status == 0:
            if not isinstance(last_fsm, int) or last_fsm < 0:
                raise RuntimeError(
                    "ZeroTorque verification returned invalid FSM"
                )
            if last_fsm == 0:
                print("零力矩 FSM 0 已确认。", flush=True)
                return
        elif last_status not in (3102, 3104):
            raise RuntimeError(
                f"ZeroTorque verification failed: {last_status} "
                f"({rpc_error(last_status)})"
            )
        time.sleep(poll_interval)
    raise TimeoutError(
        "ZeroTorque request was accepted but FSM 0 was not confirmed; "
        f"status={last_status}, fsm={last_fsm}; Stance was not sent"
    )


def request_official_stance(
    executable, interface, *, readiness_timeout=15.0, poll_interval=0.2
):
    """Recover empty mode through verified ZeroTorque, then request Stance.

    This is an actuating startup function, called only by --enable-robot.
    Readiness polls are read-only; mode selection and Stance are never
    blindly repeated after an ambiguous timeout.
    """
    if (
        not np.isfinite([readiness_timeout, poll_interval]).all()
        or readiness_timeout <= 0
        or poll_interval <= 0
    ):
        raise ValueError("Official readiness timeouts must be positive")
    ensure_no_existing_controller()
    client = CppModeClient(executable, interface)
    client.SetTimeout(2)
    client.Init()
    status, mode = client.CheckMode()
    if status != 0:
        raise RuntimeError(
            f"Official mode query failed: {status} ({rpc_error(status)}); "
            "no mode change or LowCmd was sent"
        )
    if not isinstance(mode.get("name"), str):
        raise RuntimeError("Official mode query returned an invalid name")
    was_released = not mode["name"]
    if was_released:
        print(
            "官方运动服务已释放，正在通过 C++ SDK 恢复 ai 模式。",
            flush=True,
        )
        status, _ = client.call("select-ai")
        if status != 0:
            raise RuntimeError(
                f"Restore official ai mode failed: {status} "
                f"({rpc_error(status)}); not retrying mode selection"
            )
    deadline = time.monotonic() + readiness_timeout
    ready = False
    last_status, last_fsm = None, None
    while time.monotonic() < deadline:
        status, mode = client.CheckMode()
        if status == 0 and mode.get("name"):
            last_status, state = client.call("state")
            last_fsm = state.get("fsm_id")
            if (
                last_status == 0
                and isinstance(last_fsm, int)
                and last_fsm >= 0
            ):
                ready = True
                break
            if last_status == 0:
                raise RuntimeError("Official state query returned invalid FSM")
            if last_status not in (3102, 3104):
                raise RuntimeError(
                    f"Official state query failed: {last_status} "
                    f"({rpc_error(last_status)})"
                )
        elif status not in (0, 3102, 3104):
            raise RuntimeError(
                f"Official mode query failed: {status} ({rpc_error(status)})"
            )
        else:
            last_status = status
        time.sleep(poll_interval)
    if not ready:
        raise TimeoutError(
            "Official sport service is not ready; "
            f"mode={mode.get('name')!r}, status={last_status}, "
            f"fsm={last_fsm}; Stance and LowCmd were not sent"
        )
    print(f"官方服务已就绪：{mode['name']}，FSM={last_fsm}。", flush=True)
    if was_released:
        confirm_zero_torque(client, readiness_timeout, poll_interval)
    print("请求官方 Stance（FSM 4）。", flush=True)
    client.SetTimeout(10)
    status, _ = client.call("stance")
    if status != 0:
        raise RuntimeError(
            f"C++ official Stance request failed: {status} "
            f"({rpc_error(status)}); no model takeover or LowCmd was started"
        )
    return client


# Takeover and IPC adapted from HoloSoma, Apache-2.0.
# See cpp/LICENSE.holosoma and cpp/NOTICE.holosoma.
class _NotifyingLock:
    def __init__(self, owner, lock):
        self._owner, self._lock = owner, lock

    def __enter__(self):
        self._lock.acquire()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._lock.release()
        if exc_type is None:
            self._owner._sync_latest_command_to_cpp()
        return False


class _CppPublisherAdapter:
    def __init__(self, bridge):
        self._bridge = bridge

    def Init(self):  # noqa: N802
        self._bridge.prepare_lowcmd()


class R1CppInterface:
    """Standalone R1 controller: all DDS and official RPC live in C++ SDK."""

    def __init__(
        self,
        robot_config,
        domain_id=0,
        interface_str=None,
        use_joystick=True,
        *,
        mode_rpc,
        bridge_executable,
        defer_low_level_takeover=True,
        state_timeout_s=5.0,
        stale_state_s=0.1,
        max_target_error_rad=1.0,
        max_source_age_ms=30.0,
        writer_rate_hz=500.0,
    ):
        if not defer_low_level_takeover:
            raise ValueError(
                "R1 requires explicit operator-confirmed takeover"
            )
        self.robot_config = robot_config
        self.domain_id, self.interface_str = domain_id, interface_str
        self.use_joystick = use_joystick
        self._wc_key_map = {
            1: "R1",
            2: "L1",
            3: "L1+R1",
            8: "select",
            256: "A",
            512: "B",
        }
        self._closed = self._low_level_active = False
        self._policy_clock_enabled = False
        self._publisher = self._cpp_bridge = None
        self._kp_level = self._kd_level = 1.0
        self._stale_state_s, self._max_source_age_ms = (
            stale_state_s,
            max_source_age_ms,
        )
        self._max_target_error_rad = max_target_error_rad
        self._cpp_writer_rate_hz = writer_rate_hz
        self._latest_command = self._control_error = None
        self._command_lock = _NotifyingLock(self, threading.Lock())
        self._trace_phase = 0
        self._trace_callback = self._trace_error = None
        self._last_cpp_trace_write_count = -1
        self._loop_started_at = None
        self._pending_cpp_blend_s = 0.0
        self._takeover_blend_duration_s = 0.0
        self._authority_probe_result = None
        self._motion_switcher_type = lambda: CppModeClient(
            mode_rpc, interface_str, domain_id
        )
        self._channel_publisher_type = lambda _name, _type: (
            _CppPublisherAdapter(self._cpp_bridge)
        )
        self._low_cmd_type = object
        try:
            self._cpp_bridge = R1RealtimeBridgeClient(
                bridge_executable,
                interface=interface_str,
                domain_id=domain_id,
                joint_slots=robot_config.joint2motor,
                writer_rate_hz=writer_rate_hz,
                state_rate_hz=200,
                max_source_age_ms=max_source_age_ms,
                startup_timeout_s=state_timeout_s,
            )
        except BaseException:
            self.close()
            raise

    def _state_snapshot(self):
        state = self._cpp_bridge.latest_state(min(self._stale_state_s, 0.1))
        if state.relative_source_age_ms > self._max_source_age_ms:
            raise RuntimeError("R1 source-time state is too old")
        if state.command_timed_out:
            raise RuntimeError("R1 C++ stop is latched; restart controller")
        return state.sdk_state

    def _activate_low_level(
        self,
        *,
        takeover_blend_seconds: float = 0.0,
        authority_settle_seconds: float = 1.0,
    ) -> None:
        """Release official control and establish a measured-posture bridge.

        The R1 log shows that motor authority can arrive roughly 0.65 seconds
        after ``ReleaseMode`` reports completion.  Keep refreshing the posture
        measured at handheld confirmation while the policy clock is stopped,
        then rebase the handoff on the latest measured state.  This is not a
        frozen-policy phase: the learned policy has not started yet.
        """
        if self._closed:
            raise RuntimeError("R1 interface is closed")
        if self._low_level_active:
            return
        if (
            not np.isfinite(takeover_blend_seconds)
            or takeover_blend_seconds < 0.0
        ):
            raise ValueError(
                "takeover_blend_seconds must be finite and non-negative"
            )
        if (
            not np.isfinite(authority_settle_seconds)
            or authority_settle_seconds < 0.0
        ):
            raise ValueError(
                "authority_settle_seconds must be finite and non-negative"
            )

        state = self._state_snapshot()
        slots = self.robot_config.joint2motor
        q = self._as_joint_vector(
            "measured takeover posture",
            [state.motor_state[slot].q for slot in slots],
        )
        measured_dq = self._as_joint_vector(
            "measured takeover velocity",
            [state.motor_state[slot].dq for slot in slots],
        )
        measured_tau = self._as_joint_vector(
            "measured takeover torque",
            [state.motor_state[slot].tau_est for slot in slots],
        )
        zeros = np.zeros(26, dtype=np.float64)
        kp = self._as_joint_vector(
            "stiff startup kp", self.robot_config.stiff_startup_kp
        )
        kd = self._as_joint_vector(
            "stiff startup kd", self.robot_config.stiff_startup_kd
        )
        # With dq_cmd=0, compensate the initial damping term so the first
        # LowCmd reconstructs the torque observed under official Stance.
        tau = measured_tau + kd * measured_dq
        command = (q.copy(), zeros.copy(), tau.copy(), kp.copy(), kd.copy())
        self._takeover_q = q.copy()
        self._takeover_dq = zeros.copy()
        self._takeover_tau = tau.copy()
        self._takeover_kp = kp.copy()
        self._takeover_kd = kd.copy()
        self._takeover_blend_duration_s = float(takeover_blend_seconds)
        self._takeover_blend_started_at = None

        publisher = self._channel_publisher_type(
            "rt/lowcmd", self._low_cmd_type
        )
        publisher.Init()
        self._publisher = publisher

        # Match Unitree's official R1 low-level example: relinquish any active
        # high-level motion service before publishing rt/lowcmd.
        switcher = self._motion_switcher_type()
        switcher.SetTimeout(5.0)
        switcher.Init()
        deadline = time.monotonic() + 10.0
        bridge_started = False
        while True:
            status, result = switcher.CheckMode()
            if status != 0:
                raise RuntimeError(f"R1 CheckMode failed with status {status}")
            if not result.get("name"):
                break
            release_status, _ = switcher.ReleaseMode()
            if release_status != 0:
                raise RuntimeError(
                    f"R1 ReleaseMode failed with status {release_status}"
                )
            # ReleaseMode returned success: begin refreshing the measured
            # posture immediately, even if the service needs another status
            # poll before it disappears from CheckMode().
            if not bridge_started:
                self._begin_low_level_bridge(command)
                bridge_started = True
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Timed out releasing R1 high-level motion service"
                )
            # The bridge is already refreshing commands, so a short service
            # polling delay is safe and avoids a busy ReleaseMode loop.
            time.sleep(0.01)

        if not bridge_started:
            self._begin_low_level_bridge(command)

        # Do not start policy inference or advance the motion clock until the
        # low-level writer has had time to gain authority.  On the 05:14 robot
        # run, joint motion began 0.65 s after policy timing had already begun,
        # causing 32 frames of target error to be applied at once.
        settle_deadline = time.monotonic() + float(authority_settle_seconds)
        while True:
            if self._control_error is not None:
                raise RuntimeError(
                    "R1 low-level bridge stopped during authority settling"
                ) from self._control_error
            remaining = settle_deadline - time.monotonic()
            if remaining <= 0.0:
                break
            time.sleep(min(0.02, remaining))

        # A posture hold cannot prove that LowCmd has motor authority: the
        # official Stance controller and the bridge request nearly the same
        # posture. The 2026-10-05 trace showed that policy time advanced for
        # 0.576 s before q/tau_est reacted at all. Verify authority with a tiny
        # non-load-bearing wrist motion while policy time is still frozen.
        state = self._state_snapshot()
        q = self._as_joint_vector(
            "settled takeover posture",
            [state.motor_state[slot].q for slot in slots],
        )
        measured_dq = self._as_joint_vector(
            "settled takeover velocity",
            [state.motor_state[slot].dq for slot in slots],
        )
        measured_tau = self._as_joint_vector(
            "settled takeover torque",
            [state.motor_state[slot].tau_est for slot in slots],
        )
        tau = measured_tau + kd * measured_dq
        self._authority_probe_result = self._confirm_low_level_authority(
            q,
            zeros,
            tau,
            kp,
            kd,
        )

        # Rebase the upcoming blend on the posture and load measured after the
        # verified ownership transition, including the small probe response.
        state = self._state_snapshot()
        q = self._as_joint_vector(
            "verified takeover posture",
            [state.motor_state[slot].q for slot in slots],
        )
        measured_dq = self._as_joint_vector(
            "verified takeover velocity",
            [state.motor_state[slot].dq for slot in slots],
        )
        measured_tau = self._as_joint_vector(
            "verified takeover torque",
            [state.motor_state[slot].tau_est for slot in slots],
        )
        tau = measured_tau + kd * measured_dq
        command = (q.copy(), zeros.copy(), tau.copy(), kp.copy(), kd.copy())
        with self._command_lock:
            self._latest_command = command
        self._takeover_q = q.copy()
        self._takeover_dq = zeros.copy()
        self._takeover_tau = tau.copy()
        self._takeover_kp = kp.copy()
        self._takeover_kd = kd.copy()

    def _confirm_low_level_authority(
        self,
        baseline_q: np.ndarray,
        baseline_dq: np.ndarray,
        baseline_tau: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        *,
        timeout_s: float = 3.0,
        probe_amplitude_rad: float = 0.03,
        position_threshold_rad: float = 0.004,
        torque_threshold_nm: float = 0.15,
        required_fresh_samples: int = 3,
        now_fn=None,
        sleep_fn=None,
    ) -> dict[str, float | str]:
        """Prove that LowCmd reaches a motor before policy time may advance.

        The probe uses left wrist roll so no support-leg target is changed. A
        three-sample, signed response prevents encoder/torque noise from being
        mistaken for authority. The command is always restored to a hold at
        the latest measured posture, including on timeout.
        """
        if now_fn is None:
            now_fn = time.monotonic
        if sleep_fn is None:
            sleep_fn = time.sleep
        if timeout_s <= 0.0 or probe_amplitude_rad <= 0.0:
            raise ValueError(
                "authority probe timeout and amplitude must be positive"
            )
        if required_fresh_samples < 1:
            raise ValueError("required_fresh_samples must be positive")

        joint_name = "left_wrist_roll_joint"
        try:
            joint_index = tuple(self.robot_config.dof_names).index(joint_name)
        except ValueError as error:
            raise RuntimeError(
                f"R1 authority probe joint is missing: {joint_name}"
            ) from error

        lower = np.asarray(R1_LOWER_LIMITS, dtype=np.float64)
        upper = np.asarray(R1_UPPER_LIMITS, dtype=np.float64)
        positive_margin = upper[joint_index] - baseline_q[joint_index]
        negative_margin = baseline_q[joint_index] - lower[joint_index]
        direction = 1.0 if positive_margin >= negative_margin else -1.0
        available_margin = max(positive_margin, negative_margin)
        amplitude = min(
            float(probe_amplitude_rad), 0.5 * float(available_margin)
        )
        if amplitude < 2.0 * position_threshold_rad:
            raise RuntimeError(
                f"Insufficient {joint_name} range for authority probe: "
                f"{available_margin:.6f} rad"
            )

        slots = self.robot_config.joint2motor
        slot = slots[joint_index]
        state = self._state_snapshot()
        baseline_tick = int(state.tick)
        baseline_tau_est = float(state.motor_state[slot].tau_est)

        probe_q = np.asarray(baseline_q, dtype=np.float64).copy()
        probe_q[joint_index] += direction * amplitude
        probe_command = (
            probe_q,
            np.asarray(baseline_dq, dtype=np.float64).copy(),
            np.asarray(baseline_tau, dtype=np.float64).copy(),
            np.asarray(kp, dtype=np.float64).copy(),
            np.asarray(kd, dtype=np.float64).copy(),
        )
        with self._command_lock:
            self._latest_command = probe_command

        started_at = now_fn()
        deadline = started_at + float(timeout_s)
        last_tick = baseline_tick
        consecutive = 0
        signal = None
        position_delta = 0.0
        torque_delta = 0.0
        latest_state = state
        try:
            while now_fn() < deadline:
                if self._control_error is not None:
                    raise RuntimeError(
                        "R1 low-level bridge stopped during authority probe"
                    ) from self._control_error
                latest_state = self._state_snapshot()
                tick = int(latest_state.tick)
                if tick == last_tick:
                    sleep_fn(0.002)
                    continue
                last_tick = tick
                position_delta = direction * (
                    float(latest_state.motor_state[slot].q)
                    - baseline_q[joint_index]
                )
                torque_delta = direction * (
                    float(latest_state.motor_state[slot].tau_est)
                    - baseline_tau_est
                )
                if position_delta >= position_threshold_rad:
                    signal = "position"
                    consecutive += 1
                elif torque_delta >= torque_threshold_nm:
                    signal = "torque"
                    consecutive += 1
                else:
                    signal = None
                    consecutive = 0
                if consecutive >= required_fresh_samples:
                    break
                sleep_fn(0.002)
            else:
                elapsed = now_fn() - started_at
                raise TimeoutError(
                    "R1 LowCmd authority probe timed out after "
                    f"{elapsed:.2f}s: {joint_name} did not respond "
                    f"(dq={position_delta:.5f} rad, "
                    f"dtau={torque_delta:.3f} Nm)"
                )
        finally:
            # Remove the probe before returning or propagating an error. Use
            # the latest measured posture/load so the replacement is torque
            # continuous rather than snapping back to the original wrist q.
            latest_q = self._as_joint_vector(
                "post-probe posture",
                [latest_state.motor_state[item].q for item in slots],
            )
            latest_dq = self._as_joint_vector(
                "post-probe velocity",
                [latest_state.motor_state[item].dq for item in slots],
            )
            latest_tau = self._as_joint_vector(
                "post-probe torque",
                [latest_state.motor_state[item].tau_est for item in slots],
            )
            hold_command = (
                latest_q,
                np.zeros_like(latest_q),
                latest_tau + np.asarray(kd, dtype=np.float64) * latest_dq,
                np.asarray(kp, dtype=np.float64).copy(),
                np.asarray(kd, dtype=np.float64).copy(),
            )
            with self._command_lock:
                self._latest_command = hold_command

        return {
            "joint": joint_name,
            "signal": str(signal),
            "elapsed_s": float(now_fn() - started_at),
            "position_delta_rad": float(position_delta),
            "torque_delta_nm": float(torque_delta),
        }

    @staticmethod
    def _as_joint_vector(name: str, value, expected: int = 26) -> np.ndarray:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
        if array.size != expected:
            raise ValueError(
                f"{name} must contain {expected} values, got {array.size}"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} contains non-finite values")
        return array

    def set_trace_callback(self, callback) -> None:
        """Install a non-critical observer for successfully written packets."""
        self._trace_callback = callback

    def _record_low_level_trace(
        self,
        state,
        q: np.ndarray,
        dq: np.ndarray,
        tau: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        current_q: np.ndarray,
        current_dq: np.ndarray,
        bridge_state=None,
    ) -> None:
        callback = self._trace_callback
        if callback is None:
            return
        try:
            slots = self.robot_config.joint2motor
            current_tau = np.asarray(
                [state.motor_state[slot].tau_est for slot in slots],
                dtype=np.float64,
            )
            expected_torque = (
                tau + kp * (q - current_q) + kd * (dq - current_dq)
            )
            callback(
                phase=self._trace_phase,
                measured_q=current_q,
                measured_dq=current_dq,
                measured_tau_est=current_tau,
                cmd_q=q,
                cmd_dq=dq,
                cmd_tau_ff=tau,
                cmd_kp=kp,
                cmd_kd=kd,
                expected_torque=expected_torque,
                imu_quat=np.asarray(
                    state.imu_state.quaternion, dtype=np.float64
                ),
                imu_gyro=np.asarray(
                    state.imu_state.gyroscope, dtype=np.float64
                ),
                imu_acc=np.asarray(
                    state.imu_state.accelerometer, dtype=np.float64
                ),
                mode_machine=int(state.mode_machine),
                mode_pr=int(state.mode_pr),
                tick=int(state.tick),
                crc=int(state.crc),
                bridge_sequence=-1
                if bridge_state is None
                else int(bridge_state.sequence),
                bridge_source_arrival_ns=-1
                if bridge_state is None
                else int(bridge_state.arrival_ns),
                bridge_receive_monotonic_ns=(
                    -1
                    if bridge_state is None
                    else int(bridge_state.received_at * 1.0e9)
                ),
                bridge_unwrapped_tick_ms=(
                    -1
                    if bridge_state is None
                    else int(bridge_state.unwrapped_tick_ms)
                ),
                bridge_write_count=-1
                if bridge_state is None
                else int(bridge_state.write_count),
                bridge_rejected_nonforward=(
                    -1
                    if bridge_state is None
                    else int(bridge_state.rejected_nonforward)
                ),
                bridge_crc_errors=-1
                if bridge_state is None
                else int(bridge_state.crc_errors),
                bridge_writer_deadline_misses=(
                    -1
                    if bridge_state is None
                    else int(bridge_state.writer_deadline_misses)
                ),
                bridge_source_sequence_modulo=(
                    -1
                    if bridge_state is None
                    else int(bridge_state.source_sequence_modulo)
                ),
                bridge_relative_source_age_ms=(
                    float("nan")
                    if bridge_state is None
                    else float(bridge_state.relative_source_age_ms)
                ),
                bridge_writer_max_lateness_ms=(
                    float("nan")
                    if bridge_state is None
                    else float(bridge_state.writer_max_lateness_ms)
                ),
            )
        except BaseException as error:
            # Tracing must never be able to interrupt command publication.
            if self._trace_error is None:
                self._trace_error = error

    @staticmethod
    def decode_wireless_remote(remote) -> SimpleNamespace:
        data = bytes(remote)
        if len(data) < 24:
            return SimpleNamespace(lx=0.0, ly=0.0, rx=0.0, keys=0)
        keys = data[2] | (data[3] << 8)
        return SimpleNamespace(
            lx=struct.unpack_from("<f", data, 4)[0],
            rx=struct.unpack_from("<f", data, 8)[0],
            ly=struct.unpack_from("<f", data, 20)[0],
            keys=keys,
        )

    def get_joystick_msg(self):
        if not self.use_joystick:
            return None
        return self.decode_wireless_remote(
            self._state_snapshot().wireless_remote
        )

    def get_joystick_key(self, wc_msg=None):
        if wc_msg is None:
            wc_msg = self.get_joystick_msg()
        return None if wc_msg is None else self._wc_key_map.get(wc_msg.keys)

    @property
    def low_level_active(self) -> bool:
        return self._low_level_active

    @property
    def authority_probe_result(self):
        return self._authority_probe_result

    @property
    def trace_error(self):
        return self._trace_error

    def _wire_command(self, command):
        q, dq, tau, kp, kd = command
        return (
            np.asarray(q, dtype=np.float64),
            np.asarray(dq, dtype=np.float64),
            np.asarray(tau, dtype=np.float64),
            np.asarray(kp, dtype=np.float64),
            np.asarray(kd, dtype=np.float64),
            np.asarray(R1_LOWER_LIMITS, dtype=np.float64),
            np.asarray(R1_UPPER_LIMITS, dtype=np.float64),
            np.asarray(R1_EFFORT_LIMITS, dtype=np.float64),
            float(self._max_target_error_rad),
        )

    def _sync_latest_command_to_cpp(self) -> None:
        bridge = self._cpp_bridge
        command = self._latest_command
        if bridge is None or command is None or not self._low_level_active:
            return
        blend = self._pending_cpp_blend_s
        self._pending_cpp_blend_s = 0.0
        bridge.set_command(
            self._wire_command(command),
            phase=self._trace_phase,
            blend_duration_s=blend,
        )

    def _begin_low_level_bridge(self, command) -> None:
        self._trace_phase = 0
        self._latest_command = command
        self._cpp_bridge.enable_control(self._wire_command(command))
        self._low_level_active = True
        self._loop_started_at = time.perf_counter()

    def activate_low_level(self, **kwargs) -> None:
        self._activate_low_level(**kwargs)
        # The base class rebases its final measured hold after the authority
        # probe. The notifying lock forwards it, but send once more explicitly
        # to make this guarantee independent of implementation details.
        self._sync_latest_command_to_cpp()

    def _record_cpp_trace(self, state) -> None:
        bridge_state = getattr(state, "_bridge_state", None)
        if (
            bridge_state is None
            or bridge_state.write_count == self._last_cpp_trace_write_count
        ):
            return
        self._last_cpp_trace_write_count = bridge_state.write_count
        self._record_low_level_trace(
            state,
            bridge_state.cmd_q,
            bridge_state.cmd_dq,
            bridge_state.cmd_tau,
            bridge_state.cmd_kp,
            bridge_state.cmd_kd,
            bridge_state.q,
            bridge_state.dq,
        )

    def get_low_state(self) -> np.ndarray:
        if self._policy_clock_enabled:
            bridge_state = self._cpp_bridge.wait_for_policy_state(0.1)
            if bridge_state.command_timed_out:
                raise RuntimeError(
                    "R1 C++ stop is latched; restart controller"
                )
            state = bridge_state.sdk_state
        else:
            state = self._state_snapshot()
        self._record_cpp_trace(state)
        slots = self.robot_config.joint2motor
        joint_pos = np.asarray(
            [state.motor_state[slot].q for slot in slots], dtype=np.float64
        )
        joint_vel = np.asarray(
            [state.motor_state[slot].dq for slot in slots], dtype=np.float64
        )
        quat = np.asarray(state.imu_state.quaternion, dtype=np.float64)
        quat_norm = np.linalg.norm(quat)
        if not np.isfinite(quat_norm) or quat_norm < 0.5:
            raise RuntimeError(f"Invalid R1 IMU quaternion: {quat.tolist()}")
        quat /= quat_norm
        base_pos = np.zeros(3, dtype=np.float64)
        base_lin_vel = np.zeros(3, dtype=np.float64)
        base_ang_vel = np.asarray(state.imu_state.gyroscope, dtype=np.float64)
        result = np.concatenate(
            (base_pos, quat, joint_pos, base_lin_vel, base_ang_vel, joint_vel)
        )
        if not np.all(np.isfinite(result)):
            raise RuntimeError("R1 low state contains non-finite values")
        return result.reshape(1, -1)

    def enable_policy_clock(self, rate_hz=50):
        self._cpp_bridge.enable_policy_clock(rate_hz)
        self._policy_clock_enabled = True

    def send_low_command(
        self,
        cmd_q: np.ndarray,
        cmd_dq: np.ndarray,
        cmd_tau: np.ndarray,
        dof_pos_latest: np.ndarray | None = None,
        kp_override: np.ndarray | None = None,
        kd_override: np.ndarray | None = None,
    ):
        if self._closed:
            raise RuntimeError("R1 interface is closed")
        if not self._low_level_active:
            raise RuntimeError("R1 low-level control has not been activated")
        q = self._as_joint_vector("cmd_q", cmd_q)
        dq = self._as_joint_vector("cmd_dq", cmd_dq)
        tau = self._as_joint_vector("cmd_tau", cmd_tau)
        kp_source = (
            kp_override
            if kp_override is not None
            else self.robot_config.motor_kp
        )
        kd_source = (
            kd_override
            if kd_override is not None
            else self.robot_config.motor_kd
        )
        if kp_source is None or kd_source is None:
            raise RuntimeError(
                "R1 KP/KD have not been resolved from policy metadata"
            )
        kp = self._as_joint_vector("kp", kp_source) * self._kp_level
        kd = self._as_joint_vector("kd", kd_source) * self._kd_level
        first_policy_command = self._trace_phase == 0
        self._trace_phase = 1
        self._pending_cpp_blend_s = (
            self._takeover_blend_duration_s if first_policy_command else 0.0
        )
        with self._command_lock:
            self._latest_command = (
                q.copy(),
                dq.copy(),
                tau.copy(),
                kp.copy(),
                kd.copy(),
            )

    def enter_damping(self, duration_s: float = 0.5) -> None:
        if not self._low_level_active or self._cpp_bridge is None:
            return
        self._trace_phase = 2
        state = self._state_snapshot()
        q = np.asarray(
            [
                state.motor_state[slot].q
                for slot in self.robot_config.joint2motor
            ],
            dtype=np.float64,
        )
        zeros = np.zeros(26, dtype=np.float64)
        kd = np.asarray(R1_TRAINING_KD, dtype=np.float64)
        with self._command_lock:
            self._latest_command = (q, zeros, zeros, zeros, kd)
        deadline = time.monotonic() + duration_s
        while time.monotonic() < deadline:
            if self._cpp_bridge.stats["command_timed_out"]:
                break
            time.sleep(min(0.02, deadline - time.monotonic()))

    def close(self) -> None:
        if self._closed:
            return
        try:
            if self._low_level_active:
                self.enter_damping()
        finally:
            self._closed = True
            if self._cpp_bridge is not None:
                self._cpp_bridge.close()

    @property
    def control_loop_stats(self) -> dict:
        stats = {} if self._cpp_bridge is None else self._cpp_bridge.stats
        write_count = int(stats.get("write_count", 0))
        duration = (
            0.0
            if self._loop_started_at is None
            else max(0.0, time.perf_counter() - self._loop_started_at)
        )
        rate = 0.0 if duration <= 0.0 else write_count / duration
        return {
            "requested_rate_hz": self._cpp_writer_rate_hz,
            "write_count": write_count,
            "duration_s": duration,
            "estimated_rate_hz": rate,
            "deadline_misses": int(stats.get("deadline_misses", 0)),
            "max_lateness_ms": float(stats.get("max_lateness_ms", 0.0)),
            "trace_decimation": max(
                1, int(round(self._cpp_writer_rate_hz / 50.0))
            ),
            "rejected_nonforward": int(stats.get("rejected_nonforward", 0)),
            "crc_errors": int(stats.get("crc_errors", 0)),
            "relative_source_age_ms": float(
                stats.get("relative_source_age_ms", 0.0)
            ),
            "accepted_policy_states": int(
                stats.get("accepted_policy_states", 0)
            ),
            "stale_policy_rejections": int(
                stats.get("stale_policy_rejections", 0)
            ),
            "policy_wait_timeouts": int(stats.get("policy_wait_timeouts", 0)),
        }


def hardware_type(mode_rpc):
    return partial(R1CppInterface, mode_rpc=mode_rpc)
