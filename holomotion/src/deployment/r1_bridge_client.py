"""Standalone loopback IPC client for HoloMotion R1 C++ DDS/PD bridge."""

# Adapted from HoloSoma, Apache-2.0.
# See cpp/LICENSE.holosoma and cpp/NOTICE.holosoma.

from __future__ import annotations
import ctypes
import socket
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

DOFS = 26
COMMAND_MAGIC = 0x43423152
STATE_MAGIC = 0x53543152
PROTOCOL_VERSION = 1

COMMAND_PREPARE = 1
COMMAND_ENABLE = 2
COMMAND_SET = 3
COMMAND_DISABLE = 4
COMMAND_SHUTDOWN = 5
COMMAND_HEARTBEAT = 6

STATE_AVAILABLE = 1 << 0
PUBLISHER_PREPARED = 1 << 1
CONTROL_ENABLED = 1 << 2
COMMAND_TIMED_OUT = 1 << 3


class CommandPacket(ctypes.LittleEndianStructure):
    _pack_ = 1
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint16),
        ("type", ctypes.c_uint16),
        ("sequence", ctypes.c_uint64),
        ("sent_ns", ctypes.c_uint64),
        ("phase", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("blend_duration_s", ctypes.c_float),
        ("max_target_error_rad", ctypes.c_float),
        ("q", ctypes.c_float * DOFS),
        ("dq", ctypes.c_float * DOFS),
        ("tau", ctypes.c_float * DOFS),
        ("kp", ctypes.c_float * DOFS),
        ("kd", ctypes.c_float * DOFS),
        ("lower", ctypes.c_float * DOFS),
        ("upper", ctypes.c_float * DOFS),
        ("effort", ctypes.c_float * DOFS),
    ]


class StatePacket(ctypes.LittleEndianStructure):
    _pack_ = 1
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint16),
        ("type", ctypes.c_uint16),
        ("sequence", ctypes.c_uint64),
        ("arrival_ns", ctypes.c_uint64),
        ("unwrapped_tick_ms", ctypes.c_uint64),
        ("write_count", ctypes.c_uint64),
        ("tick", ctypes.c_uint32),
        ("rejected_nonforward", ctypes.c_uint32),
        ("crc_errors", ctypes.c_uint32),
        ("writer_deadline_misses", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("mode_machine", ctypes.c_uint8),
        ("mode_pr", ctypes.c_uint8),
        ("reserved", ctypes.c_uint16),
        ("relative_source_age_ms", ctypes.c_float),
        ("writer_max_lateness_ms", ctypes.c_float),
        ("q", ctypes.c_float * DOFS),
        ("dq", ctypes.c_float * DOFS),
        ("tau_est", ctypes.c_float * DOFS),
        ("quaternion", ctypes.c_float * 4),
        ("gyroscope", ctypes.c_float * 3),
        ("accelerometer", ctypes.c_float * 3),
        ("wireless_remote", ctypes.c_uint8 * 40),
        ("cmd_q", ctypes.c_float * DOFS),
        ("cmd_dq", ctypes.c_float * DOFS),
        ("cmd_tau", ctypes.c_float * DOFS),
        ("cmd_kp", ctypes.c_float * DOFS),
        ("cmd_kd", ctypes.c_float * DOFS),
        ("expected_torque", ctypes.c_float * DOFS),
    ]


if ctypes.sizeof(CommandPacket) != 872:
    raise RuntimeError(
        f"R1 bridge command ABI mismatch: {ctypes.sizeof(CommandPacket)}"
    )
if ctypes.sizeof(StatePacket) != 1088:
    raise RuntimeError(
        f"R1 bridge state ABI mismatch: {ctypes.sizeof(StatePacket)}"
    )


def _array(values, size: int = DOFS) -> np.ndarray:
    return np.ctypeslib.as_array(values, shape=(size,)).astype(
        np.float64, copy=True
    )


class BridgeState:
    """Immutable Python-owned snapshot of one bridge state datagram."""

    def __init__(
        self,
        packet: StatePacket,
        received_at: float,
        joint_slots: tuple[int, ...],
    ):
        self.sequence = int(packet.sequence)
        self.arrival_ns = int(packet.arrival_ns)
        self.unwrapped_tick_ms = int(packet.unwrapped_tick_ms)
        self.write_count = int(packet.write_count)
        self.tick = int(packet.tick)
        self.rejected_nonforward = int(packet.rejected_nonforward)
        self.crc_errors = int(packet.crc_errors)
        self.writer_deadline_misses = int(packet.writer_deadline_misses)
        self.flags = int(packet.flags)
        self.mode_machine = int(packet.mode_machine)
        self.mode_pr = int(packet.mode_pr)
        self.source_sequence_modulo = int(packet.reserved)
        self.relative_source_age_ms = float(packet.relative_source_age_ms)
        self.writer_max_lateness_ms = float(packet.writer_max_lateness_ms)
        self.received_at = float(received_at)
        self.q = _array(packet.q)
        self.dq = _array(packet.dq)
        self.tau_est = _array(packet.tau_est)
        self.quaternion = _array(packet.quaternion, 4)
        self.gyroscope = _array(packet.gyroscope, 3)
        self.accelerometer = _array(packet.accelerometer, 3)
        self.wireless_remote = bytes(packet.wireless_remote)
        self.cmd_q = _array(packet.cmd_q)
        self.cmd_dq = _array(packet.cmd_dq)
        self.cmd_tau = _array(packet.cmd_tau)
        self.cmd_kp = _array(packet.cmd_kp)
        self.cmd_kd = _array(packet.cmd_kd)
        self.expected_torque = _array(packet.expected_torque)

        motor_state = [
            SimpleNamespace(q=0.0, dq=0.0, tau_est=0.0) for _ in range(35)
        ]
        for index, slot in enumerate(joint_slots):
            motor_state[slot] = SimpleNamespace(
                q=float(self.q[index]),
                dq=float(self.dq[index]),
                tau_est=float(self.tau_est[index]),
            )
        self.sdk_state = SimpleNamespace(
            motor_state=motor_state,
            imu_state=SimpleNamespace(
                quaternion=self.quaternion.copy(),
                gyroscope=self.gyroscope.copy(),
                accelerometer=self.accelerometer.copy(),
            ),
            wireless_remote=self.wireless_remote,
            mode_machine=self.mode_machine,
            mode_pr=self.mode_pr,
            tick=self.tick,
            crc=0,
            _bridge_state=self,
        )

    @property
    def publisher_prepared(self) -> bool:
        return bool(self.flags & PUBLISHER_PREPARED)

    @property
    def control_enabled(self) -> bool:
        return bool(self.flags & CONTROL_ENABLED)

    @property
    def command_timed_out(self) -> bool:
        return bool(self.flags & COMMAND_TIMED_OUT)


class R1RealtimeBridgeClient:
    """Own a C++ bridge process and expose latest state snapshots."""

    def __init__(
        self,
        executable: str | Path,
        *,
        interface: str,
        domain_id: int,
        joint_slots,
        writer_rate_hz: float = 500.0,
        state_rate_hz: float = 200.0,
        command_timeout_s: float = 2.0,
        max_source_age_ms: float = 30.0,
        self_test: bool = False,
        startup_timeout_s: float = 5.0,
    ):
        self.executable = Path(executable).expanduser().resolve()
        if not self.executable.is_file():
            raise FileNotFoundError(
                f"R1 C++ realtime bridge is missing: {self.executable}"
            )
        self.joint_slots = tuple(int(value) for value in joint_slots)
        if len(self.joint_slots) != DOFS or len(set(self.joint_slots)) != DOFS:
            raise ValueError("R1 bridge requires 26 unique DDS motor slots")
        self.max_source_age_ms = float(max_source_age_ms)
        if (
            not np.isfinite(self.max_source_age_ms)
            or self.max_source_age_ms <= 0.0
        ):
            raise ValueError("max_source_age_ms must be positive")

        self._state_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._state_socket.bind(("127.0.0.1", 0))
        self._state_socket.settimeout(0.1)
        state_port = self._state_socket.getsockname()[1]
        command_port = self._reserve_udp_port()
        self._command_address = ("127.0.0.1", command_port)
        self._command_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.log_path = Path(
            f"/tmp/r1_realtime_bridge_{timestamp}_{command_port}.log"
        )
        self._log_file = self.log_path.open("w", encoding="utf-8")
        args = [
            str(self.executable),
            "--interface",
            str(interface),
            "--domain",
            str(int(domain_id)),
            "--command-port",
            str(command_port),
            "--state-port",
            str(state_port),
            "--writer-rate",
            str(float(writer_rate_hz)),
            "--state-rate",
            str(float(state_rate_hz)),
            "--command-timeout",
            str(float(command_timeout_s)),
        ]
        if self_test:
            args.append("--self-test")
        self._process = subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        self._condition = threading.Condition()
        self._send_lock = threading.Lock()
        self._latest: BridgeState | None = None
        self._closed = False
        self._receive_error: BaseException | None = None
        self._sequence = 0
        self._policy_clock_enabled = False
        self._policy_tick_period_ms = 20
        self._last_policy_tick_ms: int | None = None
        self._accepted_policy_states = 0
        self._stale_policy_rejections = 0
        self._policy_wait_timeouts = 0
        self._receiver = threading.Thread(
            target=self._receive_loop, name="r1-cpp-state", daemon=True
        )
        self._heartbeat = threading.Thread(
            target=self._heartbeat_loop, name="r1-cpp-heartbeat", daemon=True
        )
        self._receiver.start()
        self._heartbeat.start()
        try:
            self.wait_for_state(timeout_s=startup_timeout_s)
        except BaseException:
            self.close(force=True)
            raise

    @staticmethod
    def _reserve_udp_port() -> int:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            probe.bind(("127.0.0.1", 0))
            return int(probe.getsockname()[1])
        finally:
            probe.close()

    def _process_error(self, prefix: str) -> RuntimeError:
        return_code = self._process.poll()
        try:
            self._log_file.flush()
            tail = self.log_path.read_text(encoding="utf-8", errors="replace")[
                -2000:
            ]
        except Exception:
            tail = "<bridge log unavailable>"
        return RuntimeError(
            f"{prefix}; C++ bridge returncode={return_code}; "
            f"log={self.log_path}\n{tail}"
        )

    def _receive_loop(self) -> None:
        try:
            while not self._closed:
                try:
                    data, _ = self._state_socket.recvfrom(65535)
                except socket.timeout:
                    if self._process.poll() is not None and not self._closed:
                        raise self._process_error(
                            "R1 C++ realtime bridge exited"
                        )
                    continue
                latest_data = data
                self._state_socket.setblocking(False)
                try:
                    while True:
                        latest_data, _ = self._state_socket.recvfrom(65535)
                except BlockingIOError:
                    pass
                finally:
                    self._state_socket.settimeout(0.1)
                if len(latest_data) != ctypes.sizeof(StatePacket):
                    continue
                packet = StatePacket.from_buffer_copy(latest_data)
                if (
                    packet.magic != STATE_MAGIC
                    or packet.version != PROTOCOL_VERSION
                ):
                    continue
                snapshot = BridgeState(
                    packet, time.monotonic(), self.joint_slots
                )
                with self._condition:
                    if (
                        self._latest is None
                        or snapshot.sequence > self._latest.sequence
                    ):
                        self._latest = snapshot
                        self._condition.notify_all()
        except BaseException as error:
            if not self._closed:
                with self._condition:
                    self._receive_error = error
                    self._condition.notify_all()

    def _heartbeat_loop(self) -> None:
        while not self._closed:
            try:
                self._send(COMMAND_HEARTBEAT)
            except Exception:
                if not self._closed:
                    return
            time.sleep(0.1)

    def _send(
        self,
        command_type: int,
        command=None,
        *,
        phase: int = 0,
        blend_duration_s: float = 0.0,
    ) -> None:
        # Heartbeat and policy threads share one UDP socket. Sequence
        # allocation and send must be atomic or a newer heartbeat can overtake
        # a policy command and make C++ reject that command as out-of-order.
        with self._send_lock:
            self._send_unlocked(
                command_type,
                command,
                phase=phase,
                blend_duration_s=blend_duration_s,
            )

    def _send_unlocked(
        self,
        command_type: int,
        command=None,
        *,
        phase: int = 0,
        blend_duration_s: float = 0.0,
    ) -> None:
        packet = CommandPacket()
        packet.magic = COMMAND_MAGIC
        packet.version = PROTOCOL_VERSION
        packet.type = int(command_type)
        with self._condition:
            self._sequence += 1
            packet.sequence = self._sequence
        packet.sent_ns = time.monotonic_ns()
        packet.phase = int(phase)
        packet.blend_duration_s = float(blend_duration_s)
        if command is not None:
            q, dq, tau, kp, kd, lower, upper, effort, max_error = command
            packet.max_target_error_rad = float(max_error)
            for field, values in (
                (packet.q, q),
                (packet.dq, dq),
                (packet.tau, tau),
                (packet.kp, kp),
                (packet.kd, kd),
                (packet.lower, lower),
                (packet.upper, upper),
                (packet.effort, effort),
            ):
                array = np.asarray(values, dtype=np.float32).reshape(-1)
                if array.size != DOFS or not np.all(np.isfinite(array)):
                    raise ValueError(
                        "R1 bridge commands require 26 finite values"
                    )
                field[:] = array.tolist()
        self._command_socket.sendto(bytes(packet), self._command_address)

    def _wait_for(
        self, predicate, timeout_s: float, description: str
    ) -> BridgeState:
        deadline = time.monotonic() + float(timeout_s)
        with self._condition:
            while True:
                if self._receive_error is not None:
                    raise RuntimeError(
                        "R1 bridge state receiver failed"
                    ) from self._receive_error
                if self._process.poll() is not None:
                    raise self._process_error("R1 C++ realtime bridge exited")
                if self._latest is not None and predicate(self._latest):
                    return self._latest
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise TimeoutError(description)
                self._condition.wait(min(remaining, 0.1))

    def wait_for_state(self, timeout_s: float = 5.0) -> BridgeState:
        return self._wait_for(
            lambda state: bool(state.flags & STATE_AVAILABLE),
            timeout_s,
            f"No state from R1 C++ bridge within {timeout_s:.2f}s",
        )

    def latest_state(self, stale_after_s: float) -> BridgeState:
        state = self.wait_for_state(timeout_s=stale_after_s)
        # C++ arrival_ns and Python share the kernel CLOCK_MONOTONIC epoch.
        # Datagrams may continue after the robot's LowState publisher stops.
        age = (time.monotonic_ns() - state.arrival_ns) / 1e9
        if age > stale_after_s:
            raise RuntimeError(
                f"R1 source LowState is stale ({age * 1000.0:.0f} ms)"
            )
        return state

    def enable_policy_clock(self, rate_hz: float) -> None:
        if not np.isfinite(rate_hz) or rate_hz <= 0.0:
            raise ValueError("policy rate must be positive")
        state = self.latest_state(stale_after_s=0.2)
        with self._condition:
            self._policy_tick_period_ms = max(
                1, int(round(1000.0 / float(rate_hz)))
            )
            self._last_policy_tick_ms = state.unwrapped_tick_ms
            self._policy_clock_enabled = True

    def wait_for_policy_state(self, timeout_s: float) -> BridgeState:
        with self._condition:
            if not self._policy_clock_enabled:
                return self.latest_state(stale_after_s=timeout_s)
            previous = self._last_policy_tick_ms
            required = self._policy_tick_period_ms

        def acceptable(state: BridgeState) -> bool:
            if (
                previous is not None
                and state.unwrapped_tick_ms - previous < required
            ):
                return False
            if state.relative_source_age_ms > self.max_source_age_ms:
                self._stale_policy_rejections += 1
                return False
            return True

        try:
            state = self._wait_for(
                acceptable,
                timeout_s,
                f"No fresh R1 source-time state within {timeout_s:.3f}s",
            )
        except TimeoutError:
            self._policy_wait_timeouts += 1
            raise
        with self._condition:
            self._last_policy_tick_ms = state.unwrapped_tick_ms
            self._accepted_policy_states += 1
        return state

    def prepare_lowcmd(self, timeout_s: float = 2.0) -> None:
        deadline = time.monotonic() + timeout_s
        while True:
            self._send(COMMAND_PREPARE)
            try:
                self._wait_for(
                    lambda state: state.publisher_prepared,
                    0.15,
                    "C++ bridge did not prepare LowCmd publisher",
                )
                return
            except TimeoutError:
                if time.monotonic() >= deadline:
                    raise

    def enable_control(self, command, *, timeout_s: float = 1.0) -> None:
        deadline = time.monotonic() + timeout_s
        while True:
            self._send(COMMAND_ENABLE, command, phase=0)
            try:
                self._wait_for(
                    lambda state: state.control_enabled,
                    0.15,
                    "C++ bridge did not enable LowCmd",
                )
                return
            except TimeoutError:
                if time.monotonic() >= deadline:
                    raise

    def set_command(
        self, command, *, phase: int, blend_duration_s: float = 0.0
    ) -> None:
        self._send(
            COMMAND_SET,
            command,
            phase=phase,
            blend_duration_s=blend_duration_s,
        )

    def disable_policy_clock(self) -> None:
        with self._condition:
            self._policy_clock_enabled = False
            self._last_policy_tick_ms = None

    @property
    def stats(self) -> dict:
        state = self._latest
        return {
            "write_count": 0 if state is None else state.write_count,
            "deadline_misses": 0
            if state is None
            else state.writer_deadline_misses,
            "max_lateness_ms": 0.0
            if state is None
            else state.writer_max_lateness_ms,
            "rejected_nonforward": 0
            if state is None
            else state.rejected_nonforward,
            "crc_errors": 0 if state is None else state.crc_errors,
            "relative_source_age_ms": 0.0
            if state is None
            else state.relative_source_age_ms,
            "source_sequence_modulo": 0
            if state is None
            else state.source_sequence_modulo,
            "accepted_policy_states": self._accepted_policy_states,
            "stale_policy_rejections": self._stale_policy_rejections,
            "policy_wait_timeouts": self._policy_wait_timeouts,
            "command_timed_out": False
            if state is None
            else state.command_timed_out,
        }

    def close(self, *, force: bool = False) -> None:
        if self._closed:
            return
        try:
            if not force:
                self._send(COMMAND_DISABLE)
                self._send(COMMAND_SHUTDOWN)
        except Exception:
            pass
        self._closed = True
        with self._condition:
            self._condition.notify_all()
        try:
            self._state_socket.close()
        except Exception:
            pass
        try:
            self._command_socket.close()
        except Exception:
            pass
        try:
            self._process.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            self._process.terminate()
            try:
                self._process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=1.0)
        if (
            self._receiver.is_alive()
            and self._receiver is not threading.current_thread()
        ):
            self._receiver.join(timeout=0.5)
        if (
            self._heartbeat.is_alive()
            and self._heartbeat is not threading.current_thread()
        ):
            self._heartbeat.join(timeout=0.5)
        self._log_file.close()
