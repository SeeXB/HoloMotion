"""Complete R1 actor replay and C++ synthetic checks; never initialize DDS."""

import argparse
import hashlib
import importlib.abc
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from holomotion.src.deployment.r1_cpp_hardware import hardware_type
from holomotion.src.deployment.r1_experiment import qualification
from holomotion.src.deployment.r1_hardware_config import (
    R1_DOF_NAMES,
    R1_LOWER_LIMITS,
    R1_TRAINING_KD,
    R1_TRAINING_KP,
    R1_UPPER_LIMITS,
)
from holomotion.src.deployment.supermimic_r1 import OfflineActor


class NoPythonSDK(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {
            "unitree_sdk2py",
            "holosoma_inference",
            "holosoma",
        }:
            raise RuntimeError(
                "Standalone deployment imported an external SDK/package"
            )
        return None


def reset_actor(actor):
    actor.frame = 0
    actor.previous[:] = 0
    actor.history = None


def synthetic_checks(bridge):
    """Loopback IPC, fake motor states and fake remote buttons only."""
    sys.meta_path.insert(0, NoPythonSDK())
    from holomotion.src.deployment.r1_bridge_client import (
        R1RealtimeBridgeClient,
    )
    from holomotion.src.deployment.r1_hardware_config import (
        R1_EFFORT_LIMITS,
        R1_LOWER_LIMITS,
        R1_TRAINING_KD,
        R1_UPPER_LIMITS,
        R1HardwareConfig,
    )

    # Import and resolve the actual adapter, without constructing hardware.
    hardware_type(Path("unused-no-rpc"))
    results = {}
    for cause in ("policy_timeout", "B", "Select", "L1+R1", "projection"):
        client = R1RealtimeBridgeClient(
            bridge,
            interface="lo",
            domain_id=0,
            joint_slots=R1HardwareConfig().joint2motor,
            self_test=True,
        )
        try:
            state = client.latest_state(0.1)
            q = state.q.copy()
            kp = np.ones(26) * 20
            kd = np.asarray(R1_TRAINING_KD)
            lower, upper = (
                np.asarray(R1_LOWER_LIMITS),
                np.asarray(R1_UPPER_LIMITS),
            )
            effort = np.asarray(R1_EFFORT_LIMITS)
            if cause == "projection":
                q = upper + 0.5  # Valid virtual target outside physical range.
            command = (
                q,
                np.zeros(26),
                np.zeros(26),
                kp,
                kd,
                lower,
                upper,
                effort,
                1.0,
            )
            client.prepare_lowcmd()
            client.enable_control(command)
            client.set_command(command, phase=1)
            time.sleep(0.04)
            live = client.latest_state(0.1)
            if not live.control_enabled or live.command_timed_out:
                raise RuntimeError(
                    "Synthetic bridge did not accept valid command"
                )
            if cause == "projection":
                if np.any(live.cmd_q < lower - 1e-6) or np.any(
                    live.cmd_q > upper + 1e-6
                ):
                    raise RuntimeError(
                        "C++ transmitted q exceeds joint bounds"
                    )
                if np.any(abs(live.expected_torque) > effort + 1e-4):
                    raise RuntimeError(
                        "C++ transmitted net torque exceeds effort bounds"
                    )
                # Reconstruct PD torque using the current synthetic state.
                actual = (
                    live.cmd_tau
                    + live.cmd_kp * (live.cmd_q - live.q)
                    - live.cmd_kd * live.dq
                )
                wanted = np.clip(
                    kp * (q - live.q) - kd * live.dq, -effort, effort
                )
                if not np.allclose(actual, wanted, atol=0.02):
                    raise RuntimeError(
                        "Bounded C++ command changes trained PD torque"
                    )
            else:
                if cause != "policy_timeout":
                    client._send(
                        7, phase={"B": 512, "Select": 8, "L1+R1": 3}[cause]
                    )
                time.sleep(0.28 if cause == "policy_timeout" else 0.04)
                stopped = client.latest_state(0.1)
                if not stopped.command_timed_out or np.any(
                    stopped.cmd_kp != 0
                ):
                    raise RuntimeError(f"C++ {cause} did not enter damping")
                client._send(7, phase=0)
                client.set_command(command, phase=1)
                time.sleep(0.04)
                if np.any(client.latest_state(0.1).cmd_kp != 0):
                    raise RuntimeError(
                        "A stopped bridge resumed without restart"
                    )
            results[cause] = "passed"
        finally:
            client.close()
    return results


def validate(bundle, replay, repeats, *, experimental_authorization=None):
    import onnxruntime as ort

    started = time.perf_counter()
    actor = OfflineActor(bundle)
    construction_ms = (time.perf_counter() - started) * 1000
    cfg = actor.config
    if tuple(cfg["joint_names"]) != R1_DOF_NAMES:
        raise ValueError("Hardware joint order differs from actor")
    for key, values in (
        ("kp", R1_TRAINING_KP),
        ("kd", R1_TRAINING_KD),
        ("joint_lower", R1_LOWER_LIMITS),
        ("joint_upper", R1_UPPER_LIMITS),
    ):
        np.testing.assert_allclose(cfg[key], values, atol=5e-6)
    qualification_status = qualification(
        bundle, cfg, experimental_authorization
    )
    if cfg.get("numerical_precision_passed") is False:
        raise ValueError("Numerical precision gate failed")
    if (
        cfg.get("startup", {}).get("reference_start")
        != "grounded_official_stance"
    ):
        raise ValueError("Missing official grounded-Stance prefix")
    with np.load(replay, allow_pickle=False) as data:
        states, expected = data["states"].copy(), data["targets"].copy()
        if str(data["model_sha256"]) != cfg["files"]["policy.onnx"]:
            raise ValueError("Replay model hash differs")
        if "reference_sha256" in data and (
            str(data["reference_sha256"]) != cfg["files"]["reference.npz"]
        ):
            raise ValueError("Replay reference hash differs")
        if (
            cfg.get("reference_clip")
            and "reference_clip" in data
            and (str(data["reference_clip"]) != cfg["reference_clip"])
        ):
            raise ValueError("Replay reference clip differs")
        source = (
            cfg["replay_validation"]
            if qualification_status["experimental"]
            else cfg["simulation_evaluation"]
        )
        if str(data["rollout_sha256"]) != source["rollout_sha256"]:
            raise ValueError("Replay rollout hash differs")
    if states.shape != (len(actor.goals), 65) or expected.shape != (
        len(states),
        26,
    ):
        raise ValueError("Replay must cover every reference frame")
    outputs = np.asarray([actor.step(state) for state in states])
    error = float(np.max(abs(outputs - expected)))
    if error > 2e-4:
        raise ValueError(
            f"Cross-runtime PD-target error {error:.6g} rad > 2e-4"
        )
    timings = []
    for _ in range(repeats):
        reset_actor(actor)
        for state in states:
            started = time.perf_counter()
            actor.step(state)
            timings.append((time.perf_counter() - started) * 1000)
    p50, p95, p99 = np.percentile(timings, [50, 95, 99])
    return dict(
        passed=True,
        hardware_initialized=False,
        dds_initialized=False,
        motors_started=False,
        real_robot_validated=False,
        qualification=qualification_status,
        model_sha256=cfg["files"]["policy.onnx"],
        replay_sha256=hashlib.sha256(replay.read_bytes()).hexdigest(),
        ort_version=ort.__version__,
        providers=actor.session.get_providers(),
        ort_threads=int(os.environ.get("HOLOMOTION_ORT_THREADS", "0")),
        machine=platform.machine(),
        python=platform.python_version(),
        numpy=np.__version__,
        system_load=list(os.getloadavg()),
        frames=len(states),
        warmup_steps=len(states),
        construction_ms=construction_ms,
        max_target_error_rad=error,
        timing_boundary=(
            "OfflineActor.step: observation, history, ORT, PD targets; no DDS"
        ),
        timing=dict(
            samples=len(timings),
            mean_ms=float(np.mean(timings)),
            p50_ms=float(p50),
            p95_ms=float(p95),
            p99_ms=float(p99),
            max_ms=max(timings),
            deadline_ms=20,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--bridge", type=Path, required=True)
    parser.add_argument("--mode-rpc", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--experimental-authorization", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    report = validate(
        args.bundle,
        args.replay,
        args.repeats,
        experimental_authorization=args.experimental_authorization,
    )
    result = subprocess.run(
        [str(args.mode_rpc), "--self-test"],
        check=True,
        capture_output=True,
        text=True,
    )
    if json.loads(result.stdout).get("hardware_initialized") is not False:
        raise RuntimeError("Mode helper no-action check failed")
    report["cpp_synthetic_checks"] = synthetic_checks(args.bridge)
    report["passed"] = (
        report["timing"]["p99_ms"] < 20 and report["timing"]["max_ms"] < 20
    )
    value = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(value + "\n")
    print(value)
    if not report["passed"]:
        raise SystemExit(
            "Actor exceeded the 20 ms deadline; no robot action was sent"
        )


if __name__ == "__main__":
    main()
