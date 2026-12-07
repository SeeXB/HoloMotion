"""Launch registered R1 motions through one shared deployment workflow."""

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Task:
    name: str
    bundle: Path
    replay: Path
    authorization: Path | None
    preflight_output: Path


def project_path(root, value):
    return (root / value).resolve()


def load_registry(path):
    registry = json.loads(path.read_text())
    tasks = registry.get("tasks")
    if registry.get("schema") != "r1_tasks_v1" or not isinstance(tasks, dict):
        raise ValueError("Expected an r1_tasks_v1 task registry")
    if registry.get("default_task") not in tasks:
        raise ValueError("The default task is missing from the registry")
    for name, entry in tasks.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise ValueError(f"Invalid task identifier: {name}")
        if not isinstance(entry, dict) or not all(
            isinstance(entry.get(key), str) and entry[key]
            for key in ("bundle", "reference_clip")
        ):
            raise ValueError(f"Task {name} needs bundle and reference_clip")
    return registry


def resolve_task(
    root,
    registry,
    name=None,
    *,
    bundle=None,
    replay=None,
    authorization=None,
    environment=None,
):
    environment = os.environ if environment is None else environment
    name = registry["default_task"] if name is None else name
    if name not in registry["tasks"]:
        raise ValueError(f"Unknown task {name}; use --list to see tasks")
    entry = registry["tasks"][name]
    chosen_bundle = project_path(
        root,
        bundle
        or environment.get(entry.get("bundle_env", ""))
        or entry["bundle"],
    )
    # Known rollback bundles retain their own replay and output settings.
    settings = (
        entry
        if chosen_bundle == project_path(root, entry["bundle"])
        else next(
            (
                item
                for item in registry["tasks"].values()
                if project_path(root, item["bundle"]) == chosen_bundle
            ),
            {},
        )
    )
    meta = json.loads((chosen_bundle / "manifest.json").read_text())
    if (
        meta.get("robot") != "r1"
        or meta.get("reference_clip") != entry["reference_clip"]
    ):
        raise ValueError(f"Bundle robot/reference does not match task {name}")
    chosen_replay = (
        replay
        or environment.get(entry.get("replay_env", ""))
        or settings.get("replay")
    )
    auth = authorization or settings.get("experimental_authorization")
    return Task(
        name=name,
        bundle=chosen_bundle,
        replay=(
            project_path(root, chosen_replay)
            if chosen_replay
            else chosen_bundle / "preflight_replay.npz"
        ),
        authorization=project_path(root, auth) if auth else None,
        preflight_output=project_path(
            root,
            settings.get(
                "preflight_output",
                (
                    f"not_for_commit/r1_deploy/validation/{name}_preflight_latest.json"
                ),
            ),
        ),
    )


def existing_robot_runtimes(proc_root=Path("/proc")):
    names = {
        "r1_realtime_bridge",
        "r1_mode_rpc",
        "run_policy.py",
        "run_policy",
        "holomotion.src.deployment.supermimic_r1",
    }
    found = []
    for process in proc_root.iterdir():
        if not process.name.isdigit():
            continue
        try:
            argv = (process / "cmdline").read_bytes().split(b"\0")
        except (OSError, PermissionError):
            continue
        if any(
            Path(arg.decode(errors="replace")).name in names
            for arg in argv
            if arg
        ):
            found.append(process.name)
    return found


def launch(root, task, *, run=False, interface="eth10"):
    validation = root / "not_for_commit/r1_deploy/validation"
    binaries = root / "not_for_commit/r1_deploy/bin"
    validation.mkdir(parents=True, exist_ok=True)
    # Keep the existing lock name so already-running legacy launchers conflict.
    with (validation / "003.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                "Another R1 launcher is already running"
            ) from error
        common = ["--bundle", str(task.bundle)]
        if task.authorization is not None:
            common += ["--experimental-authorization", str(task.authorization)]
        helpers = [
            "--bridge",
            str(binaries / "r1_realtime_bridge"),
            "--mode-rpc",
            str(binaries / "r1_mode_rpc"),
        ]
        print(f"R1 task {task.name}: {task.bundle}", flush=True)
        checked = subprocess.run(
            [
                sys.executable,
                "-m",
                "holomotion.src.deployment.r1_preflight",
                *common,
                "--replay",
                str(task.replay),
                *helpers,
                "--repeats",
                "1",
                "--output",
                str(task.preflight_output),
            ],
            cwd=root,
            check=False,
        )
        if checked.returncode:
            return checked.returncode
        if not run:
            print(
                f"{task.name}: no-action checks passed; "
                "no robot mode or control publisher was started.",
                flush=True,
            )
            return 0
        if not (Path("/sys/class/net") / interface).is_dir():
            raise RuntimeError(f"Missing interface: {interface}")
        active = existing_robot_runtimes()
        if active:
            raise RuntimeError(f"Existing robot runtime detected: {active}")
        print(
            "Official Stance -> release/press/release A -> full trajectory. "
            "B / Select / L1+R1: damping and stop.",
            flush=True,
        )
        # Python opens descriptors non-inheritable. Preserve the shared lock
        # through exec for the entire controller lifetime, as the shell did.
        os.set_inheritable(lock.fileno(), True)
        os.execv(
            sys.executable,
            [
                sys.executable,
                "-m",
                "holomotion.src.deployment.supermimic_r1",
                *common,
                "--enable-robot",
                "--interface",
                interface,
                *helpers,
            ],
        )


def main():
    root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--list", action="store_true")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            os.environ.get(
                "R1_TASK_CONFIG",
                str(root / "holomotion/scripts/deployment/r1_tasks.json"),
            )
        ),
    )
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--experimental-authorization", type=Path)
    parser.add_argument(
        "--interface", default=os.environ.get("R1_INTERFACE", "eth10")
    )
    args = parser.parse_args()
    try:
        registry = load_registry(args.config)
        if args.list:
            for name, entry in registry["tasks"].items():
                default = (
                    " (default)" if name == registry["default_task"] else ""
                )
                print(
                    f"{name}{default}\t{entry['reference_clip']}\t{entry['bundle']}"
                )
            return
        task = resolve_task(
            root,
            registry,
            args.task,
            bundle=args.bundle,
            replay=args.replay,
            authorization=args.experimental_authorization,
        )
        result = launch(root, task, run=args.run, interface=args.interface)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    raise SystemExit(result)


if __name__ == "__main__":
    main()
