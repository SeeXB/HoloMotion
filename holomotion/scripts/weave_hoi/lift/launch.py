"""Two isolated Isaac Lab workers with explicit phase completion checks."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

from holomotion.scripts.weave_hoi.lift.gate import require_both

PACKAGE = "holomotion.scripts.weave_hoi.lift"
DEVICES = {"solo": "cuda:1", "co": "cuda:0"}


def workers(run, mode, group, *extra):
    job = uuid4().hex[:10]
    logs = run / "logs"
    logs.mkdir(exist_ok=True)
    children = {}
    completed = {}
    print("START", job, mode, group, flush=True)
    try:
        for task, device in DEVICES.items():
            command = [
                sys.executable,
                "-u",
                "-m",
                PACKAGE,
                mode,
                "--run",
                str(run),
                "--task",
                task,
                "--device",
                device,
                "--group",
                group,
                "--rendezvous",
                str(logs / job),
                *extra,
            ]
            path = logs / f"{job}_{mode}_{group}_{task}.log"
            with path.open("xb") as log:
                child = subprocess.Popen(
                    command, stdout=log, stderr=subprocess.STDOUT
                )
            children[child] = (task, path)
            print(child.pid, path, flush=True)
        while children:
            for child, (task, path) in list(children.items()):
                complete = f"FINISHED {mode} {group} {task}"
                # Bound Kit teardown after all artifacts have been flushed.
                # A Python exception must never be mistaken for completion.
                with path.open("rb") as log:
                    log.seek(max(0, path.stat().st_size - 8192))
                    text = log.read().decode(errors="replace")
                if "WORKER_FAILED" in text:
                    raise RuntimeError(text[-1600:])
                if child.poll() is None:
                    if complete in text:
                        completed.setdefault(child, monotonic())
                        if monotonic() - completed[child] > 20:
                            child.terminate()
                            try:
                                child.wait(10)
                            except subprocess.TimeoutExpired:
                                child.kill()
                                child.wait()
                            print(
                                "Kit teardown timed out after",
                                complete,
                                flush=True,
                            )
                            del children[child]
                    continue
                if child.returncode or complete not in text:
                    print(text[-1800:], flush=True)
                    raise RuntimeError(
                        f"{path} failed or missing completion marker"
                    )
                del children[child]
            if children:
                sleep(2)
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(20)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
    print("COMPLETE", job, mode, group, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--phase",
        choices=[
            "prepare",
            "smoke",
            "all",
            "production",
            "joint",
            "independent",
            "eval",
        ],
        default="all",
    )
    args = parser.parse_args()
    os.environ.update(
        GLOO_SOCKET_IFNAME="lo",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
    )
    run = args.run
    if args.phase == "prepare":
        run.mkdir(parents=True, exist_ok=True)
        if any((run / task).exists() for task in DEVICES):
            raise FileExistsError("Prepare needs a fresh data directory")
        workers(run, "collect", "independent")
        workers(run, "fit", "independent", "--steps", "5000")
        workers(run, "augment", "independent")
        workers(run, "fit", "independent", "--refine", "--steps", "3500")
        workers(run, "extend", "independent")
        workers(
            run,
            "fit",
            "independent",
            "--refine",
            "--extended",
            "--steps",
            "6000",
        )
        workers(run, "qualify", "independent")
    if args.phase != "eval":
        require_both(run)
    if args.phase in ("all", "smoke"):
        # CUDA graphs and replay storage are scoped to a single worker.
        for arm in ("joint", "independent"):
            workers(run, "smoke", arm)
    for group in ("joint", "independent"):
        if args.phase in ("all", "production", group):
            workers(run, "train", group)
    if args.phase in ("all", "production", "eval"):
        for group in ("joint", "independent"):
            workers(run, "eval", group)
        from holomotion.scripts.weave_hoi.lift.report import report

        report(run)


if __name__ == "__main__":
    main()
