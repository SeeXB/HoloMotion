"""Supervise both native trainers and the asynchronous controller."""

import argparse
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

from holomotion.src.agent.backbone import ROOT, assemble
from holomotion.src.agent.io import append, config, digest, read, write

ROLES = ("solo", "co")


def isolated(engine):
    e = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LLM_", "QWEN_", "DASHSCOPE_", "OPENAI_"))
    }
    e.update(
        PYTHONPATH=str(engine) + os.pathsep + str(ROOT),
        WEAVE_ROOT=str(ROOT / "data/weave"),
        TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER="0",
    )
    return e


def newrun(root, mode):
    root.mkdir(exist_ok=False, parents=True)
    cfg = config()
    if mode != "formal":
        cfg.update(
            statistics_interval=10,
            initial_review_interval=20,
            review_min=10,
            review_max=50,
            max_offline_steps=136,
            max_response_age=68,
        )
    manifest = assemble(root / "engine")
    info = dict(
        experiment_id=root.name + "-" + uuid.uuid4().hex[:10],
        mode=mode,
        steps={"formal": 10000, "mock": 103, "precheck": 205}[mode],
        config=cfg,
        rendezvous="exchange_" + uuid.uuid4().hex,
        archive_digest=digest(manifest),
        created=time.time(),
    )
    write(root / "run.json", info)
    return info


def worker(root, name, action):
    engine = root / "engine"
    env = isolated(engine)
    cache = ROOT / ".v11-local" / "compiler" / name
    env["TORCHINDUCTOR_CACHE_DIR"] = str(cache / "inductor")
    env["TRITON_CACHE_DIR"] = str(cache / "triton")
    cmd = [
        "taskset",
        "-c",
        "24-31" if name == "solo" else "16-23",
        sys.executable,
        "-X",
        "faulthandler",
        "-u",
        "-m",
        "holomotion.src.agent.worker",
        str(root),
        name,
        action,
    ]
    if action == "preflight":
        return subprocess.run(cmd, cwd=engine, env=env, check=True)
    with (root / (name + ".log")).open("ab") as stream:
        return subprocess.Popen(
            cmd,
            cwd=engine,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def controller(root):
    env = dict(
        os.environ,
        V11_REPO=str(ROOT),
        CUDA_VISIBLE_DEVICES="",
        PYTHONPATH=str(root / "engine") + os.pathsep + str(ROOT),
    )
    entry = ["-m", "holomotion.src.agent.controller"]
    if (root / "controller_limits.jsonl").exists():
        # The initial isolated trainer remains byte-identical on resume.
        entry = [str(ROOT / "holomotion/src/agent/controller.py")]
    with (root / "controller.log").open("ab") as out:
        return subprocess.Popen(
            [
                str(ROOT / ".venv-v11/bin/python"),
                "-u",
                *entry,
                str(root),
            ],
            cwd=root / "engine",
            env=env,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def telemetry(root):
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,utilization.gpu,power.draw,pcie.link.gen.current,pcie.link.width.current",
                "--format=csv,noheader,nounits",
            ],
            timeout=4,
            capture_output=True,
            text=True,
            check=True,
        )
        for row in proc.stdout.strip().splitlines():
            gpu, mib, load, power, gen, width = (
                x.strip() for x in row.split(",")
            )
            role = "solo" if gpu == "0" else "co"
            q = read(root / (role + "_status.json"), {})
            append(
                root / "resources.jsonl",
                dict(
                    epoch=time.time(),
                    role=role,
                    step=q.get("step"),
                    gpu=gpu,
                    mib=mib,
                    utilization=load,
                    watts=power,
                    pcie_gen=gen,
                    lanes=width,
                ),
            )
    except (OSError, subprocess.SubprocessError, ValueError):
        append(
            root / "resources.jsonl",
            dict(epoch=time.time(), error="gpu query unavailable"),
        )


def execute(root, info, action):
    procs = {}

    def stop(*args):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        for name in ROLES:
            procs[name] = worker(root, name, action)
        procs["controller"] = controller(root)
        write(root / "pids.json", {k: p.pid for k, p in procs.items()})
        print(
            "V11",
            root,
            info["mode"],
            {k: p.pid for k, p in procs.items()},
            flush=True,
        )
        restarted = 0
        next_monitor = 0.0
        while True:
            if time.monotonic() >= next_monitor:
                telemetry(root)
                next_monitor = time.monotonic() + 60
            codes = {k: v.poll() for k, v in procs.items()}
            if any(
                codes[k] is not None
                and (codes[k] != 0 or not (root / f"{k}_done.json").exists())
                for k in ROLES
            ):
                if any((root / f"{k}_offline.json").exists() for k in ROLES):
                    for k in ROLES:
                        procs[k].wait(timeout=300)
                raise RuntimeError(
                    f"Trainer failure {codes}. See {root}/*.log"
                )
            if all(codes[k] == 0 for k in ROLES):
                if not all(
                    read(root / f"{k}_done.json", {}).get("step")
                    == info["steps"]
                    for k in ROLES
                ):
                    raise RuntimeError("Incomplete trainer")
                write(root / "training_done.json", dict(finished=time.time()))
                if procs["controller"].wait(timeout=300) != 0:
                    raise RuntimeError("Controller failed")
                break
            if (
                codes["controller"] is not None
                and not (root / "controller_done.json").exists()
                and not (root / "offline.request").exists()
            ):
                if restarted < 2:
                    procs["controller"] = controller(root)
                    restarted += 1
                    write(
                        root / "pids.json",
                        {k: p.pid for k, p in procs.items()},
                    )
                else:
                    write(
                        root / "offline.request", {"reason": "controller_exit"}
                    )
            time.sleep(1)
    finally:
        for p in procs.values():
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for p in procs.values():
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        write(root / "exits.json", {k: v.returncode for k, v in procs.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=[
            "preflight",
            "mock",
            "precheck",
            "formal",
            "resume",
            "status",
            "export",
            "evaluate",
            "run",
        ],
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs/hoi/v11_agent_030"
    )
    args = parser.parse_args()
    root = args.output.resolve()
    if args.action == "status":
        from holomotion.src.agent.report import status

        return status(root)
    if args.action in ("export", "evaluate"):
        from holomotion.src.agent.report import evaluate, export

        if args.action == "evaluate":
            evaluate(root)
        return export(root)
    if args.action == "preflight":
        newrun(root, "formal")
        for name in ROLES:
            worker(root, name, "preflight")
        return
    if args.action == "mock":
        info = newrun(root, "mock")
        execute(root, info, "fresh")
        from holomotion.src.agent.report import verify

        return verify(root)
    from holomotion.src.agent.orchestrate import run

    run(root, args.action)


if __name__ == "__main__":
    main()
