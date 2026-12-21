"""One formal run only. Isolated validation never supplies model parameters."""

import shutil
import subprocess
import sys
import time
import uuid

from holomotion.src.agent.controller import confirmed
from holomotion.src.agent.io import append, digest, lines, read, write
from holomotion.src.agent.run import ROLES, ROOT, execute, newrun


def prepare_resume(root, info):
    import torch

    if (root / "training_done.json").exists():
        raise ValueError("Run is complete")
    states = []
    for r in ROLES:
        path = root / r / "checkpoint_recovery.pt"
        state = torch.load(
            path, mmap=True, weights_only=False, map_location="cpu"
        )
        transfer = state["contact_transfer"]
        assert (
            transfer["experiment"] == info["experiment_id"]
            and state["replay"]["size"]
        )
        assert transfer["step"] == state["schedule"]["vector_steps"]
        assert transfer["memory_ref"] == digest(transfer["current"])
        assert transfer["random"].numel() > 0
        states.append(
            (transfer["step"], transfer["version"], transfer["memory_ref"])
        )
    if states[0] != states[1]:
        raise ValueError("Need a matched pair of checkpoints")
    step, v, policy = states[0]
    original = read(root / "run_initial.json")
    if original:
        if original["experiment_id"] != info["experiment_id"]:
            raise ValueError("Wrong initial run for recovery")
        info["config"] = original["config"]
    if v and confirmed(root, v)["active_digest"] != policy:
        raise ValueError("Ack disagrees with checkpoint")
    if info["mode"] != "mock":
        for m in lines(root / "agent_memory.jsonl"):
            if (
                m["kind"] == "decision"
                and m["version"] <= v
                and m["digest"]
                != digest(
                    read(root / "proposals" / f"{m['version']}.json")[
                        "decision"
                    ]
                )
            ):
                raise ValueError("Agent memory and policy disagree")
    archive = root / "resume_history" / str(time.time_ns())
    archive.mkdir(parents=True)

    def move(p):
        if p.exists():
            dst = archive / p.relative_to(root)
            dst.parent.mkdir(exist_ok=True, parents=True)
            p.rename(dst)

    for folder, cutoff in [
        ("acks", v),
        ("proposals", v),
        ("observations", step),
    ]:
        for p in (root / folder).glob("*.json"):
            if int(p.stem.split("_")[0]) > cutoff:
                move(p)
    for name in (
        "agent_memory",
        "agent_decisions",
        "solo_metrics",
        "co_metrics",
        "controller_events",
        "api_calls",
    ):
        p = root / (name + ".jsonl")
        if not p.exists():
            continue
        rows = lines(p)
        move(p)
        for row in rows:
            if row.get("version", 0) > v or row.get("step", 0) > step:
                continue
            if row.get("kind") == "feedback" and row["version"] >= v:
                continue
            append(p, row)
    for f in (
        "offline.request",
        "solo_offline.json",
        "co_offline.json",
        "pids.json",
        "exits.json",
        "run.json",
        "solo_done.json",
        "co_done.json",
        "controller_done.json",
    ):
        move(root / f)
    for r in ROLES:
        move(root / r)
    info.update(
        resumed_at=step,
        resume_folder=str(archive.relative_to(root)),
        rendezvous="exchange_" + uuid.uuid4().hex,
    )
    write(root / "run.json", info)
    append(
        root / "restarts.jsonl",
        dict(
            step=step,
            version=v,
            digest=policy,
            episodes="restart",
            time=time.time(),
        ),
    )
    return info


def probe(log):
    subprocess.run(
        [
            str(ROOT / ".venv-v11/bin/python"),
            str(ROOT / "scripts/check_llm_connection.py"),
            "--log",
            str(log),
        ],
        check=True,
        cwd=ROOT,
    )
    return lines(log)[-1]["model"]


def export_results(root):
    # The supervisor may have cached a different revision of the analysis
    # modules several hours earlier. Load all report modules together.
    subprocess.run(
        [
            sys.executable,
            "-m",
            "holomotion.src.agent.run",
            "export",
            "--output",
            str(root.resolve()),
        ],
        cwd=ROOT,
        check=True,
    )


def run(root, action):
    from holomotion.src.agent.report import evaluate, verify

    validation = (
        root.with_name(root.name + "_precheck")
        if action != "precheck"
        else root
    )
    if action == "resume":
        info = read(root / "run.json")
        if info["mode"] != "mock":
            probe(root / "connectivity.jsonl")
        prepare_resume(root, info)
        execute(root, info, "resume")
        if info["mode"] != "formal":
            return verify(root)
    else:
        if root.exists():
            raise FileExistsError(root)
        if action in ("precheck", "run"):
            if validation.exists():
                raise FileExistsError(validation)
            info = newrun(validation, "precheck")
            probe(validation / "connectivity.jsonl")
            execute(validation, info, "fresh")
            verify(validation)
            if action == "precheck":
                return
        passed = read(validation / "validation.json")
        if (
            not passed
            or passed.get("mode") != "precheck"
            or not passed.get("closed_loop")
        ):
            raise RuntimeError("Real precheck required")
        if (
            shutil.disk_usage(root.parent).free < 20 * 2**30
            or shutil.disk_usage("/dev/shm").free < 15 * 2**30
        ):
            raise RuntimeError("Insufficient replay staging space")
        if passed["model"] != probe(validation / "connectivity.jsonl"):
            raise RuntimeError("Qwen model changed")
        info = newrun(root, "formal")
        write(
            root / "validation_source.json",
            dict(folder=validation.name, result=passed),
        )
        execute(root, info, "fresh")
    verify(root)
    evaluate(root)
    export_results(root)
