"""Controller owns proposals. It never joins the training process group."""

import asyncio
import os
import sys
import time
from pathlib import Path

from holomotion.src.agent.io import append, digest, lines, read, write
from holomotion.src.agent.policy import PHASES, Decision, validate

ROLES = ("solo", "co")


def review_alerts(obs, memory, active, old):
    """Alerts can request a review but never set parameters."""
    previous = memory.records[active]["observation_summary"]
    alerts = []
    for role, snapshot in obs.items():
        p = snapshot["physical"]
        prior = previous[role]
        for phase, values in p["phases"].items():
            before = prior["phases"][phase]
            if (
                min(values["entered"], before["entered"]) >= 100
                and before["pass_rate"] - values["pass_rate"] > 0.15
            ):
                alerts.append(f"{role} {phase} physical conditional pass drop")
        ref = prior["world"].get("24", {})
        now = (
            snapshot["world"]
            .get("horizons", {})
            .get("24", {})
            .get("overall", {})
        )
        if (
            min(ref.get("n", 0), now.get("n", 0)) >= 64
            and now["box_cm"] > 2 * ref["box_cm"] + 1
        ):
            alerts.append(f"{role} 24-step replay prediction error spike")
    if old["rules"] and not any(
        x["active"] > 0
        for x in memory.feedback(obs)["actual_activation"].values()
    ):
        alerts.append("All chosen rules had zero activation")
    return alerts


def pair(root, step):
    return {
        r: read(root / "observations" / f"{step:07d}_{r}.json") for r in ROLES
    }


def latest(root):
    folder = root / "observations"
    a, b = [
        {int(p.name[:7]) for p in folder.glob("*_" + r + ".json")}
        for r in ROLES
    ]
    return max(a & b, default=0)


def confirmed(root, version):
    a, b = [read(root / "acks" / f"{version}_{r}.json") for r in ROLES]
    if a is None or b is None:
        return
    if a != b or a["proposal_digest"] != digest(
        read(root / "proposals" / f"{version}.json")
    ):
        raise RuntimeError("Divergent proposal acknowledgment")
    return a


def mock(info, obs, step, version):
    assert info["mode"] == "mock"
    rules = []
    for r in ROLES:
        for gid, x in sorted(
            obs[r]["groups"].items(), key=lambda z: -z[1]["mass"]
        ):
            if x["sign"] == "positive" and x["lane"] == "shared_box":
                rules.append(
                    dict(
                        rule_id=r,
                        group_id=gid,
                        direction="solo_to_co"
                        if r == "solo"
                        else "co_to_solo",
                        target="shared_box",
                        skill="box_position",
                        frame_range=list(PHASES[x["phase"]]),
                        weight_multiplier=1.0,
                        accept_probability=1.0,
                        expected_effect="test",
                    )
                )
                break
    return Decision(
        decision_id="test_" + str(version),
        base_version=version,
        issued_at_step=step,
        review_after_steps=10,
        valid_for_steps=60,
        hypothesis="TEST ONLY",
        rules=rules if version % 2 == 0 else [],
        action="EXPLORE" if version % 2 == 0 else "DISABLE",
        metrics_to_watch=["loss"],
        decision_summary="mock",
        confidence=0.0,
        reflection="test",
    )


async def monitor(root, info, repo, client):
    cfg = info["config"]
    is_mock = info["mode"] == "mock"
    if not is_mock:
        from holomotion.src.agent.llm_client import ServiceError
        from holomotion.src.agent.memory import Memory
        from holomotion.src.agent.tools import Toolbox

        memory = Memory(root, repo, info, client.model)
    failures = 0
    seen = {x["version"] for x in lines(root / "agent_decisions.jsonl")}
    last = 0
    while True:
        await asyncio.sleep(cfg["controller_poll_seconds"])
        if (root / "offline.request").exists() or (
            root / "solo_offline.json"
        ).exists():
            return
        step = latest(root)
        if step == 0:
            continue
        if step == last and not (root / "training_done.json").exists():
            continue
        obs = pair(root, step)
        state = obs["solo"]["control"]
        if state != obs["co"]["control"]:
            raise RuntimeError("Trainer versions out of sync")
        v = state["version"]
        wait = False
        for i in range(1, v + 1):
            if i in seen:
                continue
            ack = confirmed(root, i)
            if not ack:
                wait = True
                break
            proposal = read(root / "proposals" / f"{i}.json")
            rec = dict(**proposal, version=i, ack=ack)
            if not is_mock and ack["accepted"]:
                memory.open(rec)
            append(root / "agent_decisions.jsonl", rec)
            print("ACK", i, ack["step"], ack["accepted"], flush=True)
            seen.add(i)
        if wait:
            continue
        last = step
        if step >= info["steps"] or (root / "training_done.json").exists():
            if not is_mock:
                memory.finish(obs)
            write(
                root / "controller_done.json",
                dict(step=step, mode=info["mode"], acks=len(seen)),
            )
            return
        if not all(x["actor_updates"] for x in obs.values()):
            continue
        if (root / "proposals" / f"{v + 1}.json").is_file():
            continue
        active = state["active_version"]
        old = read(root / "proposals" / f"{active}.json", {}).get("decision")
        due = state["effective_at"] + old["review_after_steps"] if old else 0
        alerts = []
        if step < due and active == v:
            if (
                is_mock
                or step - state["effective_at"]
                < 2 * cfg["statistics_interval"]
            ):
                continue
            alerts = review_alerts(obs, memory, active, old)
            if not alerts:
                continue
        if (step // 17 + 1) * 17 > info["steps"]:
            continue
        groups = obs["solo"]["groups"] | obs["co"]["groups"]
        if not groups:
            continue
        if is_mock:
            d = mock(info, obs, step, v)
            model = "MOCK_TEST_ONLY"
            feedback = None
        else:
            feedback = memory.feedback(obs)
            toolbox = Toolbox(memory, obs, old, feedback)
            toolbox.alerts = alerts
            model = client.model
            try:
                d = await client.decide(toolbox)
                failures = 0
            except ServiceError as ex:
                failures += 1
                append(
                    root / "controller_events.jsonl",
                    dict(step=step, event=str(ex), consecutive=failures),
                )
                print("Agent request failed", step, str(ex), flush=True)
                if failures < 3:
                    await asyncio.sleep(3)
                    last = 0
                continue
        current = latest(root)
        if current >= info["steps"]:
            continue
        if (
            current - step + 17 > cfg["max_response_age"]
            or read(root / "solo_status.json")["control"]["version"] != v
        ):
            append(
                root / "controller_events.jsonl",
                dict(event="stale", step=step, current=current),
            )
            continue
        validate(d, v, step, cfg)
        out = dict(
            experiment_id=info["experiment_id"],
            mode=info["mode"],
            model_id=model,
            step=step,
            published=time.time(),
            decision=d.model_dump(),
            feedback=feedback,
            alerts=alerts,
        )
        path = root / "proposals" / f"{v + 1}.json"
        if path.exists():
            raise RuntimeError("Non-unique proposal")
        write(path, out)
        print(
            "PROPOSAL",
            step,
            current,
            v + 1,
            d.action,
            len(d.rules),
            flush=True,
        )


def controller_config(root, info):
    """Keep trainer digests stable when CPU limits change."""
    events = lines(root / "controller_limits.jsonl")
    if not events:
        return info
    limits = events[-1]["after"]
    updated = dict(info["config"])
    for field, bound in (
        ("max_tool_calls", 32),
        ("max_rounds", 12),
        ("max_context_chars", 96000),
    ):
        value = limits[field]
        if type(value) is not int or not 0 < value <= bound:
            raise ValueError("Invalid CPU tool budget")
        updated[field] = value
    return info | {"config": updated}


async def main(root):
    repo = Path(os.environ["V11_REPO"])
    info = controller_config(root, read(root / "run.json"))
    client = None
    if info["mode"] != "mock":
        from holomotion.src.agent.llm_client import Client

        client = Client(repo, root / "api_calls.jsonl")
    try:
        await monitor(root, info, repo, client)
    finally:
        if client:
            await client.close()


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
