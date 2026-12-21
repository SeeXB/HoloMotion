"""Audit decisions against both acknowledgments, not just model responses."""

from holomotion.src.agent.controller import ROLES, confirmed, latest
from holomotion.src.agent.io import encoded, lines, read, write


def status(root):
    info = read(root / "run.json", {})
    out = dict(
        mode=info.get("mode"),
        target=info.get("steps"),
        done=read(root / "training_done.json"),
        pids=read(root / "pids.json"),
    )
    for r in ROLES:
        m = read(root / (r + "_status.json"), {})
        out[r] = {
            k: m.get(k)
            for k in (
                "step",
                "world_updates",
                "actor_updates",
                "control",
                "elapsed_s",
                "env_fps",
                "gpu_reserved_mib",
            )
        }
        if m:
            out[r]["physical"] = m["physical"]["overall"]
    calls = lines(root / "api_calls.jsonl")
    out.update(
        calls=len(calls),
        errors=sum("error" in x for x in calls),
        mean_latency_s=sum(x["latency_s"] for x in calls) / max(1, len(calls)),
        latest_event=lines(root / "controller_events.jsonl")[-1:] or None,
    )
    print(encoded(out))
    return out


def verify(root):
    info = read(root / "run.json")
    mock = info["mode"] == "mock"
    rows = lines(root / "agent_decisions.jsonl")
    calls = lines(root / "api_calls.jsonl")
    decisions = [x for x in rows if x["ack"]["accepted"]]
    assert (
        latest(root) == info["steps"]
        and read(root / "training_done.json")
        and read(root / "controller_done.json")
    )
    assert len(decisions) >= 2 and all(
        confirmed(root, x["version"]) == x["ack"] for x in rows
    )
    assert all(
        x["ack"]["step"] % 17 == 0 and x["mode"] == info["mode"]
        for x in decisions
    )
    all_stats = [
        s
        for r in ROLES
        for m in lines(root / (r + "_metrics.jsonl"))
        for s in m["transfer"]
    ]
    activations = [
        s
        for s in all_stats
        if s["active"] > 0 and s["loss_sum"] > 0 and s["feature_slope_sum"] > 0
    ]
    assert activations, "No active transfer penalty"
    if mock:
        assert not calls and all(
            x["model_id"] == "MOCK_TEST_ONLY" for x in decisions
        )
    else:
        assert all(
            any(
                c.get("decision") == x["decision"]
                and c["schema"] == "ok"
                and c["model"] == x["model_id"]
                for c in calls
            )
            for x in decisions
        )
        if info["mode"] == "precheck":
            assert any(
                t["ok"]
                and t["name"].startswith(
                    ("get_", "compare_", "list_", "inspect_", "evaluate_")
                )
                for c in calls
                for t in c.get("tools", [])
            )
        assert any(
            x["feedback"]
            and any(
                v["loss_sum"] > 0
                for v in x["feedback"]["actual_activation"].values()
            )
            for x in decisions
        )
        effects = [
            x
            for x in lines(root / "agent_memory.jsonl")
            if x["kind"] == "feedback"
        ]
        assert len(effects) == len(decisions)
    summary = dict(
        closed_loop=not mock,
        mode=info["mode"],
        model=decisions[0]["model_id"],
        calls=len(calls),
        decisions=len(decisions),
        steps=[x["ack"]["step"] for x in decisions],
        coverage=sum(x["active"] for x in activations),
        loss=sum(x["loss_sum"] for x in activations),
        directions=sorted({x["rule"]["direction"] for x in activations}),
    )
    write(root / "validation.json", summary)
    print("VALIDATED", encoded(summary))
    return summary


def evaluate(root):
    from holomotion.src.agent.cold import dispatch

    return dispatch(root)


def export(root):
    from holomotion.src.agent.export import render

    return render(root)
