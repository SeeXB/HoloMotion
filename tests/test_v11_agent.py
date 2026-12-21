"""Test the offline tool protocol and memory."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from holomotion.src.agent.controller import confirmed
from holomotion.src.agent.io import config, encoded, lines, write
from holomotion.src.agent.llm_client import Client, ServiceError
from holomotion.src.agent.memory import Memory
from holomotion.src.agent.tools import Toolbox

GROUP = "co:physx:natural_execution:hold:co_B.left:positive"


def fake_pair(step, version):
    obs = {}
    for role in ("solo", "co"):
        phase = dict(
            samples=300,
            failures=12,
            entered=6,
            pass_rate=step / 2000,
            lag_cm=3.0,
            contact=0.73,
            slip_mm=0.1,
            box_cm=5.0,
            rotation_deg=3.0,
        )
        groups = (
            {
                GROUP: dict(
                    donor=role,
                    lane="co_B.left",
                    sign="positive",
                    source="physx",
                    origin="natural_execution",
                    phase="hold",
                    frames=[230],
                    mass=5.0,
                    physical_mass=5.0,
                    peak_frame=230,
                    frame_coverage=0.1,
                    box_cm=1.0,
                    contact=0.9,
                    failure_frequency=0.0,
                )
            }
            if role == "co"
            else {}
        )
        obs[role] = dict(
            step=step,
            task=role,
            elapsed_s=1.0,
            remaining=9999,
            actor_updates=3,
            world_updates=10,
            env_fps=12.0,
            experience_through=step,
            actor_grad_norm=0.5,
            control=dict(version=version, active_version=version),
            groups=groups,
            world=dict(available=False),
            physical=dict(
                overall=phase,
                phases={"hold": phase},
                failure_phase="hold",
                completed_from_start_le120={},
                complete_ground_sr=None,
                ground_evaluation_n=0,
            ),
        )
    return obs


def plan():
    return dict(
        issued_at_step=500,
        base_version=0,
        decision_id="d0",
        action="EXPLORE",
        review_after_steps=100,
        valid_for_steps=250,
        hypothesis="test",
        metrics_to_watch=["lag"],
        decision_summary="supported",
        confidence=0.5,
        reflection="test only",
        rules=[
            dict(
                rule_id="left",
                direction="co_to_solo",
                group_id=GROUP,
                target="solo.left",
                skill="grip_radius",
                frame_range=[222, 231],
                accept_probability=0.8,
                weight_multiplier=1.0,
                expected_effect="less slip",
            )
        ],
    )


@pytest.fixture
def setup(tmp_path, monkeypatch):
    for key in (
        "LLM_API_KEY",
        "LLM_BASE_URL",
        "LLM_MODEL",
        "LLM_TOOL_MODE",
        "LLM_MAX_RETRIES",
        "LLM_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(key, raising=False)
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=local-sentinel-only\nOPENAI_BASE_URL=https://example.invalid/v1\nOPENAI_MODEL=test\nLLM_TIMEOUT_SECONDS=0.3\nLLM_MAX_RETRIES=0\n"
    )
    info = dict(experiment_id="unit", config=config(), mode="precheck")
    (tmp_path / "agent_memory.jsonl").write_text('{"kind":"historical"}\n')
    memory = Memory(tmp_path, Path.cwd(), info, "test")
    obs = fake_pair(500, 0)
    for k, v in obs.items():
        write(tmp_path / "observations" / f"0000500_{k}.json", v)
    return Toolbox(memory, obs, None, None)


def test_tools_replay(tmp_path, setup):
    t = setup
    assert t.call("get_training_status", {}).step == 500
    assert t.call("get_phase_metrics", {"phase": "hold"}).co["samples"] == 300
    assert (
        t.call("compare_solo_co_capability", {"phase": "hold"}).co[
            "by_source_sign"
        ]["physx_positive"]
        == 5.0
    )
    assert (
        t.call("list_experience_groups", {"donor": "co"}).groups[0]["id"]
        == GROUP
    )
    assert t.call("inspect_experience_group", dict(group_id=GROUP)).summary[
        "frames"
    ] == [230]
    assert (
        t.call(
            "get_world_model_reliability", dict(role="co", horizon=8)
        ).reliability["available"]
        is False
    )
    assert t.call("evaluate_previous_decision", {}).feedback is None
    with pytest.raises(KeyError):
        t.call("run_shell", {})
    for override in [
        dict(issued_at_step=0),
        dict(base_version=1),
        dict(unknown="action"),
        dict(review_after_steps=51),
        dict(rules=[plan()["rules"][0] | dict(frame_range=[231, 233])]),
    ]:
        with pytest.raises(ValueError):
            t.call("apply_transfer_policy", plan() | override)
    d = t.call("apply_transfer_policy", plan())
    t.memory.open(
        dict(
            step=500,
            version=1,
            ack=dict(step=510),
            model_id="test",
            decision=d.model_dump(),
            feedback=None,
        )
    )
    obs = fake_pair(700, 1)
    mem = Memory(tmp_path, Path.cwd(), t.memory.info, "test")
    assert mem.records[1]["available_experience_groups"] == [GROUP]
    feedback = mem.feedback(obs)
    assert (
        feedback["observed_effect"]["solo"]["phases"]["hold"]["pass_rate"]
        == 0.1
    )
    mem.store(feedback, d.model_dump() | {"action": "REDUCE"})
    nxt = Toolbox(mem, obs, d.model_dump(), feedback)
    x = {
        k: v for k, v in plan().items() if k not in ("action", "rules")
    } | dict(base_version=1, issued_at_step=700, decision_id="d1")
    assert (
        nxt.call("disable_transfer_rule", x | {"rule_id": "left"}).rules == []
    )
    assert nxt.call("schedule_next_review", x).rules == d.rules
    assert nxt.call("get_transfer_history", dict(phase="hold")).episodes
    assert nxt.call("get_best_known_policy", dict(recipient="solo")).episodes
    nxt.version = 2
    assert (
        nxt.call(
            "rollback_transfer_policy",
            x | dict(base_version=2, rollback_version=1),
        ).rules
        == d.rules
    )
    write(tmp_path / "acks/1_solo.json", dict(version=1))
    assert not confirmed(tmp_path, 1)
    write(tmp_path / "acks/1_co.json", dict(version=2))
    with pytest.raises(RuntimeError):
        confirmed(tmp_path, 1)


@pytest.mark.parametrize("text_only", [True, False])
def test_sdk(tmp_path, setup, text_only):
    operations = [
        ("list_experience_groups", {"donor": "co"}),
        ("apply_transfer_policy", plan()),
    ]

    async def handler(request):
        body = json.loads(request.content)
        assert "local-sentinel-only" not in request.content.decode()
        if text_only and ("tools" in body or "response_format" in body):
            return httpx.Response(
                400, json=dict(error=dict(message="unsupported"))
            )
        tool, args = operations.pop(0)
        msg = dict(role="assistant", content=None)
        if tool == "apply_transfer_policy":
            assert GROUP in body["messages"][-1]["content"]
        if text_only:
            msg.update(content=encoded(dict(tool=tool, arguments=args)))
        else:
            msg.update(
                tool_calls=[
                    dict(
                        id="x",
                        type="function",
                        function=dict(name=tool, arguments=encoded(args)),
                    )
                ]
            )
        return httpx.Response(
            200,
            json=dict(
                id="c",
                object="chat.completion",
                created=1,
                model="test",
                choices=[dict(index=0, message=msg, finish_reason="stop")],
            ),
        )

    async def test():
        c = Client(tmp_path, tmp_path / "test.jsonl")
        c.sdk._client._transport = httpx.MockTransport(handler)
        c.sdk._client._mounts = {}
        try:
            decision = await c.decide(setup)
            assert decision.rules[0].group_id == GROUP
        finally:
            await c.close()

    asyncio.run(test())
    log = tmp_path / "test.jsonl"
    assert "local-sentinel-only" not in log.read_text()
    assert lines(log)[-1]["schema"] == "ok"
    assert lines(log)[-1]["protocol"] == ("text" if text_only else "native")


def test_timeout(tmp_path, setup):
    async def handler(request):
        await asyncio.sleep(2.0)

    async def test():
        c = Client(tmp_path, tmp_path / "test.jsonl")
        c.sdk._client._transport = httpx.MockTransport(handler)
        c.sdk._client._mounts = {}
        try:
            task = asyncio.create_task(c.decide(setup))
            await asyncio.sleep(0.05)
            assert not task.done()
            with pytest.raises(ServiceError):
                await task
        finally:
            await c.close()

    asyncio.run(test())
    assert lines(tmp_path / "test.jsonl")[0]["error"] == "TimeoutError"


def test_limits_are_cpu_only(tmp_path):
    from holomotion.src.agent.controller import controller_config
    from holomotion.src.agent.io import append

    info = {"mode": "formal", "config": config() | dict(max_tool_calls=12)}
    dest = tmp_path / "controller_limits.jsonl"
    append(dest, {"after": config() | dict(max_tool_calls=20, review_min=0)})
    updated = controller_config(tmp_path, info)
    assert info["config"]["max_tool_calls"] == 12
    assert updated["config"]["max_tool_calls"] == 20
    assert updated["config"]["review_min"] == info["config"]["review_min"]
    append(dest, {"after": config() | dict(max_rounds=100)})
    with pytest.raises(ValueError):
        controller_config(tmp_path, info)


def test_slip_and_contact_require_consistent_support(setup):
    t = setup
    t.call("list_experience_groups", {"donor": "co"})
    base = plan()
    hand = base["rules"][0]
    slip = dict(field="recipient_slip_mm", op="gt", value=3.0)
    off = dict(field="recipient_contact", op="lt", value=0.85)
    on = dict(field="recipient_contact", op="ge", value=1.0)

    def submit(skill, conditions):
        return t.call(
            "apply_transfer_policy",
            base
            | dict(rules=[hand | dict(skill=skill, conditions=conditions)]),
        )

    for skill, conditions in [
        ("hand_contact", [off, slip]),
        ("hand_contact", [on]),
        ("hand_contact", [slip]),
        ("hand_slip", [off]),
        ("grip_radius", [off, on]),
        (
            "grip_strength",
            [slip, dict(field="recipient_grip_n", op="le", value=1.0)],
        ),
    ]:
        with pytest.raises(ValueError):
            submit(skill, conditions)
    assert submit("hand_contact", [off]).rules
    assert submit("hand_slip", [on, slip]).rules
    assert submit(
        "grip_strength",
        [slip, dict(field="recipient_grip_n", op="lt", value=2.5)],
    ).rules
