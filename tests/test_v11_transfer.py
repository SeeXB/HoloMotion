"""Test the transfer tensors and CUDA graph replay."""

import pytest
import torch

from holomotion.src.agent.executor import Executor
from holomotion.src.agent.experience import (
    SHAPE,
    ExperienceBank,
    catalogue,
    transition,
)
from holomotion.src.agent.policy import Rule


def sample(direction="solo_to_co", **kw):
    d = dict(
        rule_id="r",
        direction=direction,
        group_id=direction.split("_")[0]
        + ":physx:natural_execution:lift:shared_box:positive",
        frame_range=[177, 216],
        target="shared_box",
        skill="box_position",
        accept_probability=1.0,
        weight_multiplier=1.0,
        expected_effect="reduce error",
    )
    return Rule(**(d | kw))


def run(device, capture):
    e = Executor("co", device, 99)
    t = torch.full((2, 128), 200, device=device, dtype=torch.long)
    surv = torch.ones_like(t, dtype=torch.float32)
    packet = torch.zeros(SHAPE, device=device)
    packet[0, 0, 200, 0, 1] = 5
    policy = torch.nn.Linear(1, 1, bias=False, device=device)
    policy.weight.data.fill_(0.6)
    obs = surv[..., None]
    mask = torch.ones(*t.shape, 5, dtype=torch.bool, device=device)
    metrics = surv[..., None].expand(-1, -1, 3) * 3
    draw = e.draw(t.shape)

    def update():
        y = policy(obs)
        features = y[..., None].expand(-1, -1, 5, 15)
        cost = e.loss(
            (features, features[..., :6], mask, mask, metrics, mask),
            t,
            surv,
            draw,
        ).mean()
        grad = torch.autograd.grad(cost, policy.weight)[0]
        return cost, grad

    e.compile([sample()], packet)
    if capture:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                update()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = update()

    def evaluate(rules):
        e.compile(rules, packet)
        e.stats.zero_()
        if capture:
            graph.replay()
            output = captured
        else:
            output = update()
        return [v.item() for v in output]

    x, g = evaluate([sample()])
    assert x > 0 and g > 0 and e.flush()[0]["active"] == 256
    for rules in [
        [],
        [sample("co_to_solo")],
        [sample(accept_probability=0.0)],
        [
            sample(
                conditions=[
                    dict(field="recipient_height_lag_cm", op="gt", value=4.0)
                ]
            )
        ],
        [sample(frame_range=[178, 198])],
    ]:
        assert evaluate(rules) == [0, 0]
    u, v = evaluate([sample(weight_multiplier=2.0)])
    assert (u, v) == pytest.approx((2 * x, 2 * g))
    u, v = evaluate([sample(accept_probability=0.5)])
    assert 0 < u < x and 0 < v < g
    back = Executor("solo", device, 99)
    back.compile([sample("co_to_solo")], packet)
    assert back.weights.sum() > 0
    back.compile([sample()], packet)
    assert back.weights.sum() == 0
    print(
        "V11_TRANSFER_TEST",
        device,
        "graph",
        capture,
        "actor_gradient",
        g,
        "zero_when_off",
        True,
    )


def test_executor():
    run("cpu", False)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="GPU needed for actual CUDA graph"
)
def test_graph():
    run("cuda:0", True)


def test_bank():
    from holomotion.scripts.weave_hoi.lift.reference import Clip

    c = Clip(2)
    b = ExperienceBank(c, 2)
    t = torch.tensor([[180, 180], [181, 181]])
    f = t[0] - 1
    start = c.states[f].clone()
    after = c.states[t].clone()
    for state in (after, start):
        state[..., 13:].unflatten(-1, (2, 187))[..., -12:] = 3.0
        state[..., 13:].unflatten(-1, (2, 187))[..., 1, -12:-6] = 0.0
    tr = transition(b.p, start, after, t)
    b.add(
        0,
        f,
        torch.tensor([160, 0]),
        t,
        tr,
        torch.ones_like(t).float(),
        torch.zeros_like(t),
        done=torch.zeros(2, dtype=torch.bool),
    )
    p = b.rotate()
    assert (p[0, :, 180, 1, 1] > 0).all()
    assert (p[0, :, 180, 3, 1] == 0).all()
    assert p[1].sum() == 0
    assert catalogue(p.numpy(), "co")
    assert torch.equal(b.rotate(), p)
    assert b.rotate().sum() == 0


@pytest.mark.parametrize(
    "kv",
    [
        dict(weight_multiplier=-1),
        dict(accept_probability=1.1),
        dict(target="solo.left"),
        dict(frame_range=[15, 300]),
        dict(shell="run"),
        dict(skill="hand_contact"),
    ],
)
def test_validate(kv):
    with pytest.raises(ValueError):
        sample(**kv)


def test_resume_sampling_and_feedback(tmp_path):
    from holomotion.scripts.weave_hoi.lift.reference import Clip
    from holomotion.src.agent.coordinator import Transfer
    from holomotion.src.agent.io import config, write
    from holomotion.src.agent.policy import Decision

    write(
        tmp_path / "run.json",
        dict(experiment_id="mock", config=config(), mode="mock"),
    )
    c = Clip(2)
    first = Transfer(c, tmp_path)
    first.step = 510
    first.version = 1
    first.applied = 510
    first.expires = 765
    first.current = Decision(
        decision_id="unit",
        base_version=0,
        issued_at_step=500,
        review_after_steps=100,
        valid_for_steps=250,
        hypothesis="unit",
        rules=[sample()],
        metrics_to_watch=["box_cm"],
        decision_summary="unit",
        reflection="unit",
        action="MODIFY",
        confidence=0.3,
    ).model_dump()
    first.executor.draw((8, 3))
    first.history = [dict(version=1, end=510)]
    first.bank.ring.fill_(0.5)
    first.observer.data.fill_(1)
    first.executor.stats.fill_(2)
    saved = first.state_dict()
    second = Transfer(c, tmp_path)
    second.load_state_dict(saved)
    assert second.rules() == first.rules()
    assert second.history == first.history and second.step == first.step
    assert torch.equal(
        first.executor.draw((4, 2)), second.executor.draw((4, 2))
    )
    assert torch.equal(first.executor.stats, second.executor.stats)
    assert torch.equal(first.bank.ring, second.bank.ring)
    assert torch.equal(first.observer.data, second.observer.data)
    with pytest.raises(ValueError):
        second.load_state_dict(saved | dict(memory_ref="incorrect"))
