"""Tests for paired G1 training. No Isaac Lab application is launched."""

from types import SimpleNamespace

import pytest
import torch

from holomotion.scripts.weave_hoi.inputs import DATA
from holomotion.scripts.weave_hoi.lift import proxy
from holomotion.scripts.weave_hoi.lift.dynamics import Dynamics, rows
from holomotion.scripts.weave_hoi.lift.evaluation import perturbations
from holomotion.scripts.weave_hoi.lift.gate import require_both
from holomotion.scripts.weave_hoi.lift.reference import LENGTH, ROBOT, Clip
from holomotion.scripts.weave_hoi.lift.report import compare
from holomotion.scripts.weave_hoi.lift.runner import windows
from holomotion.scripts.weave_hoi.lift.task import Task, matrix


def curve(end):
    return {k: end * k / 30000 for k in range(2000, 30001, 2000)}


def test_sr_uses_the_exact_baseline_final():
    b = curve(0.70)
    a = curve(0.72)
    a[22000] = 0.70
    assert compare(a, b)["updates_saved"] == 8000
    a[30000] = 0.721
    assert compare(a, b)["decision"] == "higher_sr"
    assert compare(curve(0.66), b)["decision"] == "lower_sr"
    assert compare(curve(0.69), b)["decision"] == "target_not_reached"
    assert compare(b, b)["decision"] == "tie"
    assert (
        compare(curve(0), curve(0))["decision"]
        == "zero_baseline_no_speed_claim"
    )
    with pytest.raises(ValueError):
        compare({30000: 0.8}, b)


def test_exchange_retains_one_rigid_rotation():
    c = SimpleNamespace(agents=2, sign=torch.tensor([1.0, -1.0]), offset=0.19)
    x = torch.zeros(4, 17, 14)
    x[..., 4] = 0.2
    x[..., 2] = 0.03
    ends = proxy.project(c, x)
    assert (ends[..., 0, 2] < ends[..., 1, 2]).all()
    torch.testing.assert_close(proxy.fuse(c, ends), x)
    ends[..., 0, 6] = 0.05
    ends[..., 1, 6] = -0.01
    ends[..., 1, 12] = 1
    mixed = proxy.fuse(c, ends)
    assert (mixed[..., 6] < 0).all()
    assert ((mixed[..., 12] > 0.5) & (mixed[..., 12] < 1)).all()


def test_only_real_windows_with_no_resets():
    t = torch.arange(33).float()[:, None, None]
    done = torch.zeros(32, 1, dtype=torch.bool)
    done[::5] = True
    data = dict(s=t[:-1], after=t[1:], action=t[:-1], done=done)
    with pytest.raises(RuntimeError, match="uninterrupted"):
        windows(data, 128)
    done[:] = False
    done[7] = True
    states, actions = windows(data, 512)
    assert ((states[:, 0, 0] == 0) | (states[:, 0, 0] > 7)).all()
    torch.testing.assert_close(states[:, :-1], actions)


def test_gate_requires_both_tasks(tmp_path):
    with pytest.raises(FileNotFoundError):
        require_both(tmp_path)


@pytest.fixture(scope="module")
def clips():
    if not ROBOT.exists() or not (DATA / "reference" / "train").exists():
        pytest.skip("Run the pinned WEAVE data fetch to test the real clip")
    return Clip(1), Clip(2)


def test_one_floor_lift(clips):
    solo, co = clips
    assert co.size[0] == pytest.approx(0.60)
    assert co.size[1:] == solo.size[1:]
    assert co.mass == solo.mass
    for c in clips:
        assert len(c.command) == LENGTH and c.command.shape[-1] == 41
        assert c.expand(c.command).shape == c.q.shape
        clearance = (
            c.box[:, 2]
            - (matrix(c.box)[:, 2].abs() * torch.tensor(c.size)).sum(-1) / 2
        )
        assert clearance.min() >= -1.0e-6
        assert clearance[0] < 0.01 and clearance.max() > 0.9
        assert c.contacts[0].max() <= 0 and c.contacts[-1].max() <= 0
        assert (c.contacts > 0).any()
        x = proxy.encode(c, c.states, torch.arange(LENGTH))
        assert x[..., :12].abs().max() < 1.0e-5
        assert (c.lower < c.upper).all()
    assert torch.cdist(co.points[:, 0, :12], co.points[:, 1, :12]).min() > 0.1


def test_contact_loss_is_per_robot_and_per_episode(clips):
    c = clips[1]
    task = Task(c)
    frame = torch.tensor([225])
    s = c.states[frame].clone()
    r = rows(s)
    r[..., 0, -12:] = 2.0
    r[..., 1, -12:] = 0.0
    lost = torch.zeros(1, 2, dtype=torch.long)
    for i in range(10):
        flags, lost = task.failed(s, frame, lost)
        assert bool(flags[0, -1]) == (i == 9)
    assert lost.tolist() == [[0, 10]]
    r[..., 1, -1] = 2.0
    flags, lost = task.failed(s, frame, lost)
    assert not flags.any() and not lost.any()


def test_fixed_eval_rng_and_actor_locality(clips):
    c = clips[1]
    rng = torch.get_rng_state()
    a = perturbations(c, 8)
    b = perturbations(c, 8)
    assert torch.equal(rng, torch.get_rng_state())
    for k, v in a.items():
        assert torch.equal(v, b[k])
    t = torch.tensor([165, 250])
    task = Task(c)
    state = c.states[t].clone()
    before = task.observe(state, t, c.command[t])
    rows(state)[:, 1, 14] += 0.03
    after = task.observe(state, t, c.command[t])
    torch.testing.assert_close(after[:, 0], before[:, 0])
    assert not torch.equal(after[:, 1], before[:, 1])


def test_donor_changes_labels_and_resets_never_supply_them(clips, monkeypatch):
    c = clips[0]
    t = torch.arange(32)[:, None].expand(-1, 3)
    b = dict(t=t, s=c.states[t], obs=c.command[t], done=t < 0)

    def shift(packet):
        peer = packet.clone()
        values = peer[:, 1:].view(-1, 17, 14)
        values[:, 1:, 2] += 0.01
        return peer

    monkeypatch.setattr(proxy, "exchange", shift)
    torch.manual_seed(1)
    own = proxy.supervise(c, b, False)
    torch.manual_seed(1)
    foreign = proxy.supervise(c, b, True)
    assert own[-1] == 0 and foreign[-1] == 0.25
    assert torch.equal(own[0], foreign[0])
    assert not torch.equal(own[1], foreign[1])
    b["done"][::8] = True
    assert proxy.supervise(c, b, True) is None


def test_world_gradients_reach_both_action_streams(clips):
    c = clips[1]
    net = Dynamics(2)
    with torch.no_grad():
        net.core.net[-1].weight.normal_(std=0.002)
    a = c.command[220:224].clone().requires_grad_()
    out, _ = net(c.states[220:224], a)
    (grad,) = torch.autograd.grad(out[:, :3].sum(), a)
    assert torch.isfinite(grad).all()
    assert (grad.abs().sum((0, 2)) > 0).all()


@pytest.mark.parametrize("agents", [1, 2])
def test_full_episode_scoring_rejects_lost_final_frame(
    clips, agents, tmp_path
):
    """Test scoring logic with a controlled trace fixture."""
    from holomotion.scripts.weave_hoi.lift.evaluation import evaluate

    c = clips[agents - 1]

    class Replay:
        clip = c
        n = 3
        ids = torch.arange(3)
        frame = torch.zeros(3, dtype=torch.long)
        last_action = c.command[frame]

        def reset(self, ids, t, noise):
            self.frame = t.clone()

        def state(self):
            s = c.states[self.frame].clone()
            r = rows(s)
            r[..., -12:] = (r[..., -12:] > 0).float() * 2
            # One case never supports the object with both hands.
            r[1, 0, -6:] = 0
            if int(self.frame[0]) == LENGTH - 1:
                s[2, 0] += 1.0
            return s

        def step(self, a):
            self.frame += 1
            return self.state()

    agent = SimpleNamespace(
        task=Task(c), actor=lambda obs: obs[..., :41], command=lambda t, a: a
    )
    x = evaluate(Replay(), agent, tmp_path, 2000)
    assert x["sr"] == pytest.approx(1 / 3)
    assert x["weave_sr"] == pytest.approx(2 / 3)
    assert x["failures"]["box_position"] == 1
    saved = torch.load(tmp_path / "trace_02000.pt", weights_only=True)
    assert len(saved["trace"]) == 380
    assert saved["success"].tolist() == [True, False, False]


def test_resume_and_online_model_guard(clips, tmp_path):
    from holomotion.scripts.weave_hoi.lift.learner import Learner
    from holomotion.scripts.weave_hoi.lift.runner import atomic_save

    c = clips[1]
    learner = Learner(c, Dynamics(2))
    frame = torch.arange(220, 229)
    t = frame[:-1]
    prev = c.command[t]
    state = c.states[t].clone()
    s = learner.task.observe(state, t, prev)
    with torch.no_grad():
        y = learner.actor(s)
        frozen = [v.detach().clone() for v in learner.world.parameters()]
    _, grad = learner.imagined(state, t, prev, t.new_zeros((len(t), 2)))
    assert grad > 0
    assert all(
        torch.equal(a, b)
        for a, b in zip(frozen, learner.world.parameters(), strict=True)
    )
    assert not torch.equal(y, learner.actor(s))
    path = tmp_path / "checkpoint_02000.pt"
    atomic_save(learner.checkpoint(), path)
    fresh = Learner(c, Dynamics(2))
    fresh.restore(torch.load(path, weights_only=True))
    torch.testing.assert_close(fresh.actor(s), learner.actor(s))
    assert fresh.imagine_opt.state


def test_pairing_and_budget_checks(tmp_path):
    import json

    from holomotion.scripts.weave_hoi.lift.report import paired
    from holomotion.scripts.weave_hoi.lift.status import records

    a = tmp_path / "joint" / "solo"
    b = tmp_path / "independent" / "solo"
    for i, path in enumerate((a, b)):
        path.mkdir(parents=True)
        mask = torch.zeros(4096, dtype=torch.bool)
        mask[i : i + 2] = True
        torch.save(dict(success=mask), path / "trace_30000.pt")
        final = dict(
            successes=2,
            mean_cm=1.0,
            mean_deg=1.0,
            raw_cm=1.0,
            weave_sr=2 / 4096,
        )
        (path / "eval_30000.json").write_text(json.dumps(final))
        item = dict(
            update=30000,
            physical_transitions=4096,
            imagined_transitions=3072,
            training_seconds=3.0,
            peer_fraction=0.0,
        )
        (path / "metrics.jsonl").write_text(json.dumps(item) + "\n{")
    assert len(records(b / "metrics.jsonl")) == 1
    result = paired(a, b)
    assert result["both"] == 1 and result["neither"] == 4093
    assert result["joint_only"] == result["independent_only"] == 1
    item["physical_transitions"] += 1
    (b / "metrics.jsonl").write_text(json.dumps(item) + "\n")
    with pytest.raises(ValueError, match="Unequal"):
        paired(a, b)


def test_update_budget_hits_exact_monitor_and_save_boundaries():
    from holomotion.scripts.weave_hoi.lift.replay import blocks

    work = list(blocks())
    assert [b.tick for b in work if b.tick % 400 == 0] == list(
        range(400, 30001, 400)
    )
    assert all(
        b.steps in (32, 40) and b.tick == b.collected * 2 // 5 for b in work
    )
    assert len(work) == 2325
    assert sum(b.imagined for b in work) == 27675
    assert sum(b.steps for b in work) == 75000
    assert sum(b.updates for b in work) == 30000


def replay_batch(start, end):
    t = torch.arange(start, end)[:, None].expand(-1, 2)
    s = t.float()[..., None]
    return dict(s=s, t=t, prev=s - 1, lost=t * 0, action=s + 1, done=t < 0)


def test_ring_wrap_and_evaluation_boundary():
    from holomotion.scripts.weave_hoi.lift.replay import Replay

    replay = Replay(24)
    replay.append(replay_batch(0, 16))
    replay.append(replay_batch(16, 32))
    assert replay.size == 24
    s, a = replay.windows(1024)
    assert s.min() >= 8 and s.max() < 32
    torch.testing.assert_close(s[:, 1:], a)
    assert (s[:, 1:] - s[:, :-1] == 1).all()
    replay.mark_reset()
    replay.append(replay_batch(110, 122))
    s, a = replay.windows(2048)
    torch.testing.assert_close(s[:, 1:], a)
    assert ((s[:, -1, 0] < 32) | (s[:, 0, 0] >= 110)).all()
    start, t, prev, lost = replay.starts(1024)
    assert (start[:, 0] == t).all() and (prev + 1 == start).all()
    assert not lost.any()


def test_replay_has_no_invalid_initial_or_terminal_windows():
    from holomotion.scripts.weave_hoi.lift.replay import Replay

    replay = Replay(100)
    b = replay_batch(360, 380)
    b["done"][::4] = True
    replay.append(b)
    _, t, _, _ = replay.starts(1024)
    assert t.min() >= 360 and t.max() <= 371
    with pytest.raises(RuntimeError, match="uninterrupted"):
        replay.windows(32)


def test_speed_weights_actual_actor_updates():
    from holomotion.scripts.weave_hoi.lift.status import seconds_per_update

    data = [
        {"updates_in_block": n, "seconds_per_update": 6 / n} for n in (12, 13)
    ]
    assert seconds_per_update(data) == pytest.approx(12 / 25)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA Graphs need a GPU"
)
def test_graph_matches_gradients_after_policy_optimizer_replaces_them():
    from holomotion.scripts.weave_hoi.lift.accelerate import Backward

    with torch.cuda.device(0):
        model = torch.nn.Linear(32, 16).to("cuda")
        reference = torch.nn.Linear(32, 16).to("cuda")

        def loss(x):
            return (model(x).square().mean(),)

        backward = Backward(loss, model)
        for _ in range(5):
            x = torch.randn(128, 32, device="cuda")
            model.zero_grad(set_to_none=True)
            with torch.no_grad():
                model.weight.add_(0.001)
            reference.load_state_dict(model.state_dict())
            expected = reference(x).square().mean()
            grads = torch.autograd.grad(
                expected, tuple(reference.parameters())
            )
            (actual,) = backward(x)
            torch.testing.assert_close(actual, expected)
            for param, ref in zip(model.parameters(), grads, strict=True):
                torch.testing.assert_close(param.grad, ref)
        assert backward.graph is not None


def test_weave_recipe_all_twelve_terms_and_weights(clips):
    from holomotion.scripts.weave_hoi.lift.weave_rewards import (
        TERMS,
        WeaveRewards,
    )

    c = clips[0]
    recipe = WeaveRewards(c)
    assert len(TERMS) == 12
    torch.testing.assert_close(
        recipe.weights,
        torch.tensor(
            [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 0.5, -1.0, -0.1, -10.0]
        ),
    )
    assert len(recipe.kin.tracked_idx) == 13
    assert recipe.saturation == 5
    t = torch.tensor([0, 20, 170, 245])
    a = c.command[t]
    state = c.states[t].clone()
    r = rows(state)
    r[..., -12:] = (r[..., -12:] > 0).float() * 5
    terms = recipe.terms(state, t, a, a)
    assert set(terms) == set(TERMS)
    for key in TERMS[:6]:
        torch.testing.assert_close(terms[key], torch.ones_like(terms[key]))
    torch.testing.assert_close(
        recipe.total(terms),
        0.02 * (recipe.vector(terms) * recipe.weights).sum(-1),
    )
    terms.pop("contact")
    with pytest.raises(ValueError, match="Incomplete"):
        recipe.total(terms)


@pytest.mark.parametrize("agents", [1, 2])
def test_feet_limits_rate_and_signed_contacts(clips, agents):
    from holomotion.scripts.weave_hoi.lift.weave_rewards import WeaveRewards

    c = clips[agents - 1]
    rec = WeaveRewards(c)
    t = torch.tensor([0, 175])
    state = c.states[t].clone()
    r = rows(state)
    a = c.command[t]
    prev = a.clone()
    prev[:, :, 3] += 0.5
    prev[:, :, 6] -= 0.25
    r[..., 167:175] = torch.tensor([0.3, 1.2, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    r[..., 13:42] = c.soft_limits.mean(-1)
    r[..., 13] = c.soft_limits[0, 0] - 0.12
    r[..., 15] = c.soft_limits[2, 1] + 0.05
    r[..., 42:66] = 100.0
    r[..., -12:] = 0.0
    terms = rec.terms(state, t, a, prev)
    for key, value in dict(
        feet_air_time=1.0,
        feet_slide=0.3,
        joint_limit=0.17,
        action_rate_l2=0.3125,
    ).items():
        torch.testing.assert_close(
            terms[key], torch.full_like(terms[key], value)
        )
    mask = c.contacts[t].ne(0).float()
    expected = ((c.contacts[t] < 0).float() * mask).sum(-1) / mask.sum(
        -1
    ).clamp_min(1)
    torch.testing.assert_close(
        terms["contact"], expected[:, None].expand(-1, agents)
    )
    r[..., -12:] = 2.5
    match = rec.terms(state, t, a, prev)["contact"]
    torch.testing.assert_close(
        match, (mask.any(-1).float() * 0.5)[:, None].expand_as(match)
    )


def test_inspire_fk_matches_motion_and_geometric_gradient(clips):
    from holomotion.scripts.weave_hoi.lift.kinematics import Kinematics
    from holomotion.scripts.weave_hoi.lift.reference import read_motion

    c = clips[0]
    fk = Kinematics().double()
    q = c.q.double().requires_grad_()
    root = c.root.double()
    sites, pos, rot = fk(root, q)
    torch.testing.assert_close(sites, c.points.double(), atol=3e-6, rtol=0)
    data = read_motion()
    torch.testing.assert_close(
        pos[:, 0],
        torch.tensor(data["body_pos_w"])[:, fk.tracked_idx + 1],
        atol=3e-6,
        rtol=0,
    )
    target = torch.tensor(data["body_quat_w"])[:, fk.tracked_idx + 1]
    from holomotion.src.env.reference_tracking.rotations import quat_to_mat

    torch.testing.assert_close(
        rot[:, 0], quat_to_mat(target), atol=5e-6, rtol=0
    )
    rng = torch.Generator().manual_seed(741)
    v = torch.randn(q.shape, generator=rng, dtype=q.dtype)
    weights = [
        torch.randn(x.shape, generator=rng, dtype=q.dtype)
        for x in (sites, pos, rot)
    ]

    def loss(joints):
        return sum(
            (w * x).sum()
            for w, x in zip(weights, fk(root, joints), strict=True)
        )

    automatic = (torch.autograd.grad(loss(q), q)[0] * v).sum()
    delta = 1.0e-5
    numeric = (loss(q + delta * v) - loss(q - delta * v)) / (2 * delta)
    torch.testing.assert_close(automatic, numeric, atol=1.0e-5, rtol=1.0e-6)


def test_imagined_reward_has_consistent_body_and_gradients(clips):
    from holomotion.scripts.weave_hoi.lift.dynamics import points

    c = clips[1]
    task = Task(c)
    model = Dynamics(2)
    t = torch.tensor([20, 148, 200, 230])
    s = c.states[t]
    a = c.command[t + 1].clone().requires_grad_()
    pred, body = model(s, a, with_body=True)
    r = rows(pred)
    sites, _, _ = task.rewards.kin(r, r[..., 13:66])
    torch.testing.assert_close(points(r), sites)
    value = task.reward(pred, t + 1, a, c.command[t], body)
    torch.testing.assert_close(
        value, task.reward(pred, t + 1, a, c.command[t])
    )
    grad = torch.autograd.grad(value.sum(), a)[0]
    assert torch.isfinite(grad).all()
    assert (grad.abs().sum((0, 2)) > 0).all()


def test_training_starts_ignore_random_resets_and_failed_arrivals(clips):
    from holomotion.scripts.weave_hoi.lift.runner import start_metrics

    c = clips[0]
    t = torch.tensor([[19, 147, 147, 300]])
    batch = dict(
        t=t,
        after=c.states[t + 1],
        from_start=torch.tensor([[1, 1, 1, 0]]).bool(),
        done=torch.tensor([[0, 0, 1, 1]]).bool(),
        fail=torch.tensor([[0, 0, 1, 1]]).bool(),
    )
    metrics = start_metrics(c, batch)
    assert metrics["frame_max"] == 148
    assert metrics["completed_episodes"] == 1
    assert metrics["mean_last_frame"] == 148
    assert metrics["step_samples"] == 1
    assert metrics["right_ankle_xy_cm"] == pytest.approx(26.192, abs=0.01)
    assert metrics["reached_grasp_frame"] == 1
    batch["from_start"].zero_()
    metrics = start_metrics(c, batch)
    assert metrics["right_ankle_xy_cm"] is None
    assert metrics["mean_last_frame"] is None
    assert metrics["frame_max"] == 0


def test_weave_rotation_error_matches_shortest_arc_at_identity_and_sign_flip():
    from holomotion.scripts.weave_hoi.lift.weave_rewards import quat_angle_sq

    angles = torch.tensor([0.0, 1.0e-6, 0.2, 0.3, 1.2, 3.14, 4.0])
    q = torch.zeros(len(angles), 4)
    q[:, 0] = torch.cos(angles / 2)
    q[:, 3] = torch.sin(angles / 2)
    root = torch.zeros_like(q)
    root[:, 0] = 1
    wanted = torch.minimum(angles, 2 * torch.pi - angles).square()
    q.requires_grad_()
    err = quat_angle_sq(q, root)
    torch.testing.assert_close(err, wanted, atol=1.0e-6, rtol=1.0e-6)
    torch.testing.assert_close(quat_angle_sq(root, -q), err)
    grad = torch.autograd.grad(err.sum(), q)[0]
    assert torch.isfinite(grad).all() and not grad[0].any()
