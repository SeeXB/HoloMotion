"""Regression tests for the SuperMimic G1 + Inspire task."""

from dataclasses import replace

import pytest
import torch

from holomotion.scripts.weave_hoi.inputs import DATA
from holomotion.scripts.weave_hoi.lift import transfer
from holomotion.scripts.weave_hoi.lift.native import Lift, config, replay
from holomotion.scripts.weave_hoi.lift.reference import ROBOT, WINDOW, Clip
from holomotion.scripts.weave_hoi.lift.supermimic import (
    LiftActor,
    LiftMDP,
    LiftWorld,
    PreviewActor,
    rotation_residual,
)
from holomotion.src.algo.supermimic.buffer import ReplayBuffer
from holomotion.src.algo.supermimic.learner import ReferenceLearner


@pytest.fixture(scope="module")
def clips():
    if not ROBOT.exists() or not (DATA / "reference/train").exists():
        pytest.skip("The pinned WEAVE training motion is not installed")
    return Clip(1), Clip(2)


def test_quaternion_loss_is_continuous_across_half_turn():
    q = torch.tensor([[0.0001, 0.0, 0.0, 1.0]], requires_grad=True)
    p = q.detach().clone()
    p[:, 0] *= -1
    e = rotation_residual(q, p)
    assert e.norm() < 0.001
    torch.testing.assert_close(e, rotation_residual(q, -p))
    torch.testing.assert_close(e, -rotation_residual(-q, p))
    assert not rotation_residual(q, -q).any()
    assert torch.isfinite(torch.autograd.grad(e.square().sum(), q)[0]).all()


def test_solo_pelvis_integrates_velocity_once_and_moves_all_sites(
    tmp_path, clips
):
    from holomotion.scripts.weave_hoi.lift.dynamics import points, rows
    from holomotion.scripts.weave_hoi.lift.task import matrix
    from holomotion.src.env.reference_tracking.rotations import so3_exp

    cfg = config(tmp_path / "test", "cuda:0", True)
    c = clips[0]
    mdp = LiftMDP(c, torch.zeros(41))
    wm = LiftWorld(cfg, mdp)
    assert wm.integrate_pelvis and not wm.extra[-1].state_dict()
    s = c.states[[0, 165, 220]].clone()
    r = rows(s)
    r[..., 10:13] = torch.tensor([1.5, -1.0, 2.0])
    delta = torch.tensor([-1.0, 0.5, 1.0])
    with torch.no_grad():
        head = wm.extra[-2]
        head.weight.zero_()
        head.bias.zero_()
        head.bias[10:13] = delta / wm.root_scale[10:13]
        head.bias[3:7] = -40 * c.root[0, 0, 3:7]
    a = torch.zeros(3, 1, 41)
    scene, (pos, rot) = wm(s, a, with_body=True)
    new = rows(scene)
    basis = so3_exp(0.02 * (r[..., 10:13] + 0.625 * delta)) @ matrix(r)
    torch.testing.assert_close(matrix(new), basis, atol=2e-6, rtol=1e-5)
    expected = wm.kin(new, new[..., 13:66])
    for measured, target in zip(
        (points(new), pos, rot), expected, strict=True
    ):
        torch.testing.assert_close(measured, target, atol=2e-6, rtol=1e-5)
    (g,) = torch.autograd.grad(
        new[..., 4].sum() + pos[..., 0].mean(), head.bias
    )
    assert torch.isfinite(g).all()
    assert not g[3:7].any() and g[10:13].norm() > 0
    with torch.no_grad():
        head.bias[3:7] = 1e3
        torch.testing.assert_close(wm(s, a)[0], scene)


def test_same_native_learner_and_budget(tmp_path, clips):
    cfg = config(tmp_path / "run", "cuda:0")
    assert cfg.num_envs == cfg.pi_batch == 4096
    assert (cfg.warmup_steps, cfg.world_only_updates, cfg.utd) == (
        64,
        500,
        "0.4",
    )
    assert (cfg.horizon, cfg.hist, cfg.wm_window, cfg.wm_batches) == (
        24,
        8,
        8,
        10,
    )
    assert (
        cfg.max_vector_steps,
        cfg.checkpoint_steps,
        cfg.evaluate_steps,
    ) == (30000, 2000, 10000)
    for agents in (1, 2):
        for mode in (False, True):
            impl = Lift(agents, mode).learner_type
            for name in (
                "sample_valid_starts",
                "set_learning_rate",
                "wm_update",
                "policy_update",
                "_imag_step_with_policy_state",
            ):
                assert getattr(impl, name) is getattr(ReferenceLearner, name)


@pytest.mark.parametrize("n", [1, 2])
def test_raw_ankle_action_reaches_observation_and_rate_gradient(n, clips):
    c = clips[n - 1]
    mdp = LiftMDP(c, torch.zeros(41))
    frame = torch.tensor([0])
    j = c.joints.index("left_ankle_roll_joint")
    a = torch.zeros(1, n, 41)
    a[..., j] = 4.26
    a.requires_grad_()
    prev = torch.zeros_like(a)
    prev[..., j] = 4.02
    targets = mdp.drive(a)
    assert (targets[..., j] > c.upper[j]).all()
    obs = mdp.obs((c.states[:1],), a.flatten(1), None, frame)
    torch.testing.assert_close(obs.reshape(1, n, -1)[..., -42:-1], a)
    reward = mdp.reward((c.states[:1],), frame, a.flatten(1), prev.flatten(1))
    grad = torch.autograd.grad(reward.sum(), a)[0]
    torch.testing.assert_close(grad, -0.1 * 0.02 * 2 * (a - prev) / n)


def test_decentralized_actor_and_shared_scene(tmp_path, clips):
    cfg = replace(
        config(tmp_path / "smoke", "cuda:0", True), device="cpu", num_envs=3
    )
    mdp = LiftMDP(clips[1], torch.zeros(41))
    buf = replay(cfg, mdp)
    assert type(buf) is ReplayBuffer
    assert buf.data["a"].shape[-1] == 82
    assert buf.data["s"].shape[-1] == 13 + 2 * 187 + 2 + 1
    pi = LiftActor(cfg, mdp)
    obs = torch.randn(3, mdp.obs_dim)
    goal = torch.randn(3, mdp.goal_dim)
    with torch.no_grad():
        a = pi.rollout_action(obs, goal)
        pi.begin_rollout()
        obs[:, mdp.obs_dim // 2 :] += 2
        b = pi.rollout_action(obs, goal)
        torch.testing.assert_close(a[:, :41], b[:, :41])
        assert not torch.allclose(a[:, 41:], b[:, 41:])


@pytest.mark.parametrize(
    "agents,pitch,yaw",
    [
        (1, False, False),
        (2, False, False),
        (2, True, False),
        (2, False, True),
        (2, True, True),
    ],
)
def test_preview_uses_only_visible_commands_in_all_actor_paths(
    tmp_path, clips, agents, pitch, yaw
):
    from holomotion.scripts.weave_hoi.lift.paired.task import FacingMDP

    cfg = replace(config(tmp_path, "cuda:0", True), device="cpu")
    clip = clips[agents - 1]
    mdp_cls = FacingMDP if agents == 2 else LiftMDP
    mdp = mdp_cls(clip, torch.linspace(-0.3, 0.1, 41))
    mdp.wrist_pitch_preview = pitch
    mdp.wrist_yaw_preview = yaw
    policy = PreviewActor(cfg, mdp)
    if agents == 2:
        mdp.configure_preview(policy)
    residual = LiftActor(cfg, mdp)
    residual.load_state_dict(policy.state_dict())
    frames = torch.tensor([20, 155, 207, 378])
    o = torch.randn(4, cfg.hist, mdp.obs_dim)
    g = mdp.goal(frames, 4)
    assert g.shape == (4, 200 * agents)
    before = g.clone()
    raw = clip.command[(frames + 5).clamp_max(379)]
    expected = 0.75 * (raw - mdp.drive.offset) / mdp.drive.scale
    skip = [
        k
        for k, j in enumerate(clip.active)
        if (
            clip.joints[j].startswith("waist_")
            or (not yaw and clip.joints[j].endswith("wrist_yaw_joint"))
            or (not pitch and clip.joints[j].endswith("wrist_pitch_joint"))
        )
    ]
    assert len(skip) == 7 - 2 * (pitch + yaw)
    expected[..., skip] = 0
    expected = expected.flatten(1)
    for batch in [mdp.goals, torch.randn_like(mdp.goals)]:
        policy.goal_norm.update(batch)
        residual.goal_norm.update(batch)
        with torch.no_grad():
            for pi in [policy, residual]:
                pi.begin_rollout()
                pi.begin_imagination(o, g[:, None].expand(-1, cfg.hist, -1))
            r = policy.rollout_action(o[:, -1], g) - residual.rollout_action(
                o[:, -1], g
            )
            torch.testing.assert_close(r, expected)
            diff = policy(o, g) - residual(o, g).reshape_as(expected)
            torch.testing.assert_close(diff, expected)
        pred = policy.imagined_action(o[:, -1], g)
        direct = residual.imagined_action(o[:, -1], g)
        torch.testing.assert_close(pred - direct, expected)
        grad = torch.autograd.grad(
            pred.sum(), policy.net.action_mu_head[-1].weight
        )[0]
        assert torch.isfinite(grad).all() and grad.norm() > 0
        torch.testing.assert_close(g, before)


def test_bidirectional_imagined_teacher_full_horizon(clips, monkeypatch):
    # Physical samples are from a different phase. Only imagined donors can
    # supply supervision, including the final step and formerly skipped rows.
    workers = [transfer.Transfer(c) for c in clips]
    f = torch.arange(9)
    t = f[None] + torch.arange(1, 25)[:, None]
    live = torch.ones_like(t, dtype=torch.float32)
    for w in workers:
        donor = w.c.states[t].clone().requires_grad_()
        assert not w(
            (w.c.states[f],), (donor.flatten(0, 1),), f, live, 1 - live
        ).any()
        assert not w.bank.requires_grad
    packets = [w.bank.clone() for w in workers]
    assert packets[0].shape == packets[1].shape
    for w, remote in zip(workers, reversed(packets), strict=True):
        monkeypatch.setattr(
            transfer, "exchange", lambda data, peer=remote: peer
        )
        for i in range(WINDOW):
            phase = f + 110 + i
            w.observe(
                dict(
                    f=phase,
                    s=w.c.states[phase],
                    s1=w.c.states[phase + 1],
                    term=phase < 0,
                )
            )
        assert not w.peer.requires_grad
        s = w.c.states[t].clone()
        s[-1, :, 0] += 0.01
        s.requires_grad_()
        penalty = w((w.c.states[f],), (s.flatten(0, 1),), f, live, 1 - live)
        grad = torch.autograd.grad(penalty.sum(), s)[0]
        assert torch.isfinite(grad).all() and (grad[-1, :, 0] > 0).all()
        assert not grad[:-1].any()
        summary = w.summary()
        assert summary["imagined_used"] == summary["used"] == len(f)
        assert summary["physx_used"] == 0
        w.reset()
        assert w.peer is None and not w.bank.any() and w.pending == 0


@pytest.mark.parametrize("task", ["solo", "co"])
def test_first_update_isolation(task):
    """Compare matched GPU smoke runs from the same source tree."""
    import json
    import os
    from pathlib import Path

    if not os.environ.get("LIFT_JOINT") or not os.environ.get(
        "LIFT_INDEPENDENT"
    ):
        pytest.skip(
            "Set LIFT_JOINT and LIFT_INDEPENDENT to matched smoke output roots"
        )
    joint, independent = [
        Path(os.environ[var]) / task
        for var in ("LIFT_JOINT", "LIFT_INDEPENDENT")
    ]
    exchange = json.loads((joint / "summary.json").read_text())[
        "physics_status"
    ]["exchange"]
    assert exchange["considered"] == 4096 and 0 < exchange["used"] <= 4096
    assert exchange["imagined_steps"] == 4096 * 24
    assert exchange["physx_used"] == exchange["used"]
    assert exchange["imagined_used"] == 0  # No prior actor at warmup.
    assert (
        json.loads((independent / "summary.json").read_text())[
            "physics_status"
        ]["exchange"]
        is None
    )
    for tick in ("initial", "step_0000023"):

        def read(folder, tick=tick):
            result = torch.load(
                folder / f"checkpoint_{tick}.pt",
                weights_only=True,
                mmap=True,
                map_location="cpu",
            )
            if "replay" not in result:
                from holomotion.scripts.weave_hoi.lift.recovery import (
                    unpack_replay,
                )

                final = torch.load(
                    folder / "checkpoint_final.pt",
                    weights_only=True,
                    mmap=True,
                    map_location="cpu",
                )
                assert final["schedule"] == result["schedule"]
                result["replay"] = unpack_replay(final["replay"])
            return result

        a, b = read(joint), read(independent)
        assert a["schedule"] == b["schedule"]
        assert (
            a["specification"]["source_sha256"]
            == b["specification"]["source_sha256"]
        )
        assert (
            a["specification"]["input_sha256"]
            == b["specification"]["input_sha256"]
        )
        args_a, args_b = (
            dict(x["specification"]["arguments"]) for x in (a, b)
        )
        args_a.pop("output")
        args_b.pop("output")
        assert args_a == args_b
        assert a["schedule"]["actor_updates"] == int(tick != "initial")
        for component in ("wm", "critic", "pi", "replay"):
            left, right = a[component], b[component]
            if component == "replay":
                left, right = left["data"], right["data"]
            assert left.keys() == right.keys()
            changed = [
                key for key in left if not torch.equal(left[key], right[key])
            ]
            if tick != "initial" and component == "pi":
                assert changed and all(
                    key.startswith("net.") for key in changed
                )
            else:
                assert not changed, (component, changed)


def test_rolling_checkpoint_retains_models_and_latest_replay(tmp_path):
    from holomotion.scripts.weave_hoi.lift.native import rolling_checkpoint

    def read(label):
        return torch.load(
            tmp_path / f"checkpoint_{label}.pt", weights_only=True
        )

    for step, label in enumerate(
        ("initial", "step_0002000", "step_0004000", "final")
    ):
        bundle = {
            "format": "native",
            "replay": {"ptr": step},
            "schedule": {"vector_steps": step * 2000},
            "pi": {"weight": torch.tensor([step])},
            "opt_pi": {"step": step},
        }
        rolling_checkpoint(tmp_path / f"checkpoint_{label}.pt", bundle)
        snap = read(label)
        assert snap["pi"] == bundle["pi"]
        assert snap["schedule"] == bundle["schedule"]
        assert snap["opt_pi"] == bundle["opt_pi"]
        if label.startswith("step"):
            assert "replay" not in snap
            assert snap["format"] != bundle["format"]
            assert read("recovery") == bundle
        else:
            assert snap == bundle
            assert not (tmp_path / "checkpoint_recovery.pt").exists()
    assert read("step_0002000")["opt_pi"]["step"] == 1
    assert not list(tmp_path.glob("*.tmp"))


def test_lift_critic_returns_keep_the_native_time_order():
    from holomotion.scripts.weave_hoi.lift.supermimic import LiftCritic
    from holomotion.src.algo.supermimic.critic_transformer import (
        DenseTransformerCritic,
    )
    from holomotion.src.algo.supermimic.value_bound import torch_lambda_returns

    critic = LiftCritic(13, 9)
    x = torch.randn(25, 32, 22)
    r = torch.randn(24, 32)
    done = torch.rand_like(r)
    with torch.no_grad():
        expected = DenseTransformerCritic.forward(critic, x)
        actual = critic(x)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch_lambda_returns(r, done, actual, 0.99, 0.95),
            torch_lambda_returns(r, done, expected, 0.99, 0.95),
        )
    inputs = x[0].requires_grad_()
    critic(inputs).sum().backward()
    assert torch.isfinite(inputs.grad).all() and inputs.grad.norm() > 0


def test_graph_recipe_restores_full_batch(tmp_path):
    path = tmp_path / "checkpoint_recovery.pt"
    path.touch()
    cfg = config(tmp_path / "output", "cuda:0", resume=path)
    assert cfg.resume == path
    assert cfg.compile and cfg.training_cuda_graph
    assert cfg.pi_microbatch == cfg.pi_batch == cfg.num_envs == 4096
    assert cfg.horizon == 24 and cfg.wm_batches == 10


def test_rolling_replay_pack_preserves_resets_and_float_bits(tmp_path):
    from holomotion.scripts.weave_hoi.lift.native import rolling_checkpoint
    from holomotion.scripts.weave_hoi.lift.recovery import unpack_replay

    state = torch.randn(19, 8, 9)
    actions = torch.randn(19, 8, 3)
    after = state.roll(-1, 0)
    previous = actions.roll(1, 0)
    after[3, 1, 0] = -0.0
    state[4, 1, 0] = 0.0
    after[-1, 0, 2] = float("nan")
    previous[1, 1] += 1
    replay_state = dict(
        ptr=7,
        size=19,
        data=dict(s=state, s1=after, a=actions, a_prev=previous),
    )
    rolling_checkpoint(
        tmp_path / "checkpoint_step_0026000.pt", dict(replay=replay_state)
    )
    saved = torch.load(tmp_path / "checkpoint_recovery.pt", weights_only=True)
    restored = unpack_replay(saved["replay"])
    assert restored["ptr"] == 7 and restored["size"] == 19
    for k, v in replay_state["data"].items():
        assert torch.equal(
            restored["data"][k].view(torch.int32), v.view(torch.int32)
        )


def test_host_states_does_not_change_windows():
    fields = dict(
        s=(5, torch.float32),
        s1=(5, torch.float32),
        a=(3, torch.float32),
        xi=(0, torch.float32),
        done=((), torch.bool),
    )
    normal, host = (
        ReplayBuffer(9, 8, "cpu", fields=fields, host_states=flag)
        for flag in [False, True]
    )
    for _ in range(12):
        data = {k: torch.randn(t[0].shape) for k, t in normal.data.items()}
        data["done"] = torch.rand(8) < 0.1
        normal.add(data)
    host.load_state_dict(normal.state_dict())
    for kind in ("sample_windows", "sample_complete_windows"):
        expected, actual = [
            getattr(b, kind)(
                16, 3, generator=torch.Generator().manual_seed(11)
            )
            for b in (normal, host)
        ]
        for k in expected:
            assert torch.equal(expected[k], actual[k])


def test_recomputed_step_preserves_temporal_parameter_gradients(monkeypatch):
    from holomotion.scripts.weave_hoi.lift import graphs

    # Exercise the same custom backward on CPU with eager graph bodies.
    monkeypatch.setattr(graphs, "FixedStepGraph", lambda name, fn, **kw: fn)
    actor = torch.nn.Linear(3, 3, dtype=torch.double)
    x = torch.randn(7, 3, dtype=torch.double, requires_grad=True)
    kv = torch.randn_like(x, requires_grad=True)

    def advance(state, history, frame):
        y = actor(state + history).tanh()
        return y, (history + y) * 0.5, frame + 1

    step = graphs.Step("toy", advance, 3, (0, 1), (0, 1), actor)

    def run(fn):
        state, history = x, kv
        frame = torch.zeros(len(x), dtype=torch.long)
        values = []
        for _ in range(6):
            state, history, frame = fn(state, history, frame)
            values.append(state)
        objective = torch.stack(values).square().sum() + history.sum()
        return torch.autograd.grad(objective, (x, kv, *actor.parameters()))

    for _ in range(2):
        torch.testing.assert_close(run(step), run(advance))
        with torch.no_grad():
            actor.weight.add_(0.01)


def test_graph_migration_rejects_unregistered_source(tmp_path):
    import json

    from holomotion.scripts.weave_hoi.lift import recovery

    changed = json.loads(recovery.CONTRACT.read_text())
    parent = {k: pair[0] for k, pair in changed.items() if pair[0]}
    current = {k: pair[1] for k, pair in changed.items()}
    current[
        str(recovery.CONTRACT.relative_to(recovery.CONTRACT.parents[4]))
    ] = "manifest"
    key = "holomotion/scripts/weave_hoi/lift/weave_rewards.py"
    parent[key], current[key] = "unchanged", "wrong"
    details = dict(
        task="weave_lift",
        joint=True,
        reference={},
        weave_sha="",
        control_scale=[],
        control_offset=[],
    )
    with pytest.raises(ValueError, match="Unreviewed"):
        recovery.validate_resume(
            {"specification": dict(details, source_sha256=parent)},
            dict(details, source_sha256=current),
        )
