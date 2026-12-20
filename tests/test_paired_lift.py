"""Verify the two G1 transitions on the pinned lift and native learner."""

from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from holomotion.scripts.weave_hoi.inputs import DATA
from holomotion.scripts.weave_hoi.lift.dynamics import rows
from holomotion.scripts.weave_hoi.lift.native import Lift, config
from holomotion.scripts.weave_hoi.lift.paired import task, world
from holomotion.scripts.weave_hoi.lift.paired.task import (
    PairedLearner,
    PairedLift,
)
from holomotion.scripts.weave_hoi.lift.paired.world import (
    PairedWorld,
    _body,
    _root,
)
from holomotion.scripts.weave_hoi.lift.reference import ROBOT, Clip
from holomotion.scripts.weave_hoi.lift.supermimic import LiftLearner, LiftMDP
from holomotion.scripts.weave_hoi.lift.task import matrix
from holomotion.src.algo.supermimic.learner import ReferenceLearner
from holomotion.src.algo.supermimic.networks import WorldModel


@pytest.mark.parametrize("agents", [1, 2])
def test_separate_replay_preserves_10k_optimizer_snapshots(tmp_path, agents):
    cfg = config(tmp_path, "cuda:0", max_vector_steps=10_000)
    folder = tmp_path / "full"
    folder.mkdir()
    assert cfg.max_vector_steps == cfg.evaluate_steps == 10_000
    assert cfg.checkpoint_steps == 2000
    worker = (
        PairedLift(rolling_replay=True, replay_dir=folder)
        if agents == 2
        else Lift(1, True, True, replay_dir=folder)
    )
    for step in range(0, 10001, 2000):
        label = f"step_{step:07d}" if step else "initial"
        path = tmp_path / f"checkpoint_{label}.pt"
        bundle = dict(
            step=step, replay=dict(size=step), pi=torch.tensor([step])
        )
        worker.checkpoint_writer(path, bundle)
        saved = torch.load(path, weights_only=True)
        assert saved["pi"].item() == step
        if step:
            assert "replay" not in saved
            assert (
                torch.load(
                    folder / "checkpoint_recovery.pt", weights_only=True
                )
                == bundle
            )
    worker.checkpoint_writer(tmp_path / "checkpoint_final.pt", bundle)
    assert (
        torch.load(folder / "checkpoint_final.pt", weights_only=True) == bundle
    )
    assert "replay" not in torch.load(
        tmp_path / "checkpoint_final.pt", weights_only=True
    )
    assert not (folder / "checkpoint_recovery.pt").exists()
    assert len(list(tmp_path.glob("checkpoint_step_*.pt"))) == 5


@pytest.mark.parametrize("agents", [1, 2])
def test_staging_keeps_full_recovery_and_snapshots(tmp_path, agents):
    staging = tmp_path / "staging"
    staging.mkdir()
    task = (
        PairedLift(rolling_replay=True, replay_staging=staging)
        if agents == 2
        else Lift(1, True, True, staging)
    )
    recovery = tmp_path / "checkpoint_recovery.pt"
    for label in ("initial", "step_0002000", "step_0004000", "final"):
        path = tmp_path / f"checkpoint_{label}.pt"
        bundle = dict(marker=label, replay={"size": 0})
        task.checkpoint_writer(path, bundle)
        assert path.is_file() and not path.is_symlink()
        result = torch.load(path, weights_only=True, mmap=True)
        assert result["marker"] == label
        if label.startswith("step"):
            assert "replay" not in result
            assert not recovery.is_symlink()
            assert torch.load(recovery, weights_only=True, mmap=True) == bundle
        else:
            assert result == bundle and not recovery.exists()
        assert not list(staging.iterdir())
    assert len(list(tmp_path.glob("checkpoint_step_*.pt"))) == 2


def test_interrupted_replay_copy_keeps_readable_checkpoint(
    tmp_path, monkeypatch
):
    from holomotion.scripts.weave_hoi.lift.paired import storage

    staging = tmp_path / "staging"
    staging.mkdir()
    task = PairedLift(rolling_replay=True, replay_staging=staging)
    recovery = tmp_path / "checkpoint_recovery.pt"
    torch.save({"step": 2000}, recovery)
    bundle = dict(step=4000, replay={"size": 0})
    publish = storage._publish

    def fail_replay(source, dest):
        if dest == recovery:
            raise OSError("interrupted")
        publish(source, dest)

    monkeypatch.setattr(storage, "_publish", fail_replay)
    with pytest.raises(OSError, match="interrupted"):
        task.checkpoint_writer(tmp_path / "checkpoint_step_0004000.pt", bundle)
    assert torch.load(recovery, weights_only=True, mmap=True) == bundle


@pytest.fixture(scope="module")
def mdp():
    if not ROBOT.exists() or not (DATA / "reference/train").exists():
        pytest.skip("Pinned WEAVE clip unavailable")
    task = PairedLift.mdp_type(Clip(2), torch.zeros(41))
    task.pelvis_com = torch.tensor([[0.0, 0.0, -0.07603006]] * 2)
    return task


def packed(mdp, f):
    return torch.cat(
        (mdp.c.states[f], torch.zeros(*f.shape, 2), f[..., None]), -1
    )


def test_facing_observations_rotate_roles_and_box_axes(mdp):
    from holomotion.src.env.reference_tracking.rotations import quat_to_mat

    c = mdp.c
    assert Lift.mdp_type is LiftMDP and type(mdp) is task.FacingMDP
    assert PairedLift(joint=False).mdp_type is type(mdp)
    original = LiftMDP(c, torch.zeros(41))
    f = torch.tensor([[10, 165], [200, 270]])
    s = (c.states[f] + 0.01 * torch.randn_like(c.states[f])).requires_grad_()
    a = torch.randn(2, 2, 82, requires_grad=True)

    def observed(m):
        return m.obs((s,), a, None, f).view(2, 2, 2, -1)

    before, after = observed(original), observed(mdp)
    torch.testing.assert_close(before[:, :, 0], after[:, :, 0])
    world, local = before[:, :, 1], after[:, :, 1]
    d = torch.diag(torch.tensor([-1.0, -1.0, 1.0]))
    for i in (0, 19):
        torch.testing.assert_close(
            local[..., i : i + 3], world[..., i : i + 3] @ d
        )
        old = world[..., i + 3 : i + 12].reshape(2, 2, 3, 3)
        rotated = d @ old @ d if i == 0 else d @ old
        torch.testing.assert_close(
            local[..., i + 3 : i + 12], rotated.flatten(-2)
        )
        for j in (i + 12, i + 15):
            torch.testing.assert_close(
                local[..., j : j + 3], world[..., j : j + 3] @ d
            )
    torch.testing.assert_close(local[..., 18], world[..., 18])
    torch.testing.assert_close(local[..., 37:143], world[..., 37:143])
    torch.testing.assert_close(
        local[..., 143:191],
        (world[..., 143:191].unflatten(-1, (16, 3)) @ d).flatten(-2),
    )
    torch.testing.assert_close(local[..., 191:], world[..., 191:])
    for x in torch.autograd.grad(after.square().mean(), (s, a)):
        assert torch.isfinite(x).all() and x.norm() > 0
    goals = [m.goal(f, 4).view(2, 2, 2, 4, 50) for m in (original, mdp)]
    torch.testing.assert_close(goals[0][:, :, 0], goals[1][:, :, 0])
    old, new = [g[:, :, 1] for g in goals]
    torch.testing.assert_close(new[..., :41], old[..., :41])
    torch.testing.assert_close(new[..., 41:44], old[..., 41:44] @ d)
    torch.testing.assert_close(
        quat_to_mat(new[..., 44:48]), d @ quat_to_mat(old[..., 44:48]) @ d
    )
    torch.testing.assert_close(new[..., 48:], old[..., 48:])


def test_incompatible_actor_axes_reject_old_co_checkpoints():
    paired = {"architecture": task.ARCHITECTURE}
    with pytest.raises(ValueError, match="Incompatible co-lift"):
        PairedLift().validate_resume(
            {"specification": {"paired_world": paired}},
            {"paired_world": paired, "actor_frame": task.ACTOR_FRAME},
        )


def test_native_contract_and_version(tmp_path):
    cfg = config(tmp_path, "cuda:0")
    assert cfg.num_envs == cfg.pi_batch == cfg.pi_microbatch == 4096
    assert cfg.training_cuda_graph and cfg.compile
    assert (cfg.wm_window, cfg.horizon) == (8, 24)
    assert (
        cfg.max_vector_steps,
        cfg.checkpoint_steps,
        cfg.evaluate_steps,
    ) == (30000, 2000, 10000)
    assert Lift(1, True).learner_type is LiftLearner
    for joint in (True, False):
        task = PairedLift(joint=joint)
        assert task.agents == 2 and task.learner_type is PairedLearner
        for method in ("wm_update", "policy_update", "_wm_rollout"):
            assert getattr(task.learner_type, method) is getattr(
                ReferenceLearner, method
            )
        files = task.sources(Path(__file__).resolve().parents[1])
        assert {"world.py", "task.py", "__main__.py"} <= {
            p.name for p in files if p.parent.name == "paired"
        }
        with pytest.raises(ValueError, match="Incompatible co-lift"):
            task.validate_resume({"specification": {}}, {"paired_world": {}})


def test_link_velocity_and_quaternion_sign(mdp):
    s = mdp.c.states[::11]
    r = rows(s)
    p, rot, v, w, *_ = _body(r, mdp.pelvis_com)
    assert (v - r[..., 7:10]).abs().max() > 0.001
    recovered = _root(p, rot, v, w, mdp.pelvis_com)
    torch.testing.assert_close(matrix(recovered), matrix(r))
    torch.testing.assert_close(recovered[..., 7:13], r[..., 7:13])
    wm = PairedWorld(mdp, mdp.pelvis_com, hidden=(32, 32))
    other = s.clone()
    rows(other)[..., 3:7].neg_()
    a = torch.randn(len(s), 82)
    torch.testing.assert_close(
        wm.inputs((s,), a, None), wm.inputs((other,), a, None)
    )
    torch.testing.assert_close(
        wm.state_error((s,), (other,)), torch.zeros(len(s), 248)
    )


@pytest.mark.parametrize("role", [0, 1])
def test_approach_isolation_and_contact_gradients(mdp, role):
    torch.manual_seed(1729)
    wm = PairedWorld(mdp, mdp.pelvis_com, hidden=(64, 64))
    assert all(isinstance(b, WorldModel) for b in wm.bodies)
    assert not set(wm.bodies[0].parameters()) & set(wm.bodies[1].parameters())
    # The native velocity output layers start at zero. Exercise the learned
    # path with nonzero weights so the isolation check cannot pass vacuously.
    for net in (wm.bodies[0].net, wm.bodies[1].net, wm.box_head):
        torch.nn.init.normal_(net[-1].weight, std=0.01)
    wm.requires_grad_(False)
    state = mdp.unpack_state(packed(mdp, torch.tensor([0, 180])))
    a = torch.randn(2, 82, requires_grad=True)
    changed = a.detach().clone().reshape(2, 2, 41)
    changed[:, role] += 0.5
    first = wm.step(state, a, None)
    second = wm.step(state, changed.flatten(1), None)
    pred = rows(first[0])
    alt = rows(second[0])
    assert not torch.equal(pred[0, role, :119], alt[0, role, :119])
    assert torch.equal(pred[:, 1 - role], alt[:, 1 - role])
    assert torch.equal(first[0][0, :13], second[0][0, :13])
    grad = torch.autograd.grad(first[0][:, :3].sum(), a)[0].reshape(2, 2, 41)
    assert torch.isfinite(grad).all()
    assert grad[0].count_nonzero() == 0
    assert (grad[1].norm(dim=-1) > 0).all()
    # The partner responds to changes of the shared box one step later.
    nxt = rows(wm.step(first, a, None)[0])
    other = rows(wm.step(second, a, None)[0])
    assert torch.equal(nxt[0, 1 - role], other[0, 1 - role])
    assert not torch.equal(nxt[1, 1 - role], other[1, 1 - role])


def test_grasp_force_preserves_threshold_and_high_load_gradient():
    p = torch.tensor([0.0, 0.4, 0.5, 0.6, 0.9, 1.0])
    amp = torch.ones_like(p, requires_grad=True)
    f = world.load_prediction(p, amp)
    assert torch.equal(f > 1, p > 0.5)
    assert 5 < float(f[-1].detach()) < 100
    world.load_signal(f).sum().backward()
    assert torch.isfinite(amp.grad).all() and amp.grad[-1] > 0
    signal = world.load_signal(torch.tensor([5.0, 20.0, 40.0, 80.0]))
    assert (signal.diff() > 0).all()


def test_grasp_velocity_relative_to_rotating_box():
    p, rot = torch.tensor([[3.0, 1.0, 2.0]]), torch.eye(3)[None]
    v, w = torch.tensor([[1.0, -2.0, 0.0]]), torch.tensor([[0.0, 0.0, 1.0]])
    box = (p, rot, v, w)
    x = p[:, None, None] + 0.2 * torch.randn(1, 2, 12, 3)
    u = v[:, None, None] + torch.linalg.cross(
        w[:, None, None], x - p[:, None, None]
    )
    y = x + 0.02 * u
    y[:, 1, 6:, 2] += 0.01
    slip = world.relative_motion(box, x, y, 0.02)
    expected = torch.zeros(1, 2, 2, 3)
    expected[0, 1, 1, 2] = 0.5
    torch.testing.assert_close(slip, expected, atol=1e-5, rtol=0)


def test_grasp_observation_only_replaces_forces(mdp, monkeypatch):
    t = torch.tensor([[10, 155], [215, 240]])
    state = mdp.unpack_state(packed(mdp, t))
    forces = rows(state[0])[..., -12:]
    forces.copy_(torch.arange(12).float() * 3)
    a = torch.randn(2, 2, 82)
    old = mdp.obs(state, a, None, t).unflatten(-1, (2, -1))
    monkeypatch.setattr(mdp, "grasp_dynamics", True)
    new = mdp.obs(state, a, None, t).unflatten(-1, (2, -1))
    torch.testing.assert_close(old[..., :-54], new[..., :-54])
    torch.testing.assert_close(old[..., -42:], new[..., -42:])
    torch.testing.assert_close(old[..., -54:-42], forces.clamp_max(5) / 5)
    torch.testing.assert_close(new[..., -54:-42], world.load_signal(forces))


@pytest.mark.parametrize("grasp", [False, True])
def test_shared_world_agent_order_and_team_gradient(mdp, grasp):
    torch.manual_seed(1729)
    model = PairedWorld(
        mdp, mdp.pelvis_com, hidden=(64, 64), shared=True, grasp=grasp
    )
    assert len(model.bodies) == len(model.contact) == 1
    assert len(set(model.muon_hidden_layers())) == len(
        model.muon_hidden_layers()
    )
    # Use nonzero outputs just like a fitted world, including the box.
    for net in (model.bodies[0].net, model.box_head):
        torch.nn.init.normal_(net[-1].weight, std=0.01)
    model.requires_grad_(False)
    f = torch.tensor([0, 180, 190, 200])
    state = mdp.unpack_state(packed(mdp, f))
    after = mdp.unpack_state(packed(mdp, f + 1))
    a = torch.randn(4, 82, requires_grad=True)
    inp = model.inputs(state, a.detach(), None)
    model.in_norm.keep_variance_storage = (
        model.out_norm.keep_variance_storage
    ) = True
    model.in_norm.update(inp)
    model.out_norm.update(model.targets(state, after))
    body = model.bodies[0]
    assert body.in_norm.count == 8 and model.in_norm.count == 4
    assert model.box_in.count == 8 and model.box_out.count == 4
    assert model.out_norm.std().shape == (248,)
    torch.testing.assert_close(
        body.in_norm.mean, inp[:, : 2 * body.in_dim].reshape(8, -1).mean(0)
    )

    def swap(s):
        return torch.cat((s[:, :13], rows(s).flip(1).flatten(1)), -1)

    s, lost, frame, extra = state
    p = model.step(state, a, None)
    swapped = model.step(
        (swap(s), lost.flip(1), frame, extra),
        a.view(-1, 2, 41).flip(1).flatten(1),
        None,
    )
    torch.testing.assert_close(swap(p[0]), swapped[0])
    torch.testing.assert_close(p[1].flip(1), swapped[1])
    torch.testing.assert_close(p[3].flip(1), swapped[3])
    # Differentiate through two autoregressive steps. At approach the
    # other robot cannot move us. At grasp its action affects us via the box.
    two = model.step(p, torch.zeros_like(a), None)
    for i in (0, 1):
        loss = rows(two[0])[:, i, 7:10].sum()
        grad = torch.autograd.grad(loss, a, retain_graph=True)[0].view(
            -1, 2, 41
        )
        assert torch.isfinite(grad).all()
        assert not grad[0, 1 - i].any()
        assert (grad[1:, 1 - i].norm(dim=1) > 0).all()


@pytest.mark.parametrize(
    "shared,grasp", [(True, True), (True, False), (False, False)]
)
def test_native_world_update_and_restore(
    mdp, tmp_path, monkeypatch, shared, grasp
):
    monkeypatch.setattr(mdp, "shared_world", shared)
    monkeypatch.setattr(mdp, "grasp_dynamics", grasp)
    # Keep the actual Muon + Adam split, but use narrow hidden layers for
    # CPU hosts without BF16 matrix instructions. No simulator is started.
    narrow = (32, 32, 32)
    make_head = world._head
    monkeypatch.setattr(
        world, "_head", lambda n, out, hidden: make_head(n, out, narrow)
    )
    monkeypatch.setattr(
        task, "PairedWorld", partial(PairedWorld, hidden=narrow)
    )
    args = replace(
        config(tmp_path, "cuda:0"),
        device="cpu",
        compile=False,
        training_cuda_graph=False,
    )
    frames = torch.tensor([0, 15, 75, 144, 170, 205, 290, 345])[:, None]
    frames = frames + torch.arange(args.wm_window)
    batch = dict(
        s=packed(mdp, frames),
        s1=packed(mdp, frames + 1),
        a=mdp.c.command[frames].flatten(-2),
        xi=torch.empty(*frames.shape, 0),
        mask=torch.ones_like(frames, dtype=torch.float32),
    )
    batch["mask"][0, 2:] = 0
    buf = SimpleNamespace(
        size=len(frames), device="cpu", sample_windows=lambda *a, **kw: batch
    )
    learner = PairedLearner(args, mdp, mdp, buf)
    wm = learner.wm
    assert learner.ERR_FLOOR.shape == (248,)
    s, s1 = (mdp.unpack_state(batch[k].flatten(0, 1)) for k in ("s", "s1"))
    wm.in_norm.keep_variance_storage = True
    wm.out_norm.keep_variance_storage = True
    norms = (*wm.in_norm.norms, *wm.out_norm.norms)
    ptrs = [n.var.data_ptr() for n in norms]
    wm.in_norm.update(wm.inputs(s, batch["a"].flatten(0, 1), None))
    wm.out_norm.update(wm.targets(s, s1))
    for n in norms:
        agents = 2 if shared and n is not wm.box_out else 1
        assert n.count == frames.numel() * agents
    assert ptrs == [n.var.data_ptr() for n in norms]
    if shared:
        assert len(wm.bodies) == 1
    else:
        assert not torch.equal(*[b.in_norm.mean for b in wm.bodies])
    monitored = [b.net[-1].weight for b in wm.bodies] + [
        wm.box_head[-1].weight
    ]
    assert all(p.count_nonzero() == 0 for p in monitored)
    loss, err = learner.wm_update()
    assert torch.isfinite(loss + err)
    assert all(p.count_nonzero() > 0 for p in monitored)
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in wm.parameters()
    )
    assert all(p.grad is None for p in learner.pi.parameters())
    diag = PairedLift.diagnostics(learner, seed=1, horizon=args.wm_window)
    assert diag["valid"] == [8, 8, 7, 7, 7, 7, 7, 7]
    assert torch.tensor(diag["pelvis_deg"]).shape == (8, 2)
    assert len(diag["box_cm"]) == 8

    path = tmp_path / "world.pt"
    torch.save((wm.state_dict(), learner.opt_wm.state_dict()), path)
    model, optim = torch.load(
        path, weights_only=True, map_location="cpu", mmap=True
    )
    learner.wm_update()
    expected = [p.detach().clone() for p in monitored]
    wm.load_state_dict(model, strict=True)
    learner.opt_wm.load_state_dict(optim)
    learner.wm_update()
    for actual, target in zip(monitored, expected, strict=True):
        torch.testing.assert_close(actual, target, atol=0, rtol=0)

    # The trained dynamics must still pass policy gradients through the
    # shared actor's separate KV histories with frozen world parameters.
    wm.zero_grad(set_to_none=True)
    wm.requires_grad_(False)
    state = mdp.unpack_state(batch["s"][:, 0])
    frame = state[2]
    prev = batch["a"][:, 0]
    xi = batch["xi"][:, 0]
    goal = mdp.goal(frame, learner.K)
    obs = mdp.obs(state, prev, xi, frame)
    history = obs[:, None].expand(-1, learner.Hh, -1)
    learner.pi.begin_imagination(
        history, goal[:, None].expand(-1, learner.Hh, -1)
    )
    cache = learner.pi._imagined
    for _ in range(args.horizon):
        state, prev, history, frame, goal, cache = learner.imag_step(
            state,
            history,
            prev,
            frame,
            xi,
            xi,
            goal,
            torch.zeros_like(obs),
            cache,
        )
    assert torch.isfinite(state[0]).all()
    rows(state[0])[..., :3].square().mean().backward()
    assert all(p.grad is None for p in wm.parameters())
    grads = [p.grad for p in learner.pi.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(g.count_nonzero() > 0 for g in grads)
