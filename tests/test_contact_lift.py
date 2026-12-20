"""Single-point contact geometry and signed real/imagined transfer."""

import json

import pytest
import torch

from holomotion.scripts.weave_hoi.inputs import DATA
from holomotion.scripts.weave_hoi.lift import transfer
from holomotion.scripts.weave_hoi.lift.dynamics import points, rows
from holomotion.scripts.weave_hoi.lift.reference import ROBOT, WINDOW, Clip
from holomotion.scripts.weave_hoi.lift.transfer import (
    Transfer,
    accumulate,
    penalties,
    teachers,
)
from holomotion.src.env.reference_tracking.rotations import (
    mat_to_quat,
    quat_to_mat,
    so3_exp,
)


@pytest.mark.parametrize(
    "score,stop",
    [
        (158 / 4096, True),
        (3276 / 4096, True),
        (0.8, False),
        (3277 / 4096, False),
    ],
)
def test_solo_10k_gate(score, stop, monkeypatch):
    from holomotion.scripts.weave_hoi.lift.native import solo_stop

    assert solo_stop(23, 0.0, agents=1, joint=True) is None
    assert solo_stop(20000, 0.0, agents=1, joint=True) is None
    assert solo_stop(10000, 0.0, agents=2, joint=False) is None
    solo = solo_stop(10000, score, agents=1, joint=False)
    assert bool(solo) is stop
    sent = []

    def broadcast(value, src):
        assert src == 0
        if sent:
            value.copy_(sent[0])
        else:
            sent.append(value.clone())

    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    assert solo_stop(10000, score, agents=1, joint=True) == solo
    assert solo_stop(10000, 1.0 - score, agents=2, joint=True) == solo


@pytest.fixture(scope="module")
def worker():
    if not ROBOT.exists() or not (DATA / "reference/train").exists():
        pytest.skip("Install the pinned WEAVE source and G1 training clip")
    return Transfer(Clip(1))


def test_resize_and_role_specific_box_points(worker):
    c = worker.c
    x, y, z = c.size
    wider = Transfer(Clip(1, size_m=(x, y + 0.1, z)))
    pair = Transfer(Clip(2))
    t = (
        worker.p.support.all(1) & (worker.p.normal[:, :, 1].abs() == 1).all(1)
    ).nonzero()[0, 0]
    assert worker.p.target.shape == (len(c.box), 2, 3)
    torch.testing.assert_close(
        wider.p.target[t] - worker.p.target[t], worker.p.normal[t] * 0.05
    )
    torch.testing.assert_close(
        pair.p.target[t] - worker.p.target[t],
        c.q.new_tensor([[pair.c.offset, 0.0, 0.0]] * 2),
    )
    # Both mirrored hands must report the same displacement in role axes.
    ft = t.reshape(1)
    pose = at_targets(pair.p, ft)
    offset = pair.p.offsets(pose, ft, pair.p.rot[ft])
    assert offset.abs().max() < 1e-6
    for k in (0, 1):
        shift = (wider.c.points - c.points)[
            t, 0, worker.p.ids[k]
        ] @ worker.p.rot[t]
        assert shift @ worker.p.normal[t, k] > 0.025
    assert c.mass == pair.c.mass == wider.c.mass
    for p in (worker.p, wider.p, pair.p):
        distance = (p.target.abs() - c.q.new_tensor(p.c.size) / 2).amax(-1)
        torch.testing.assert_close(
            distance, torch.zeros_like(distance), atol=1e-7, rtol=0
        )


def at_targets(p, t):
    s = p.c.states[t].clone()
    local = p.target[t][..., None, :, :] * p.role[:, None, :]
    world = local @ p.rot[t].transpose(-1, -2).unsqueeze(-3)
    points(rows(s))[..., p.ids, :] = world + s[..., None, None, :3]
    rows(s)[..., -12:] = 3
    return s


def test_geometry_uses_current_box_tf_only(worker):
    p = worker.p
    t = torch.tensor([176, 177])
    s = at_targets(p, t)
    expected = torch.zeros(2, 1, 2, 3)
    expected[:, 0, 0, 0] = 0.012
    points(rows(s))[:, 0, p.ids[0]] += p.rot[t, :, 0] * 0.012
    turn = so3_exp(torch.tensor([0.35, -0.2, 1.1]))
    shift = torch.tensor([0.4, -0.4, 1.1])
    s[:, :3] = s[:, :3] @ turn.T + shift
    s[:, 3:7] = mat_to_quat(turn @ p.rot[t])
    sites = points(rows(s))
    sites.copy_(sites @ turn.T + shift)
    # No other finger, force, or joint-angle value can move either point.
    sites[..., 0, :] += 5
    rows(s)[..., 13:66] = 0
    rows(s)[..., -12:] = 0
    torch.testing.assert_close(
        p.offsets(s, t, quat_to_mat(s[:, 3:7])), expected, atol=5e-7, rtol=0
    )


def test_relative_drift_excludes_reference_and_release(worker):
    p = worker.p
    valid = (
        p.support[1:, 0]
        & p.support[:-1, 0]
        & (p.normal[1:, 0] == p.normal[:-1, 0]).all(-1)
    )
    t = (valid.nonzero()[0, 0] + 1).reshape(1, 1)
    start, end = at_targets(p, t[0] - 1), at_targets(p, t)
    values, _, _ = p.transitions(start, end, t)
    assert values.abs().max() < 1e-5
    points(rows(end))[..., 0, p.ids[0], :] += 0.01 * p.rot[t, :, 0]
    values, _, _ = p.transitions(start, end, t)
    torch.testing.assert_close(
        values[0, 0, 1],
        torch.tensor([0.5, 0.0, 0.0, 0.5, 0.0, 0.0]),
        atol=1e-5,
        rtol=0,
    )
    rows(end)[..., -12:] = 0
    assert not p.transitions(start, end, t)[0][..., 1:, 3:].any()
    release = torch.tensor([[350]])
    assert not p.transitions(
        p.c.states[release[0] - 1], p.c.states[release], release
    )[1][..., 1:].any()


def test_negative_only_corrects_matching_error_and_terminal_is_not_positive(
    worker,
):
    bank = torch.zeros_like(worker.bank)
    t = torch.tensor([[180, 181, 182]])
    samples = torch.zeros((1, 3, 3, 6))
    samples[0, :, 1, 0] = torch.tensor([3.0, 0.0, 2.0])
    mask = torch.ones_like(samples[..., 0], dtype=torch.bool)
    contact = mask.clone()
    contact[0, 0, 1] = False
    accumulate(
        bank[0],
        t,
        samples,
        mask,
        contact,
        torch.tensor([[1.0, 1.0, 0.0]]),
        torch.tensor([[0.0, 1.0, 0.0]]),
    )
    peer = teachers(bank, torch.zeros_like(bank[0]))
    # The failure can't be positive. Later samples must be masked.
    assert not peer[:, 181:183].any()
    actor = samples.clone()
    actor[0, :, 1, 0] = torch.tensor([1.0, -1.0, 0.0])
    actor.requires_grad_()
    pos, neg = penalties(actor, mask, peer[:, t * 0 + 180])
    assert not pos.any()
    (grad,) = torch.autograd.grad(neg.sum(), actor)
    assert grad[0, 0, 1, 0] > 0 and not grad[:, 1:].any()


def test_optimism_does_not_outvote_physics(worker):
    bank = torch.zeros_like(worker.bank)

    def add(src, n, err, *, grasp):
        t = torch.arange(178, 181)[:, None].expand(3, n)
        samples = torch.zeros((3, n, 3, 6))
        samples[..., 0] = err
        mask = torch.ones_like(samples[..., 0], dtype=torch.bool)
        touch = mask.clone()
        touch[..., 1:] = grasp
        accumulate(
            bank[src],
            t,
            samples,
            mask,
            touch,
            torch.ones_like(t).float(),
            torch.zeros_like(t),
        )

    add(transfer.PHYSX, 2, 3.0, grasp=False)
    add(transfer.IMAGINED, 4096, 0.0, grasp=True)
    peer = teachers(bank, bank[0])
    assert not peer[transfer.IMAGINED, 180, :, 0].any()
    assert (peer[transfer.PHYSX, 180, :, 8] == 1).all()
    add(transfer.PHYSX, 2, 0.5, grasp=True)
    peer = teachers(bank, bank[0])
    assert (peer[transfer.IMAGINED, 180, :, 0] > 0).all()
    assert (
        peer[transfer.IMAGINED, 180, :, 0] < peer[transfer.PHYSX, 180, :, 0]
    ).all()


def test_contact_quality_per_scene_before_role_pooling(worker):
    # An ideal-looking box supported on just one end cannot teach a lift.
    t = torch.tensor([[179], [180], [181]])
    active = torch.ones(3, 1, 5, dtype=torch.bool)
    touch = active.clone()
    x = torch.zeros(3, 1, 5, 6)
    x[..., 2, 0] = 3
    live = torch.ones_like(t, dtype=x.dtype)
    bank = worker.bank.new_zeros(worker.bank.shape[1:])
    touch[-1, 0, 4] = False
    accumulate(bank, t, x, active, touch, live, 1 - live)
    assert not bank[..., 2].any()
    assert not bank[..., 10].any()  # Unusual position alone is not a drop.
    touch[-1] = True
    touch[1, 0, 4] = False  # Allow a single intermittent force reading.
    accumulate(bank, t, x, active, touch, live, 1 - live)
    assert bank[181, :, 2].tolist() == [1, 2, 1]
    assert not bank[..., 10].any()


def test_only_stable_supporting_hands_share_force(worker):
    bank = torch.zeros_like(worker.bank)
    t = torch.arange(179, 182)[:, None]
    x = torch.zeros(3, 1, 5, 6)
    # Far from thumb anchors, with actual pressure and good box tracking.
    x[..., 1:, 0] = 4
    live = torch.ones(3, 1)
    active = torch.ones(3, 1, 5, dtype=torch.bool)
    touch = active.clone()
    touch[..., 2] = False
    force = torch.tensor([0.8, 0.0, 0.6, 1.0]).expand(3, 1, -1)
    accumulate(bank[0], t, x, active, touch, live, 1 - live, force=force)
    peer = teachers(bank, torch.zeros_like(bank[0]))
    # Same hand pooled across roles. Do not repeat the box or count a
    # missing hand as a zero pressure donor.
    assert not peer[:, :181, ..., -2:].any()
    torch.testing.assert_close(
        peer[0, 181, :, -1], torch.tensor([0.0, 0.7, 1.0])
    )
    assert peer[0, 181, :, -2].tolist() == [0.0, 1.0, 1.0]
    assert not peer[1, 181, :, -2:].any()
    # If the other role loses both hands, no one can teach a strong grip.
    touch[-1, 0, 3:] = False
    bank.zero_()
    accumulate(bank[0], t, x, active, touch, live, 1 - live, force=force)
    assert not teachers(bank, bank[0])[..., -2:].any()


def test_rare_strong_grasp_cannot_override_typical_support(worker):
    bank = torch.zeros_like(worker.bank)
    # Good contacts average 5 N, but only 2 out of 10 real ones hold.
    bank[:, 181, 1, 0] = 10
    bank[0, 181, 1, -3:] = 2
    bank[1, 181, 1, -3:] = 10
    own = bank[0].clone()
    own[181, 1, -1] = 7
    peer = teachers(bank, own)
    assert not peer[..., -2].any()
    own[181, 1, -1] = 1
    peer = teachers(bank, own)
    torch.testing.assert_close(peer[:, 181, 1, -2].sum(), torch.tensor(0.1))
    # The model can still contribute if real donors have no coverage.
    bank[0].zero_()
    peer = teachers(bank, own)
    torch.testing.assert_close(peer[1, 181, 1, -2], torch.tensor(0.45))


def test_radius_uses_supporting_hands_even_far_from_marker(worker):
    bank = torch.zeros_like(worker.bank)
    t = torch.arange(179, 182)[:, None]
    values = torch.zeros(3, 1, 5, 6)
    values[..., 1:, 0] = torch.tensor([4.0, 5.0, -6.0, -7.0])
    values[..., 1:, 3] = 0.5
    active = torch.ones(3, 1, 5, dtype=torch.bool)
    touch = active.clone()
    touch[..., 2] = False
    live = torch.ones_like(t).float()
    force = torch.tensor([0.8, 0.0, 0.6, 1.0]).expand(3, 1, -1)

    def collect():
        bank.zero_()
        accumulate(
            bank[0], t, values, active, touch, live, 1 - live, force=force
        )
        return teachers(bank, bank[0])

    peer = collect()
    assert not peer[..., -2].any()  # No force advantage is needed.
    assert not peer[:, :181, ..., -4:-2].any()
    assert not peer[1, ..., -4:-2].any()
    torch.testing.assert_close(
        peer[0, 181, :, -4:-2],
        torch.tensor([[0.0, 0.0], [1.0, 5.0], [1.0, 7.0]]),
    )
    touch[-1, :, 3:] = False
    assert not collect()[..., -4:-2].any()
    touch[-1] = True
    values[-1, :, 0, 0] = 1.6
    assert not collect()[..., -4:-2].any()
    values[-1, :, 0, 0] = 0
    live[-1] = 0
    assert not collect()[..., -4:-2].any()


def test_radius_corrects_only_excess_for_sliding_or_lost_hands(worker):
    samples = torch.zeros(4, 1, 3, 6)
    samples[..., 0, 0] = 3  # Poor tracking alone cannot override a solid grip.
    samples[..., 1, 0] = 8
    samples[..., 2, 1] = -8
    samples[1, :, 2, 3] = 1.1
    samples[2, :, 1, 0] = 7  # Exactly 4 cm beyond a 10 cm stable grasp.
    samples.requires_grad_(True)
    active = torch.ones(4, 1, 3, dtype=torch.bool)
    touch = active.clone()
    touch[1:, :, 1] = False
    active[-1, :, 1] = False
    peer = teachers(worker.bank, worker.bank[0])[:, :4, None].clone()
    peer[0, ..., -4:-2] = torch.tensor([1.0, 5.0])
    loss = transfer.grip_excess(samples, active, touch, peer)
    torch.testing.assert_close(
        loss[0, :, 0], torch.tensor([0.0, 0.5, 0.0, 0.0])
    )
    assert not loss[1].any()
    (g,) = torch.autograd.grad(loss.sum(), samples)
    assert g.count_nonzero() == 2
    assert g[1, 0, 1, 0] > 0 and g[1, 0, 2, 1] < 0


def test_radius_applies_survival_and_counts_sources(worker):
    w = Transfer(worker.c)
    w.peer = teachers(w.bank, w.bank[0])
    w.peer[1, :, 1:, -4:-2] = torch.tensor([0.5, 5.0])
    t = torch.tensor([180, 350, 180])
    start = at_targets(w.p, t - 1)
    end = at_targets(w.p, t)
    rows(end)[..., -12:] = 0
    points(rows(end))[..., w.p.ids, :] += 0.16 * w.p.rot[t, None, None, :, 0]
    live = torch.tensor([[0.5, 1.0, 0.0]])
    loss = w((start,), (end,), t - 1, live, 1 - live)
    expected = 0.5 * 0.5 * 0.5 * transfer.RECIPE["radius"]
    torch.testing.assert_close(loss, torch.tensor([expected, 0.0, 0.0]))
    stats = w.summary()
    assert stats["radius_used"] == stats["imagined_used"] == 1
    assert stats["positive_used"] == 1 and stats["physx_used"] == 0
    assert stats["radius_loss"] == pytest.approx(expected / 3, rel=1e-5)


def test_force_stops_at_saturation_and_on_release(worker):
    c = worker.c
    scene = c.states[178:181, None].clone()
    r = rows(scene)
    r[..., -12:] = 0
    r[..., -12] = torch.tensor([1.5, 8.0, 0.25])[:, None, None]
    r[..., -1] = 4.0  # Within 1 N of the peer, no penalty.
    scene.requires_grad_(True)
    strength = transfer.hand_strength(scene)
    torch.testing.assert_close(
        strength[:, 0, 0], torch.tensor([0.3, 1.0, 0.05])
    )
    target = teachers(worker.bank, worker.bank[0])[:, :3, None].clone()
    target[0, ..., -2:] = torch.tensor([1.0, 0.9])
    active = torch.ones(3, 1, 3, dtype=torch.bool)
    active[-1, :, 1:] = False
    loss = transfer.force_deficit(strength, active, target)
    (g,) = torch.autograd.grad(loss.sum(), scene)
    assert g.count_nonzero() == 1 and rows(g)[0, 0, 0, -12] < 0
    assert not loss[1].any() and not loss[0, 1:].any()


def test_exchange_measures_grip_and_limits_box_gain_to_grasp(worker):
    w = Transfer(worker.c)
    peer = teachers(w.bank, w.bank[0])
    peer[0, :, 0, 0] = 1
    peer[1, :, 1:, -2:] = 1
    w.peer = peer
    t = torch.tensor([180, 350, 180])
    assert w.p.support[t[0]].all() and not w.p.support[t[1]].any()
    start = at_targets(w.p, t - 1)
    end = at_targets(w.p, t)
    rows(end)[..., -12:] = 0
    end[:, 0] += 0.05
    alive = torch.tensor([[1.0, 1.0, 0.0]])
    loss = w((start,), (end,), t - 1, alive, 1 - alive)
    box = 0.5 * transfer.RECIPE["positive"]
    grip = 0.8**2 * transfer.RECIPE["grip"]
    torch.testing.assert_close(
        loss, torch.tensor([4 * box + grip, box, 0.0]), atol=1e-6, rtol=0
    )
    stats = w.summary()
    assert stats["grip_used"] == stats["imagined_used"] == 1
    assert stats["physx_used"] == stats["positive_used"] == 2
    assert stats["grip_loss"] == pytest.approx(grip / 3)


def test_box_velocity_only_changes_grasp_pose_in_reference_axes(worker):
    p = worker.p
    t = torch.tensor([[180, 350]])
    end = at_targets(p, t)
    start = at_targets(p, t[0] - 1)
    raw, active, _ = p.transitions(start, end, t)
    assert not transfer.motion_error(p, end, t, raw, active).sub(raw).any()
    end[..., 7:10] += 0.5 * p.rot[t, :, 1]
    end[..., 10:13] -= 2 * p.rot[t, :, 2]
    end.requires_grad_(True)
    pred = transfer.motion_error(p, end, t, raw, active)
    expected = torch.zeros_like(raw)
    expected[0, 0, 0, 1] = 0.8
    expected[0, 0, 0, 5] = -0.8
    torch.testing.assert_close(pred - raw, expected, atol=1e-6, rtol=0)
    g = torch.autograd.grad(pred.square().sum(), end)[0]
    assert not g[0, 1].any()
    assert g[0, 0, 7:10] @ p.rot[180, :, 1] > 0
    assert g[0, 0, 10:13] @ p.rot[180, :, 2] < 0


def test_bad_pose_moving_toward_target_cannot_teach_a_grasp(worker):
    # A box 10 cm too low would be correct in 80 ms if its present
    # 1.25 m/s upward velocity error persisted. It is not correct now.
    w = Transfer(worker.c)
    t = torch.arange(178, 181)[:, None]
    end = at_targets(w.p, t)
    end[..., 2] -= 0.10
    end[..., 9] += 1.25
    start = at_targets(w.p, t[0] - 1)
    alive = torch.ones_like(t, dtype=end.dtype)
    w((start,), (end.flatten(0, 1),), t[0] - 1, alive, 1 - alive)
    remote = teachers(w.bank, torch.zeros_like(w.bank[0]))
    assert not remote[..., 0].any()
    assert not remote[..., -2].any()
    assert not remote[..., 8].any()


def test_stable_alternative_grasp_is_protected_in_receiver():
    x = torch.zeros(4, 1, 5, 6)
    active = torch.ones(4, 1, 5, dtype=torch.bool)
    touch = active.clone()
    x[..., 1:, 0] = 5.0  # 10 cm offset without sliding
    touch[1, 0, 2] = False
    x[2, 0, 3, 4] = 2.0
    x[3, 0, 0, 0] = 2.0  # Box is off target.
    mask = transfer.correction_mask(x, active, touch)
    assert mask[:, 0].int().tolist() == [
        [1, 0, 0, 0, 0],
        [1, 0, 1, 0, 0],
        [1, 0, 0, 1, 0],
        [1, 1, 1, 1, 1],
    ]
    active[..., 1:] = False
    assert not transfer.correction_mask(x, active, touch)[..., 1:].any()


def test_anchor_height_jacobian_matches_rotated_box(worker):
    w = Transfer(Clip(2))
    assert worker.height is None
    p = w.p
    t = torch.tensor([173, 205, 235, 270])
    # Perturb the reference in its own axes. Include translation and roll,
    # pitch, yaw, with opposite lever arms on the two ends.
    delta = torch.tensor([0.001, -0.002, 0.001, 0.003, -0.001, 0.002])
    rot = p.rot[t]
    anchors = (p.target[t, None] * p.role[None, :, None]).flatten(1, 2)
    d_rot = rot @ so3_exp(delta[None, 3:] * 0.2) - rot
    dz = (anchors * d_rot[:, None, 2, :]).sum(-1)
    dz = dz + (rot[:, 2] @ (delta[:3] * 0.05))[:, None]
    torch.testing.assert_close(w.height[t] @ delta, dz, atol=3e-7, rtol=0)
    assert (dz[:, :2] - dz[:, 2:]).abs().max() > 1e-4


def test_only_lower_required_anchors_follow_a_better_teacher():
    # Level box with two anchors on either side. Positive pitch lowers A.
    jac = torch.zeros(1, 6, 4, 6)
    jac[..., 2] = 0.05
    jac[..., :2, 4] = -0.04
    jac[..., 2:, 4] = 0.04
    values = torch.zeros(1, 6, 5, 6)
    values[..., 0, 4] = 2
    values[0, 4, 0, 2] = 2
    values.requires_grad_()
    active = torch.ones(1, 6, 5, dtype=torch.bool)
    active[0, 1, 1:3] = False
    peer = torch.zeros(2, 1, 6, 5, 19)
    peer[0, ..., 0, 0] = 1
    peer[0, 0, 2, 0, 1] = 3
    peer[0, 0, 3, 0, 0] = 0
    peer[0, 0, 5, 0, 4] = -1.4
    peer[0, 0, 5, 0, 1] = 1.4
    lag = transfer.height_deficit(jac, values, active, peer)
    assert lag.shape == (2, 1, 6)
    assert lag[0, 0, 0] > 0 and not lag[..., 1:].any()
    assert not lag[1].any()
    grad = torch.autograd.grad(lag.sum(), values)[0]
    assert grad[0, 0, 0, 2] < 0 and grad[0, 0, 0, 4] > 0
    assert not grad[0, 1:].any()


def test_paired_height_counts_imagined_donor_once_and_masks_dead(worker):
    w = Transfer(Clip(2))
    w.peer = w.bank.new_zeros(2, len(w.c.q), 5, 19)
    w.peer[1, :, 0, 0] = 0.5
    t = torch.tensor([205, 205, 355])
    start = w.c.states[t - 1]
    after = w.c.states[t].clone()
    after[:, 2] -= 0.12
    after.requires_grad_()
    live = torch.tensor([[0.5, 0.0, 1.0]])
    loss = w((start,), (after,), t - 1, live, 1 - live)
    summary = w.summary()
    assert summary["height_used"] == 1
    expected = 0.5 * 0.5 * 1.5 * transfer.RECIPE["paired_height"]
    assert summary["height_loss"] == pytest.approx(expected / 3, abs=1e-6)
    g = torch.autograd.grad(loss.sum(), after)[0]
    assert g[0, 2] < 0 and torch.isfinite(g).all()
    assert not g[1].any()


def test_reset_cannot_lend_grasp_history(worker):
    w = Transfer(worker.c)
    for tick in (175, 176, 177, 178, 179, 180):
        frame = torch.tensor([tick])
        w.observe(
            dict(
                f=frame,
                s=at_targets(w.p, frame),
                s1=at_targets(w.p, frame + 1),
                term=frame == 177,
                done=frame == 177,
            )
        )
    assert w.bank[0, 176:182, 0, 2].tolist() == [0, 0, 0, 0, 0, 1]
    w.reset()
    assert w.grip_history is None


def test_reset_endpoints_resume_and_report(worker, monkeypatch, tmp_path):
    from holomotion.scripts.weave_hoi.contact_status import report

    w = Transfer(worker.c)
    monkeypatch.setattr(transfer, "exchange", lambda packet: packet)
    f = torch.tensor([180, 378])
    tr = dict(
        f=f,
        s=w.c.states[f],
        s1=w.c.states[f + 1],
        term=torch.tensor([True, False]),
    )
    for _ in range(WINDOW):
        w.observe(tr)
    # A fall can't be a positive box donor. A clean final endpoint can.
    assert not w.peer[0, 181, 0, 0] and w.peer[0, 379, 0, 0] > 0
    w.observe(tr)
    record = w.state_dict()
    assert "risk" not in record
    clone = Transfer(w.c)
    clone.load_state_dict(record)
    assert clone.summary() == w.summary()
    assert clone.pending == 0 and clone.peer is None and not clone.bank.any()
    with pytest.raises(ValueError, match="Incompatible"):
        clone.load_state_dict(
            dict(record, recipe=dict(version="contact_risk_v1"))
        )
    folder = tmp_path / "solo"
    folder.mkdir()
    (folder / "progress.json").write_text(
        json.dumps(dict(physics_status=dict(exchange=w.summary())))
    )
    body = report(tmp_path)[0]
    assert "来自想象" in body and "风险权重" not in body
