"""HoloMotion SuperMimic applied to a free box and articulated G1s.

State layout per scene: box root (13), then one row per G1: root (13),
q (53), qd (53), observed keypoints (16 x 3), foot speed, support,
air time and qualified landing (2 each), finger normal force (12).
Only training diagnostics and supervision may read future measured states.
"""

import json
from time import perf_counter

import torch
import torch.nn.functional as F
from torch import nn

from holomotion.scripts.weave_hoi.inputs import DT
from holomotion.scripts.weave_hoi.lift.accelerate import Backward, apply_grad
from holomotion.scripts.weave_hoi.lift.collect import H
from holomotion.scripts.weave_hoi.lift.kinematics import Kinematics
from holomotion.scripts.weave_hoi.lift.reference import NAME
from holomotion.src.algo.supermimic.networks import WorldModel, mlp
from holomotion.src.env.reference_tracking.rotations import (
    mat_to_quat,
    quat_to_mat,
    so3_log,
)

WIDTH = 187


def rows(s):
    return s[..., 13:].unflatten(-1, (-1, WIDTH))


def points(r):
    return r[..., 119:167].unflatten(-1, (16, 3))


def contact(r):
    return r[..., -12:].unflatten(-1, (2, 6)).amax(-1) > 1.0


def quat(q):
    return q * torch.where(q[..., 0:1] < 0.0, -1.0, 1.0)


def parts(s):
    r = rows(s)
    return (
        s[..., :3],
        quat_to_mat(s[..., 3:7]),
        s[..., 7:10],
        s[..., 10:13],
        r[..., 13:66].flatten(-2),
        r[..., 66:119].flatten(-2),
    )


def feature(s, a):
    r = rows(s)
    obj = s[..., None, :3]
    rel = points(r) - obj[..., None, :]
    local = rel @ quat_to_mat(s[..., 3:7]).unsqueeze(-3)
    # Hand-box gap, orientation and control error generalize across opposite
    # grips. Local keypoints alone do not identify the supporting face.
    q = r[..., 13:66]
    drivers = torch.cat((q[..., :39], q[..., 43:44], q[..., 48:49]), -1)
    return torch.cat(
        (
            a - drivers,
            local[..., :12, :].abs().flatten(-2),
            r[..., :3] - obj,
            quat(r[..., 3:7]),
            r[..., 7:13],
            rel.flatten(-2),
            local[..., :12, :].flatten(-2),
            r[..., 167:173],
            r[..., -12:].clamp(0, 2) * 0.5,
        ),
        dim=-1,
    ).flatten(-2)


class Dynamics(nn.Module):
    def __init__(
        self, n, *, prediction_mode="state_delta", hidden=(512, 512, 512)
    ):
        super().__init__()
        self.n = n
        self.kin = Kinematics()
        self.core = WorldModel(
            num_joints=53 * n,
            action_dim=41 * n,
            context_dim=192 * n,
            prediction_mode=prediction_mode,
            hidden=hidden,
        )
        # Robot root, finger contact, force, foot speed and contact masks.
        # Positions and orientations follow the URDF, never a second head.
        self.extra = mlp(
            self.core.in_dim,
            [512, 512, 512],
            43 * n,
            act=nn.SiLU,
            layer_norm=True,
        )
        self.register_buffer(
            "root_scale",
            torch.tensor([0.025] * 3 + [0.025] * 4 + [0.35] * 3 + [0.8] * 3),
        )

    @torch.no_grad()
    def calibrate(self, s, a):
        self.core.in_norm.update(
            self.core.inputs(
                parts(s[:, 0]), a[:, 0].flatten(-2), feature(s[:, 0], a[:, 0])
            )
        )
        self.core.out_norm.update(
            self.core.targets(parts(s[:, 0]), parts(s[:, 1]))
        )

    def forward(self, s, action, with_body=False, *, targets=None):
        state_parts = parts(s)
        context = feature(s, action if targets is None else targets)
        a = action.flatten(-2)
        p, rotation, v, w, q, qd = self.core.step(state_parts, a, context)
        x = self.core.in_norm(self.core.inputs(state_parts, a, context))
        aux = self.extra(x).unflatten(-1, (self.n, 43))
        r = rows(s)
        root = (
            torch.cat((r[..., :3], quat(r[..., 3:7]), r[..., 7:13]), -1)
            + self.root_scale * aux[..., :13]
        )
        root = torch.cat(
            (
                root[..., :3],
                F.normalize(root[..., 3:7], dim=-1),
                root[..., 7:],
            ),
            -1,
        )
        joints = q.unflatten(-1, (self.n, 53))
        sites, body_p, body_r = self.kin(root, joints)
        logits = aux[..., 13:25]
        prob = logits.sigmoid()
        # Preserve the >1 N contact decision and learn strength up to 5 N.
        force = (
            2 * prob + 3 * (2 * prob - 1).relu() * aux[..., 25:37].sigmoid()
        )
        speed = F.softplus(aux[..., 37:39])
        support = aux[..., 39:41].sigmoid()
        grounded = aux[..., 41:43].sigmoid()
        elapsed = r[..., 171:173] + DT
        air = torch.where(grounded > 0.5, 0.0, elapsed)
        landing = grounded * (elapsed >= 0.3)
        robot = torch.cat(
            (
                root,
                joints,
                qd.unflatten(-1, (self.n, 53)),
                sites.flatten(-2),
                speed,
                support,
                air,
                landing,
                force,
            ),
            -1,
        )
        state = torch.cat(
            (p, mat_to_quat(rotation), v, w, robot.flatten(-2)), -1
        )
        if with_body:
            return state, (body_p, body_r)
        return state, torch.cat((logits, aux[..., 39:43]), -1)

    def rollout(self, s, a):
        predictions = []
        logits = []
        for step in a.unbind(1):
            s, finger_logits = self(s, step)
            predictions.append(s)
            logits.append(finger_logits)
        return torch.stack(predictions, 1), torch.stack(logits, 1)

    def loss(self, s, a):
        pred, logits = self.rollout(s[:, 0], a)
        truth = s[:, 1:]
        e = self.core.state_error(parts(pred), parts(truth))
        r, t = rows(pred), rows(truth)
        lbox = (e[..., :3] / 0.015).square().mean() + (
            e[..., 3:6] / 0.09
        ).square().mean()
        lvel = (e[..., 6:9] / 0.5).square().mean() + (
            e[..., 9:12] / 3.0
        ).square().mean()
        lbody = (e[..., 12 : 12 + self.n * 53] / 0.12).square().mean() + (
            e[..., 12 + self.n * 53 :] / 3.0
        ).square().mean()
        lroot = ((r[..., :3] - t[..., :3]) / 0.03).square().mean() + (
            (quat(r[..., 3:7]) - quat(t[..., 3:7])) / 0.08
        ).square().mean()
        lroot += ((r[..., 7:13] - t[..., 7:13]) / 1.5).square().mean()
        lsite = ((points(r) - points(t)) / 0.035).square().mean()
        feet = torch.cat((t[..., 169:171], (t[..., 171:173] == 0).float()), -1)
        lfeet = F.binary_cross_entropy_with_logits(logits[..., 12:], feet)
        lfeet += (r[..., 167:169] - t[..., 167:169]).square().mean()
        lforce = (
            ((r[..., -12:] - t[..., -12:].clamp(0, 5)) / 5).square().mean()
        )
        logits = logits[..., :12]
        lfinger = F.binary_cross_entropy_with_logits(
            logits, (t[..., -12:] > 1.0).float()
        )
        lhand = F.binary_cross_entropy_with_logits(
            logits.unflatten(-1, (2, 6)).amax(-1), contact(t).float()
        )
        prob = logits.unflatten(-1, (2, 6)).amax(-1).sigmoid()
        truth = contact(t).float()
        dice = 1 - 2 * (prob * truth).sum() / (
            prob.sum() + truth.sum()
        ).clamp_min(1.0)
        return (
            lbox
            + 0.25 * lvel
            + 0.35 * lbody
            + 0.45 * lroot
            + lsite
            + 0.5 * lfeet
            + 2 * lforce
            + 2 * lfinger
            + 3 * lhand
            + dice
        )


def f1(a, b):
    return float(2 * (a & b).sum() / (a.sum() + b.sum()).clamp_min(1))


@torch.no_grad()
def validate(net, held):
    out = []
    angles = []
    expected = []
    actual = []
    response = []
    walk = []
    for s, a, _frame, _ms, idx in held:
        pred, _ = net.rollout(s[:, 0], a)
        target = s[:, 1:]
        mask = _frame < 140
        u, v = rows(pred[mask, -1]), rows(target[mask, -1])
        walk.append((u, v))
        out.append((pred[..., :3] - target[..., :3]).norm(dim=-1) * 100.0)
        angles.append(
            torch.rad2deg(
                so3_log(
                    quat_to_mat(pred[..., 3:7]).transpose(-1, -2)
                    @ quat_to_mat(target[..., 3:7])
                ).norm(dim=-1)
            )
        )
        expected.append(contact(rows(target)))
        actual.append(contact(rows(pred)))
        # Compare actual vs imagined displacement under a unilateral
        # intervention starting from an identical measured state.
        n = len(s) // 2
        swapped, _ = net.rollout(s[:n, 0], a[n:])
        diff = target[n:, -1, :3] - target[:n, -1, :3]
        estimate = swapped[:, -1, :3] - pred[:n, -1, :3]
        paired = ((s[:n, 0, :3] - s[n:, 0, :3]).norm(dim=-1) < 0.002) & (
            diff.norm(dim=-1) > 0.01
        )
        response.append(
            dict(
                robot=idx,
                count=int(paired.sum()),
                cosine=float(
                    F.cosine_similarity(estimate[paired], diff[paired]).mean()
                )
                if paired.any()
                else 0.0,
            )
        )
    s = torch.cat([x[0] for x in held])
    f = torch.cat([x[2] for x in held])
    p, r, y, h = map(torch.cat, (out, angles, expected, actual))
    touch = y.flatten(2).any(2)
    masks = {
        "all": f >= 0,
        "approach": f < 140,
        "onset": (f >= 140) & (f < 170),
        "lift": (f >= 170) & (f <= 325),
        "continuous": touch.all(1),
        "moving_contact": touch.any(1)
        & ((s[:, -1, :3] - s[:, 0, :3]).norm(dim=-1) > 0.01),
    }
    stats = {
        k: dict(
            count=int(mask.sum()),
            cm=float(p[mask, -1].mean()),
            deg=float(r[mask, -1].mean()),
            hand_f1=f1(h[mask], y[mask]),
        )
        for k, mask in masks.items()
        if mask.any()
    }
    u, v = (torch.cat(parts) for parts in zip(*walk, strict=True))
    motion = dict(
        count=len(u),
        pelvis_cm=float((u[..., :3] - v[..., :3]).norm(dim=-1).mean() * 100),
        ankle_cm=float(
            (points(u)[..., 13::2, :] - points(v)[..., 13::2, :])
            .norm(dim=-1)
            .mean()
            * 100
        ),
        support_f1=f1(u[..., 169:171] > 0.5, v[..., 169:171] > 0.5),
        speed_mae=float((u[..., 167:169] - v[..., 167:169]).abs().mean()),
    )
    score = stats.get("moving_contact", {})
    ok = (
        score.get("count", 0) >= 128
        and score["cm"] <= 2.0
        and score["deg"] <= 5.0
        and score["hand_f1"] >= 0.85
        and all(t["count"] >= 64 and t["cosine"] > 0.25 for t in response)
        and {x["robot"] for x in response} == set(range(net.n))
        and motion["count"] >= 128
        and motion["pelvis_cm"] <= 3.0
        and motion["ankle_cm"] <= 5.0
        and motion["support_f1"] >= 0.80
    )
    return dict(
        metrics=stats, walk=motion, response=response, passes_dynamics=ok
    )


def train_step(net, opt, s, a):
    opt.zero_grad(set_to_none=True)
    loss = net.loss(s, a)
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return loss.detach()


def fit(args, agents):
    path = args.run / args.task
    torch.manual_seed(101)
    torch.cuda.set_device(args.device)
    torch.set_float32_matmul_precision("high")

    def dataset(file):
        return torch.load(
            path / file, map_location="cpu", weights_only=True, mmap=True
        )

    data = dataset("phys.pt")
    if data["motion"] != NAME or data["meta"]["agents"] != agents:
        raise ValueError("Training file mismatch")
    net = Dynamics(agents).to(args.device)
    if args.refine:
        more = dataset("extra.pt")
        prior = torch.load(
            path / "dynamics.pt", map_location=args.device, weights_only=True
        )
        if more["meta"] != data["meta"] or prior["meta"] != data["meta"]:
            raise ValueError("Reference changed during pretraining")
        net.load_state_dict(prior["state"])
        data["train"].extend(more["train"])
    if args.extended:
        if not args.refine:
            raise ValueError("Extended fitting requires a pretrained world")
        extended = dataset("extend.pt")
        if extended["meta"] != data["meta"]:
            raise ValueError("Extended data mismatch")
        data["train"].extend(extended["train"])
    # Keep reserved interventions entirely off the training device.
    s, a = (
        torch.cat([x[i].to(args.device) for x in data["train"]])
        for i in range(2)
    )
    held = [
        (x.to(args.device), y.to(args.device), f.to(args.device), ms, idx)
        for x, y, f, ms, idx in data["holdout"]
    ]
    for j in range(0 if args.refine else H):
        net.calibrate(s[:, j : j + 2], a[:, j : j + 1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0006, fused=True)
    backward = Backward(lambda x, y: (net.loss(x, y),), net)
    steps = args.steps
    start = perf_counter()
    best = (-1, 0.0)
    if args.refine:
        previous = prior["stats"]
        best = (
            int(previous["passes_dynamics"]),
            previous["metrics"]["moving_contact"]["hand_f1"],
        )
    base_lr = 0.00015 if args.refine else 0.0006
    for i in range(1, steps + 1):
        ix = torch.randint(len(s), (1024,), device=args.device)
        for group in opt.param_groups:
            group["lr"] = base_lr * (1 - 0.92 * i / steps)
        (loss,) = backward(s[ix], a[ix])
        apply_grad(net, opt)
        if i == 1 or i % 250 == 0 or i == steps:
            stats = validate(net, held)
            print(
                i,
                float(loss),
                round(perf_counter() - start, 1),
                stats,
                flush=True,
            )
            score = (
                int(stats["passes_dynamics"]),
                stats["metrics"]["moving_contact"]["hand_f1"],
            )
            if args.refine and score <= best:
                continue
            best = score
            torch.save(
                dict(
                    state=net.state_dict(),
                    meta=data["meta"],
                    step=i,
                    training_batches=len(data["train"]),
                    stats=stats,
                ),
                path / "dynamics.pt",
            )
            (path / "dynamics.json").write_text(
                json.dumps(stats, indent=2, allow_nan=False)
            )
    print("FIT_COMPLETE", flush=True)
