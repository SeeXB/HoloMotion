"""Two G1 states and one shared rigid box, with optional tied dynamics."""

import torch
from torch import nn
from torch.nn import functional as F

from holomotion.scripts.weave_hoi.inputs import DT
from holomotion.scripts.weave_hoi.lift.dynamics import points, rows
from holomotion.scripts.weave_hoi.lift.kinematics import Kinematics
from holomotion.scripts.weave_hoi.lift.reference import LENGTH
from holomotion.scripts.weave_hoi.lift.task import matrix
from holomotion.src.algo.supermimic.networks import (
    RunningNorm,
    WorldModel,
    integrate_velocity_delta,
    mlp,
    run_mlp,
)
from holomotion.src.env.reference_tracking.mdp import invariant_features
from holomotion.src.env.reference_tracking.rotations import (
    mat_to_6d,
    mat_to_quat,
)


def _rotate(rotation, vector):
    return (rotation @ vector.unsqueeze(-1)).squeeze(-1)


def _box(s):
    empty = s[..., :0]
    return s[..., :3], matrix(s), s[..., 7:10], s[..., 10:13], empty, empty


def _body(r, com):
    # Isaac Lab root_state_w stores the pose of the link and the velocity
    # of its COM. SuperMimic integrates the velocity at the link origin.
    rot = matrix(r)
    w = r[..., 10:13]
    v = r[..., 7:10] - torch.linalg.cross(w, _rotate(rot, com))
    return r[..., :3], rot, v, w, r[..., 13:66], r[..., 66:119]


def _root(p, rot, v, w, com):
    v_com = v + torch.linalg.cross(w, _rotate(rot, com))
    return torch.cat((p, mat_to_quat(rot), v_com, w), dim=-1)


class _NormGroup:
    """Route native online statistic updates to disjoint per-input buffers."""

    def __init__(self, *norms):
        self.norms = norms
        self.widths = [n.mean.numel() for n in norms]

    @property
    def count(self):
        return self.norms[0].count

    @property
    def keep_variance_storage(self):
        return all(n.keep_variance_storage for n in self.norms)

    @keep_variance_storage.setter
    def keep_variance_storage(self, enabled):
        for norm in self.norms:
            norm.keep_variance_storage = enabled

    def update(self, x, **kwargs):
        for norm, values in zip(
            self.norms, x.split(self.widths, -1), strict=True
        ):
            norm.update(values, **kwargs)

    def std(self):
        return torch.cat([n.std() for n in self.norms])


def _head(width, output, hidden):
    return mlp(width, hidden, output, act=nn.SiLU, layer_norm=True)


class _TeamNorm(_NormGroup):
    """Fit one body normalizer from both G1s, keep box statistics separate."""

    def __init__(self, body, box, *, symmetric_box=False):
        super().__init__(body, box)
        self.symmetric_box = symmetric_box

    @property
    def count(self):
        # Native training reports the number of environment transitions.
        return self.norms[0].count / 2

    def update(self, x, **kwargs):
        body, box = self.norms
        agents, scene = x.split((2 * self.widths[0], self.widths[1]), -1)
        body.update(agents.reshape(-1, self.widths[0]), **kwargs)
        if self.symmetric_box:
            scene = _box_orders(scene)
        box.update(scene, **kwargs)

    def std(self):
        first, second = self.norms
        values = first.std()
        return torch.cat((values, values, second.std()))


def _box_orders(x):
    """Present both orders to one head. Preserve each end's signed leverage."""
    box = x[..., :13]
    a, b = x[..., 13:].chunk(2, -1)
    return torch.stack((x, torch.cat((box, b, a), -1)), -2)


def load_signal(force):
    """Compress contact forces in N without flattening the 5–80 N range."""
    return torch.log1p(force.clamp(0.0, 100.0)) / 3.0


def load_prediction(prob, amplitude):
    """Keep the 1 N decision at p=0.5, learn the magnitude in log space."""
    gain = (2 * prob - 1).relu().square()
    return torch.expm1(
        torch.log1p(2 * prob) + 3.5 * gain * amplitude.sigmoid()
    )


def relative_motion(box, current, predicted, dt):
    """Mean hand velocity relative to a box moving with its current twist.

    The endpoints are the G1 model's own FK outputs. In particular, no
    measured end state or reference enters this same-step box prediction.
    """
    p, rot, v, w = box[:4]
    lever = current - p[:, None, None]
    surface = v[:, None, None] + torch.linalg.cross(w[:, None, None], lever)
    velocity = (predicted - current) / dt - surface
    mean = velocity.unflatten(-2, (2, 6)).mean(-2)
    return mean @ rot[:, None]


class PairedWorld(nn.Module):
    """Each body sees only its own action/state and the current box.

    Nearby hands supply both action-conditioned inputs to a single box
    head. The resulting box is available to both bodies at the next step.
    The model never selects a motion frame or contact from the reference.
    """

    # Smooth proximity envelope in metres around the oriented box.
    FULL = 0.03
    OUTER = 0.15

    def __init__(
        self, mdp, com, *, hidden=(2048, 2048, 2048), shared=False, grasp=False
    ):
        super().__init__()
        if mdp.n != 2 or com.shape != (2, 3):
            raise ValueError(
                "Expected two G1s with one pelvis COM offset each"
            )
        if shared and not torch.allclose(com[0], com[1], atol=1e-6, rtol=0):
            raise ValueError(
                "Tied dynamics require identical G1 pelvis offsets"
            )
        self.shared = shared
        if grasp and not shared:
            raise ValueError("Grasp dynamics require shared G1 dynamics")
        self.grasp = grasp
        self.mdp = mdp
        self.kin = Kinematics()
        self.register_buffer("com", com.detach().clone())
        self.register_buffer("half_size", com.new_tensor(mdp.c.size) / 2)
        self.register_buffer(
            "active", torch.tensor(mdp.c.active, dtype=torch.long)
        )
        # PD error, foot state, contact envelope, 12 fingertips, 12 forces,
        # relative position, continuous orientation and relative twist.
        context = 41 + 6 + 1 + 36 + 12 + 3 + 6 + 6
        self.bodies = nn.ModuleList(
            WorldModel(
                hidden=hidden,
                num_joints=53,
                action_dim=41,
                context_dim=context,
                prediction_mode="velocity_integrator",
                control_dt=DT,
                control_substeps=4,
            )
            for _ in range(1 if shared else 2)
        )
        self.contact = nn.ModuleList(
            _head(body.in_dim, 30, [256, 256, 256]) for body in self.bodies
        )
        # One 6-DoF velocity increment in the current box frame. No second
        # box trajectory, and no unconstrained pelvis quaternion residual.
        width = 13 + 2 * self.bodies[0].in_dim
        # Static inputs use replay statistics. The optional per-agent
        # dynamic features below are bounded in physical units instead.
        dynamic = 2 * (36 + 6 + 12) if grasp else 0
        self.box_head = _head(width + dynamic, 6, [512, 512, 512])
        nn.init.zeros_(self.box_head[-1].weight)
        nn.init.zeros_(self.box_head[-1].bias)
        self.box_in = RunningNorm(width)
        self.box_out = RunningNorm(12, eps=1e-4)
        if shared:
            body = self.bodies[0]
            self.in_norm = _TeamNorm(
                body.in_norm, self.box_in, symmetric_box=True
            )
            self.out_norm = _TeamNorm(body.out_norm, self.box_out)
            return
        self.in_norm = _NormGroup(
            *(b.in_norm for b in self.bodies), self.box_in
        )
        self.out_norm = _NormGroup(
            *(b.out_norm for b in self.bodies), self.box_out
        )

    def muon_hidden_layers(self):
        nets = (
            [b.net for b in self.bodies] + list(self.contact) + [self.box_head]
        )
        return [
            layer
            for net in nets
            for layer in [m for m in net if isinstance(m, nn.Linear)][1:-1]
        ]

    def _features(self, s, action):
        r = rows(s)
        box = _box(s)
        p, rot, v, w, q, qd = _body(r, self.com)
        a = action.unflatten(-1, (2, 41))
        error = self.mdp.drive(a) - q.index_select(-1, self.active)
        local = (points(r)[..., :12, :] - box[0][:, None, None]) @ box[1][
            :, None
        ]
        gap = (
            (local.abs() - self.half_size)
            .relu()
            .norm(dim=-1)
            .amin(-1, keepdim=True)
        )
        t = ((self.OUTER - gap) / (self.OUTER - self.FULL)).clamp(0, 1)
        gate = t.square() * (3 - 2 * t)
        rt = rot.transpose(-1, -2)
        grip = torch.cat(
            (
                local.flatten(-2),
                load_signal(r[..., -12:])
                if self.grasp
                else r[..., -12:].clamp(0, 5) / 5,
                _rotate(rt, box[0][:, None] - p),
                mat_to_6d(rt @ box[1][:, None]),
                _rotate(rt, box[2][:, None] - v),
                _rotate(rt, box[3][:, None] - w),
            ),
            -1,
        )
        ctx = torch.cat((error, r[..., 167:173], gate, gate * grip), -1)
        bodies = (p, rot, v, w, q, qd)
        x = torch.cat((invariant_features(bodies), a, ctx), -1)
        bx = torch.cat((invariant_features(box), (gate * x).flatten(-2)), -1)
        return bodies, a, ctx, x, box, bx

    def inputs(self, state, action, xi):
        _, _, _, x, _, bx = self._features(state[0], action)
        return torch.cat((x.flatten(-2), bx), -1)

    def _deltas(self, fn, first, second):
        a, b = first[0], second[0]
        body = fn(_body(rows(a), self.com), _body(rows(b), self.com))
        return torch.cat((body.flatten(-2), fn(_box(a), _box(b))), -1)

    def targets(self, state, after):
        return self._deltas(WorldModel.targets, state, after)

    def state_error(self, predicted, truth):
        return self._deltas(WorldModel.state_error, predicted, truth)

    def _box_step(self, box, bx, motion=None):
        if motion is not None:
            # Swap whole roles, including their gate and lever arms. Both
            # evaluations feed a single integration of the shared box.
            normed = self.box_in(_box_orders(bx))
            ordered = torch.stack((motion, motion.flip(1)), 1).flatten(2)
            y = run_mlp(self.box_head, torch.cat((normed, ordered), -1)).mean(
                -2
            )
        elif self.shared:
            # Average increments before integrating one SE(3) trajectory.
            y = run_mlp(self.box_head, self.box_in(_box_orders(bx))).mean(-2)
        else:
            y = run_mlp(self.box_head, self.box_in(bx))
        delta = self.box_out.mean[6:12] + y * self.box_out.std()[6:12]
        body = self.bodies[0]
        p, rot, v, w, _, _ = integrate_velocity_delta(
            box, delta, body.control_dt, body.substep_coeff
        )
        return torch.cat((p, mat_to_quat(rot), v, w), -1)

    def _robots(self, bodies, a, ctx, x):
        if self.shared:
            # MA-BPTT, section III. Use one batched application of the
            # same robot model, preserving a state and action per agent.
            body = self.bodies[0]
            return body.step(bodies, a, ctx), run_mlp(
                self.contact[0], body.in_norm(x)
            )
        predictions, aux = [], []
        for i, body in enumerate(self.bodies):
            current = tuple(field[:, i] for field in bodies)
            predictions.append(body.step(current, a[:, i], ctx[:, i]))
            aux.append(run_mlp(self.contact[i], body.in_norm(x[:, i])))
        predicted = tuple(
            torch.stack(fields, 1) for fields in zip(*predictions, strict=True)
        )
        return predicted, torch.stack(aux, 1)

    def step(self, state, action, xi):
        s, lost, frame, _ = state
        bodies, a, ctx, x, box, bx = self._features(s, action)
        (p, rot, v, w, q, qd), aux = self._robots(bodies, a, ctx, x)
        root = _root(p, rot, v, w, self.com)
        fk = self.kin(root, q)[0]
        sites = fk.flatten(-2)
        # Match the original WEAVE force, foot history and logit layout.
        prob = aux[..., :12].sigmoid()
        motion = None
        if self.grasp:
            force = load_prediction(prob, aux[..., 12:24])
            current = points(rows(s))[..., :12, :]
            speed = relative_motion(
                box, current, fk[..., :12, :], self.bodies[0].control_dt
            )
            local = (current - box[0][:, None, None]) @ box[1][:, None]
            gap = (local.abs() - self.half_size) / 0.04
            gate = ctx[..., 47:48]
            motion = gate * torch.cat(
                (
                    gap.flatten(-2).tanh(),
                    speed.flatten(-2).tanh(),
                    load_signal(force),
                ),
                -1,
            )
        else:
            force = (
                2 * prob
                + 3 * (2 * prob - 1).relu() * aux[..., 12:24].sigmoid()
            )
        speed = F.softplus(aux[..., 24:26])
        support = aux[..., 26:28].sigmoid()
        grounded = aux[..., 28:30].sigmoid()
        elapsed = rows(s)[..., 171:173] + DT
        air = torch.where(grounded > 0.5, 0.0, elapsed)
        landing = grounded * (elapsed >= 0.3)
        r = torch.cat(
            (root, q, qd, sites, speed, support, air, landing, force), -1
        )
        scene = torch.cat((self._box_step(box, bx, motion), r.flatten(-2)), -1)
        f = (frame + 1).clamp_max(LENGTH - 1)
        _, lost = self.mdp.failed(scene, f, lost)
        return scene, lost, f, torch.cat((aux[..., :12], aux[..., 26:]), -1)
