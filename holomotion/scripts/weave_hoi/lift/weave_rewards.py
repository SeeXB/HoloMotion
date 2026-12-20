"""Shared WEAVE tracking recipe and differentiable terms for imagination."""

import importlib.util
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from holomotion.scripts.weave_hoi.inputs import DATA, DT, WEAVE
from holomotion.scripts.weave_hoi.lift.dynamics import points, rows
from holomotion.scripts.weave_hoi.lift.kinematics import Kinematics
from holomotion.scripts.weave_hoi.lift.reference import PACKAGE
from holomotion.src.env.reference_tracking.rotations import quat_to_mat

CONFIG = WEAVE / "configs/track/train.yaml"
SURFACE = PACKAGE / "objects/smallbox/surface.npy"
MDP = PACKAGE / "tasks/hoi/mdp"
TERMS = (
    "motion_anchor_pos",
    "motion_anchor_ori",
    "motion_body_pos",
    "motion_body_ori",
    "object_pos",
    "object_ori",
    "hand_opposition",
    "contact",
    "feet_air_time",
    "feet_slide",
    "action_rate_l2",
    "joint_limit",
)


def upstream(name, path):
    """Load a pinned file without registering unrelated Isaac Gym tasks."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def surface_frame(c):
    # Convert WEAVE's mesh frame into the oriented cuboid used in PhysX.
    # The mesh origin is offset from the centre. Scale all three axes.
    obj = DATA / "objects/smallbox/smallbox.obj"
    vertices = np.array(
        [
            [float(x) for x in line.split()[1:]]
            for line in obj.read_text().splitlines()
            if line.startswith("v ")
        ]
    )
    x = vertices[0] - vertices[2]
    scale = np.asarray(c.size) / np.asarray(c.source_size)
    x /= np.linalg.norm(x)
    z = np.array([0.0, 0.0, -1.0])
    transform = np.stack((x, np.cross(z, x), z), -1) * scale
    surface = np.load(SURFACE) @ transform
    offset = -vertices.mean(0) @ transform
    return c.q.new_tensor(surface), c.q.new_tensor(offset)


def quat_angle_sq(a, b):
    """Squared angle of a * conjugate(b) without a TF32 matrix product."""
    u, v = a[..., 1:], b[..., 1:]
    xyz = u * b[..., :1] - v * a[..., :1] - torch.linalg.cross(u, v)
    w = (a * b).sum(-1)
    return (2 * torch.atan2(xyz.norm(dim=-1), w.abs())).square()


def angle_sq(a, b):
    # Same shortest-arc angle as quat_error_magnitude, even at identity.
    rel = a.transpose(-1, -2) @ b
    skew = torch.stack(
        (
            rel[..., 2, 1] - rel[..., 1, 2],
            rel[..., 0, 2] - rel[..., 2, 0],
            rel[..., 1, 0] - rel[..., 0, 1],
        ),
        -1,
    )
    trace = rel.diagonal(dim1=-2, dim2=-1).sum(-1)
    return torch.atan2(skew.norm(dim=-1), trace - 1).square()


class WeaveRewards:
    def __init__(self, c):
        self.c = c
        recipe = yaml.safe_load(CONFIG.read_text())["env"]["rewards"]
        if set(recipe) != set(TERMS):
            raise ValueError("WEAVE reward set changed")
        self.params = {k: v.get("params", {}) for k, v in recipe.items()}
        self.weights = c.q.new_tensor([recipe[k]["weight"] for k in TERMS])
        self.std = {k: p["std"] for k, p in self.params.items() if "std" in p}
        self.saturation = self.params["contact"]["saturate_force"]
        opp = self.params["hand_opposition"]
        self.tip_ids = torch.tensor(
            [
                [
                    c.hand_names.index(side + "_" + name)
                    for name in [
                        opp["thumb_body_name"],
                        *opp["finger_body_names"],
                    ]
                ]
                for side in ("L", "R")
            ],
            device=c.device,
        )
        self.surface, self.origin_offset = surface_frame(c)
        self.kin = Kinematics().to(c.device)
        self.box_rot = quat_to_mat(c.box[:, 3:7])
        self.obj_pos = self.object_origin(c.box, self.box_rot)
        _, self.body_pos, self.body_rot = self.kin(c.root, c.q)
        self.queries = {}
        self.upstream_opposition = None

    def object_origin(self, s, rot):
        return s[..., :3] + (rot * self.origin_offset).sum(-1)

    @torch.no_grad()
    def nearest(self, x, out=None):
        # Same sampled surface kernel as WEAVE. Nearest-index selection
        # is discrete, while the bearing retains its query gradient.
        if not x.is_cuda:
            ids = torch.cdist(
                x, self.surface, compute_mode="donot_use_mm_for_euclid_dist"
            ).argmin(-1)
            return self.surface[ids]
        if len(x) not in self.queries:
            mod = upstream("_weave_surface", MDP / "geometry.py")
            self.queries[len(x)] = mod.SampledSurfaceQuery(
                self.surface[None], x.new_zeros(len(x), dtype=torch.long)
            )
        return self.queries[len(x)](
            x.detach(), torch.empty_like(x) if out is None else out
        )

    def opposition(self, sites, labels, origin, quat):
        if self.upstream_opposition is not None:
            # Use WEAVE itself for both the measured and imagined states
            # in every Isaac worker. Each role uses the same query layout.
            results = []
            for role in sites.unbind(1):
                command = SimpleNamespace(
                    robot_body_pos_w=role,
                    obj_pos_w=origin,
                    obj_quat_w=quat,
                    ref_contact_label=labels[:, 0],
                )
                cache = SimpleNamespace(
                    command=command,
                    finger_idx=self.tip_ids[:, 1:],
                    tips_by_hand=self.tip_ids,
                    tip_indices=self.tip_ids.flatten(),
                    surface_query=self.nearest,
                    nearest_o=role.new_empty((len(role), 10, 3)),
                )
                results.append(
                    self.upstream_opposition(
                        cache, None, **self.params["hand_opposition"]
                    )
                )
            return torch.stack(results, 1)
        # CPU tests and standalone model qualification run without Kit.
        tips = sites.index_select(-2, self.tip_ids.flatten())
        # Match Isaac Lab quat_apply_inverse operation order at Voronoi
        # boundaries where a tiny difference can switch surface samples.
        v = tips - origin[:, None, None, :]
        xyz = quat[:, None, None, 1:].expand_as(v)
        cross = torch.linalg.cross(xyz, v) * 2
        local = (
            v
            - quat[:, None, None, :1] * cross
            + torch.linalg.cross(xyz, cross)
        )
        nearest = self.nearest(local.flatten(0, 1)).reshape_as(local)
        u = F.normalize(local - nearest, dim=-1, eps=1.0e-6).unflatten(
            -2, (2, 5)
        )
        dots = (u[..., :1, :] * u[..., 1:, :]).sum(-1)
        gate = (labels[..., self.tip_ids] > 0).any(-1).float()
        return (((1 - dots) * 0.5).mean(-1) * gate).sum(-1) / gate.sum(
            -1
        ).clamp_min(1.0)

    def terms(self, s, t, a, prev, body=None):
        r = rows(s)
        box_rot = quat_to_mat(s[:, 3:7])
        origin = self.object_origin(s, box_rot)
        if body is None:
            _, pos, rot = self.kin(r, r[..., 13:66])
        else:
            pos, rot = body
        label = self.c.contacts[t, None, :]
        target = (label > 0).float()
        mask = (label != 0).float()
        strength = (r[..., -12:] / self.saturation).clamp(0, 1)
        score = ((1 - (target - strength).abs()) * mask).sum(-1) / mask.sum(
            -1
        ).clamp_min(1.0)
        lo, hi = self.c.soft_limits.unbind(-1)
        q = r[..., 13:42]

        def exp(key, error):
            return torch.exp(-error / self.std[key] ** 2)

        def distance(x, y):
            return (x - y).square().sum(-1)

        # One per-robot vector. Averaging counts the shared object once.
        return dict(
            motion_anchor_pos=exp(
                "motion_anchor_pos",
                distance(r[..., :3], self.c.root[t, :, :3]),
            ),
            motion_anchor_ori=exp(
                "motion_anchor_ori",
                quat_angle_sq(self.c.root[t, :, 3:7], r[..., 3:7]),
            ),
            motion_body_pos=exp(
                "motion_body_pos", distance(pos, self.body_pos[t]).mean(-1)
            ),
            motion_body_ori=exp(
                "motion_body_ori", angle_sq(rot, self.body_rot[t]).mean(-1)
            ),
            object_pos=exp("object_pos", distance(origin, self.obj_pos[t]))[
                :, None
            ],
            object_ori=exp(
                "object_ori", quat_angle_sq(self.c.box[t, 3:7], s[:, 3:7])
            )[:, None],
            hand_opposition=self.opposition(
                points(r), label, origin, s[:, 3:7]
            ),
            contact=score,
            feet_air_time=r[..., 173:175].sum(-1),
            feet_slide=(r[..., 167:169] * r[..., 169:171]).sum(-1),
            action_rate_l2=(a - prev).square().sum(-1),
            joint_limit=((lo - q).relu() + (q - hi).relu()).sum(-1),
        )

    def vector(self, terms):
        if set(terms) != set(TERMS):
            raise ValueError("Incomplete WEAVE rewards")
        return torch.stack([terms[k].mean(-1) for k in TERMS], -1)

    def total(self, terms):
        return (self.vector(terms) * self.weights).sum(-1) * DT
