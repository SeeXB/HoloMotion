"""Differentiable G1 forward kinematics from the pinned Inspire URDF."""

import ast
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from holomotion.scripts.weave_hoi.inputs import fingers
from holomotion.scripts.weave_hoi.lift.reference import PACKAGE, ROBOT, bodies
from holomotion.scripts.weave_hoi.lift.retarget import chain
from holomotion.src.env.reference_tracking.rotations import quat_to_mat


def tracked_links():
    source = (PACKAGE / "tasks/hoi/mdp/commands.py").read_text()
    cfg = next(
        x
        for x in ast.parse(source).body
        if isinstance(x, ast.ClassDef) and x.name == "MotionCommandCfg"
    )
    fields = {
        x.target.id: x.value for x in cfg.body if isinstance(x, ast.AnnAssign)
    }
    if ast.literal_eval(fields["anchor_body_name"]) != "pelvis":
        raise ValueError("Expected the pelvis anchor")
    return ast.literal_eval(fields["body_names"])


class _LocalTransforms(torch.autograd.Function):
    """Geometric Jacobian transpose for the full tree."""

    @staticmethod
    def forward(ctx, q, model):
        # Local homogeneous transforms via Rodrigues' rotation formula.
        angle = q.unsqueeze(-1)
        matrices = (
            model.base
            + angle.sin() * model.sin_coeff
            + (1 - angle.cos()) * model.cos_coeff
        ).unflatten(-1, (4, 4))
        transforms = torch.cat(
            (model.identity.expand(len(q), 1, 4, 4), matrices), 1
        )
        for idx in model.ancestors():
            transforms = transforms.index_select(1, idx) @ transforms
        frames = transforms[:, 1:, :3, :]
        ctx.save_for_backward(frames, model.axis, model.descendants)
        return frames

    @staticmethod
    def backward(ctx, grad):
        frames, axis, descendants = ctx.saved_tensors
        p = frames[..., 3]
        force = grad[..., 3]
        torque = torch.linalg.cross(frames, grad, dim=-2).sum(-1)
        # Sum the wrench of all descendants, then shift it to each hinge.
        total = torch.cat((force, torque), -1)
        sums = (
            (descendants @ total.transpose(0, 1).reshape(53, -1))
            .view(53, -1, 6)
            .transpose(0, 1)
        )
        moment = sums[..., 3:] - torch.linalg.cross(p, sums[..., :3])
        world_axis = (frames[..., :3] * axis[:, None, :]).sum(-1)
        return (moment * world_axis).sum(-1), None


class Kinematics(nn.Module):
    def __init__(self):
        super().__init__()
        names = bodies()
        table = {
            j.find("child").get("link"): j
            for j in ET.parse(ROBOT).getroot().findall("joint")
        }
        nodes, paths = chain(
            SimpleNamespace(bodies=names), table, [table[n] for n in names[1:]]
        )

        def buf(name, x, dtype=torch.float32):
            self.register_buffer(
                name, torch.as_tensor(x, dtype=dtype), persistent=False
            )

        keys = sorted(fingers(), key=lambda name: name[0]) + [
            side + "_" + joint
            for side in ("left", "right")
            for joint in ("wrist_yaw_link", "ankle_roll_link")
        ]
        for key, links in (
            ("keys_idx", keys),
            ("tracked_idx", tracked_links()),
        ):
            buf(key, [names.index(n) - 1 for n in links], torch.long)
        parent = np.array([0] + [x[0] for x in nodes])
        self.levels = 0
        while parent.any():
            buf("ancestor_" + str(self.levels), parent, torch.long)
            parent = parent[parent]
            self.levels += 1
        base = np.tile(np.eye(4), (53, 1, 1))
        sin = np.zeros_like(base)
        cos = np.zeros_like(base)
        descendants = np.zeros((53, 53))
        for j, (_, pos, rot, u) in enumerate(nodes):
            x, y, z = u
            cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            base[j, :3, :3] = rot
            base[j, :3, 3] = pos
            sin[j, :3, :3] = rot @ cross
            cos[j, :3, :3] = rot @ cross @ cross
            descendants[paths[j + 1], j] = 1
        buf("base", base.reshape(53, 16))
        buf("sin_coeff", sin.reshape(53, 16))
        buf("cos_coeff", cos.reshape(53, 16))
        buf("axis", np.array([x[3] for x in nodes]))
        buf("identity", np.eye(4))
        buf("descendants", descendants)

    def ancestors(self):
        return (
            getattr(self, "ancestor_" + str(i)) for i in range(self.levels)
        )

    def forward(self, root, q):
        """Return 16 measured sites and WEAVE's 13 body transforms."""
        batch = q.shape[:-1]
        local = _LocalTransforms.apply(q.reshape(-1, 53), self)
        r = quat_to_mat(root[..., 3:7]).reshape(-1, 3, 3)
        p = root[..., :3].reshape(-1, 1, 3)
        xyz = local[..., 3] @ r.transpose(-2, -1) + p
        sites = xyz.index_select(1, self.keys_idx)
        selected = local.index_select(1, self.tracked_idx)
        rot = r[:, None] @ selected[..., :3]
        return (
            sites.reshape(*batch, 16, 3),
            xyz.index_select(1, self.tracked_idx).reshape(*batch, -1, 3),
            rot.reshape(*batch, -1, 3, 3),
        )
