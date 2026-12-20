"""Paired reference construction from the pinned WEAVE G1 and one motion."""

import hashlib
import re
import xml.etree.ElementTree as ET

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from holomotion.scripts.weave_hoi.inputs import (
    DATA,
    DT,
    HASHES,
    WEAVE,
    fingers,
    layout,
    verified,
)
from holomotion.scripts.weave_hoi.lift.surfaces import anchors

NAME = "sub7_smallbox_030_v00"
PACKAGE = WEAVE / "source/g1_hoi_learning/g1_hoi_learning"
ROBOT = (
    PACKAGE / "assets/unitree_g1/g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf"
)
HALF_SPAN = 0.30
LENGTH = 380
WINDOW = 17


def read_motion():
    with verified("reference", "train") as f:
        names, lens = layout(f)
        i = names.index(NAME)
        start = int(lens[:i].sum())
        if lens[i] != LENGTH or names.count(NAME) != 1:
            raise ValueError("Ambiguous WEAVE clip")
        return {
            k: f[k][start : start + LENGTH].astype(np.float64)
            for k in (
                "joint_pos",
                "body_pos_w",
                "body_quat_w",
                "object_pos_w",
                "object_quat_w",
                "contact_label",
            )
        }


def geometry(data):
    obj = "objects/smallbox/smallbox.obj"
    payload = (DATA / obj).read_bytes()
    if hashlib.sha256(payload).hexdigest() != HASHES[obj]:
        raise ValueError("Smallbox mesh hash mismatch")
    vertices = np.array(
        [
            line.split()[1:]
            for line in payload.decode().splitlines()
            if line.startswith("v ")
        ],
        float,
    )
    # The mesh's origin is offset from its centroid. Its short axis faces
    # robot A. In this demonstration the original local Z points down.
    axes = vertices[[0, 4, 1]] - vertices[[2, 0, 0]]
    dims = np.linalg.norm(axes, axis=1)
    x = axes[0] / dims[0]
    z = np.array([0.0, 0.0, -1.0])
    basis = np.stack((x, np.cross(z, x), z), -1)
    rotation = Rotation.from_quat(
        data["object_quat_w"][:, [1, 2, 3, 0]]
    ).as_matrix()
    return (
        data["object_pos_w"] + rotation @ vertices.mean(0),
        rotation @ basis,
        dims,
        abs(np.linalg.det(axes)) * 200.0,
    )


def bodies():
    text = (
        (PACKAGE / "tasks/hoi/env_cfg.py")
        .read_text()
        .split("# robot.body_names order")[1]
        .split("]")[0]
    )
    return re.findall(r'Robot/([\w]+)"', text)


def pose(p, rotation):
    q = Rotation.from_matrix(rotation).as_quat()[:, [3, 0, 1, 2]]
    vel = np.gradient(p, DT, axis=0)
    w = (
        Rotation.from_matrix(
            rotation[1:] @ rotation[:-1].transpose(0, 2, 1)
        ).as_rotvec()
        / DT
    )
    return np.concatenate([p, q, vel, np.vstack((w, w[-1]))], -1)


def fields(agents, size_m=None):
    if agents not in (1, 2):
        raise ValueError("Expected one or two G1 agents")
    data = read_motion()
    p, rotation, size, mass = geometry(data)
    original = size.copy()
    if size_m is not None:
        size = np.array(size_m, dtype=float)
        if (
            size.shape != (3,)
            or not np.isfinite(size).all()
            or (size <= 0).any()
        ):
            raise ValueError("Expected positive box dimensions in metres")
    elif agents == 2:
        size[0] = 2 * HALF_SPAN
    # Each facing robot occupies a grasp region at its side of the object.
    # The original hand span is retained where it fits, even for wider boxes.
    offset = (
        (size[0] - min(original[0], size[0] / 2)) / 2 if agents == 2 else 0.0
    )
    fix = np.maximum(0.0, np.abs(rotation[:, 2]) @ (size / 2) - p[:, 2])
    centers = p.copy()
    centers[:, 2] += fix
    return data, p, rotation, centers, size, mass, offset


class Clip:
    def __init__(self, agents, device="cpu", *, size_m=None):
        self.agents = agents
        self.device = device
        self.bodies = bodies()
        self.hand_names = sorted(fingers(), key=lambda s: s[0])
        self.keys = self.hand_names + [
            side + "_" + joint
            for side in ("left", "right")
            for joint in ("wrist_yaw_link", "ankle_roll_link")
        ]
        self.key_ids = [self.bodies.index(k) for k in self.keys]
        self.hand_ids = self.key_ids[:12]
        root = ET.parse(ROBOT).getroot()
        table = {j.find("child").get("link"): j for j in root.findall("joint")}
        links = [table[b] for b in self.bodies[1:]]
        self.joints = [j.get("name") for j in links]
        self.active = [
            i for i, j in enumerate(links) if j.find("mimic") is None
        ]
        drive = [self.joints[i] for i in self.active]
        mul = []
        ids = []
        for j in links:
            m = j.find("mimic")
            ids.append(
                drive.index(j.get("name") if m is None else m.get("joint"))
            )
            mul.append(1.0 if m is None else float(m.get("multiplier", "1")))
        if len(ids) != 53 or len(drive) != 41:
            raise ValueError("Unexpected G1 joint layout")

        def tensor(x):
            return torch.tensor(x, device=device, dtype=torch.float32)

        if self.active != [*range(39), 43, 48]:
            raise ValueError("G1 control order changed")
        self.lower, self.upper = [
            tensor(
                [float(links[i].find("limit").get(bound)) for i in self.active]
            )
            for bound in ("lower", "upper")
        ]
        self.drivers = ids
        center_q = (self.lower[:29] + self.upper[:29]) * 0.5
        radius = (self.upper[:29] - self.lower[:29]) * 0.45
        self.soft_limits = torch.stack(
            (center_q - radius, center_q + radius), -1
        )
        self.gains = tensor(mul)
        data, p, rotation, center, dims, self.mass, self.offset = fields(
            agents, size_m
        )
        self.source_size = tuple(float(x) for x in geometry(data)[2])
        self.size = tuple(float(x) for x in dims)
        self.raw_box = tensor(pose(p, rotation))
        self.box = tensor(pose(center, rotation))
        self.contacts = tensor(data["contact_label"][:, self.hand_ids])
        target, normal, self.hand_shift = anchors(
            self, (data["body_pos_w"] - p[:, None]) @ rotation
        )
        self.hand_target, self.hand_normal = tensor(target), tensor(normal)
        root_rotation = Rotation.from_quat(
            data["body_quat_w"][:, 0, [1, 2, 3, 0]]
        ).as_matrix()
        goals = []
        for i in range(agents):
            yaw = np.diag([-1.0, -1.0, 1.0]) if i else np.eye(3)
            axis = rotation[0, :, 0] * (-1) ** i
            shift = (
                self.offset * np.r_[axis[:2] / np.linalg.norm(axis[:2]), 0.0]
            )
            b = p[0] + (data["body_pos_w"] - p[0]) @ yaw.T + shift
            q = data["joint_pos"].copy()
            if agents == 2 or self.size != self.source_size:
                from holomotion.scripts.weave_hoi.lift.retarget import solve

                b, q = solve(
                    self,
                    table,
                    links,
                    b,
                    yaw @ root_rotation,
                    q,
                    center,
                    p,
                    rotation,
                    i,
                    data,
                )
            goals.append(
                (pose(b[:, 0], yaw @ root_rotation), q, b[:, self.key_ids])
            )
        self.root, self.q, self.points = (
            tensor(np.stack(x, 1)) for x in zip(*goals, strict=True)
        )
        self.qd = tensor(np.gradient(self.q.cpu().numpy(), DT, axis=0))
        self.command = self.q[:, :, self.active].contiguous()
        self.sign = tensor([1.0, -1.0][:agents])
        self.proxy = (
            self.box[:, None, :3]
            + self.offset
            * tensor(rotation[:, :, 0])[:, None]
            * self.sign[:, None]
        )
        self.ref_agent = torch.cat(
            (
                self.root,
                self.q,
                self.qd,
                self.points.flatten(-2),
                self.q.new_zeros(LENGTH, agents, 8),
                self.contacts[:, None].expand(-1, agents, -1),
            ),
            dim=-1,
        )
        self.states = torch.cat((self.box, self.ref_agent.flatten(1)), dim=1)
        self.diagnostics = dict(
            clip=NAME,
            frames=LENGTH,
            agents=agents,
            foot_channels=8,
            size=self.size,
            mass=float(self.mass),
            correction_mm=float(max(center[:, 2] - p[:, 2]) * 1000),
            peak_m=float(max(center[:, 2])),
        )
        if hasattr(self, "ik_report"):
            self.diagnostics.update(self.ik_report)

    def expand(self, command):
        return command[..., self.drivers] * self.gains
