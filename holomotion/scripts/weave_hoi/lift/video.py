"""CPU rasterization of G1 URDF visuals from recorded joint states."""

import math
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import torch
import trimesh
from numba import njit
from scipy.spatial.transform import Rotation

from holomotion.scripts.weave_hoi.lift.dynamics import WIDTH as ROBOT_WIDTH
from holomotion.scripts.weave_hoi.lift.learner import UPDATES
from holomotion.scripts.weave_hoi.lift.reference import ROBOT, Clip, bodies
from holomotion.scripts.weave_hoi.lift.retarget import vector

WIDTH, HEIGHT = 800, 512


@njit
def shade(rgb, depth, v, triangles, color, light):
    for tri in triangles:
        a, b, c = tri[0], tri[1], tri[2]
        x, y, z = v[a, 0], v[a, 1], v[a, 2]
        dx, dy, dz = v[b, 0] - x, v[b, 1] - y, v[b, 2] - z
        ex, ey, ez = v[c, 0] - x, v[c, 1] - y, v[c, 2] - z
        det = dx * ey - dy * ex
        if abs(det) < 1.0e-6:
            continue
        nx, ny = dy * ez - dz * ey, dz * ex - dx * ez
        normal = math.sqrt(nx * nx + ny * ny + det * det)
        diffuse = abs(nx * light[0] + ny * light[1] + det * light[2]) / normal
        gain = 0.52 + 0.56 * diffuse
        for i in range(
            max(0, math.ceil(min(y, y + dy, y + ey))),
            min(HEIGHT, math.floor(max(y, y + dy, y + ey)) + 1),
        ):
            for j in range(
                max(0, math.ceil(min(x, x + dx, x + ex))),
                min(WIDTH, math.floor(max(x, x + dx, x + ex)) + 1),
            ):
                u = ((j - x) * ey - (i - y) * ex) / det
                w = ((i - y) * dx - (j - x) * dy) / det
                if u < 0 or w < 0 or u + w > 1:
                    continue
                distance = z + u * dz + w * ez
                if distance < depth[i, j]:
                    continue
                depth[i, j] = distance
                for k in range(3):
                    rgb[i, j, k] = min(255, color[k] * gain)


def transform(node):
    mat = np.eye(4)
    if node is not None:
        mat[:3, :3] = Rotation.from_euler(
            "xyz", vector(node, "rpy")
        ).as_matrix()
        mat[:3, 3] = vector(node, "xyz")
    return mat


@lru_cache(maxsize=1)
def visuals():
    root = ET.parse(ROBOT).getroot()
    joints = {
        node.find("child").get("link"): node for node in root.findall("joint")
    }
    names = bodies()
    items = []
    for link in root.findall("link"):
        for v in link.findall("visual"):
            mesh = v.find("geometry/mesh")
            if mesh is None:
                continue
            name = link.get("name")
            parent = name
            origin = transform(v.find("origin"))
            while parent not in names:
                joint = joints[parent]
                origin = transform(joint.find("origin")) @ origin
                parent = joint.find("parent").get("link")
            asset = trimesh.load_mesh(
                ROBOT.parent / mesh.get("filename"), process=False
            )
            asset.apply_transform(origin)
            # Merge subpixel vertices once. Retain separate hand links.
            grid = 0.0008 if name.startswith(("L_", "R_")) else 0.0025
            points, indices = np.unique(
                np.rint(asset.vertices / grid).astype(np.int32),
                axis=0,
                return_inverse=True,
            )
            faces = indices.reshape(-1)[asset.faces].astype(np.int32)
            mask = (faces != np.roll(faces, 1, axis=1)).all(-1)
            mat = v.find("material")
            dark = mat is not None and mat.get("name") == "dark"
            items.append((parent, points * grid, faces[mask], dark))
    nodes = []
    for child in names[1:]:
        joint = joints[child]
        parent = joint.find("parent").get("link")
        base = transform(joint.find("origin"))
        while parent not in names:
            j = joints[parent]
            base = transform(j.find("origin")) @ base
            parent = j.find("parent").get("link")
        nodes.append((child, parent, base, vector(joint.find("axis"), "xyz")))
    return names[0], nodes, items


def pose(root):
    mat = np.eye(4)
    mat[:3, 3] = root[:3]
    mat[:3, :3] = Rotation.from_quat(root[[4, 5, 6, 3]]).as_matrix()
    return mat


def label(img, txt, pos, scale=0.55, color=(33, 51, 69)):
    cv2.putText(
        img, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA
    )


def draw(data, frame, title, preview=False):
    trace = data["trace"]
    i = min(frame, len(trace) - 1)
    s = trace[i].numpy()
    ref = data["ref"]
    rigs = s[13:].reshape(-1, ROBOT_WIDTH)
    # A shared camera on the approach, then matched framing at pickup.
    u = np.clip((i - 12) / 112.0, 0, 1)
    u = u * u * (3 - 2 * u)
    scale = 132 + 116 * u
    focus = np.r_[ref[0, :2].numpy(), 0.70]
    eye = np.array([1.0, 0.32, 0.28])
    eye /= np.linalg.norm(eye)
    right = np.cross([0.0, 0.0, 1.0], eye)
    right /= np.linalg.norm(right)
    camera = np.stack((right, np.cross(right, eye), eye)) * scale
    offset = np.array([WIDTH * 0.5, HEIGHT * 0.54, 0.0]) - camera @ focus
    rgb = np.full((HEIGHT, WIDTH, 3), [239, 243, 246], np.uint8)
    depth = np.full((HEIGHT, WIDTH), -np.inf)
    light = np.array([-0.35, -0.78, 0.51])

    def project(world):
        return world @ camera.T + offset

    for k in range(-14, 15):
        for axis in range(2):
            line = np.array([[-5.0, k * 0.25, 0], [5.0, k * 0.25, 0]])
            if axis:
                line = line[:, [1, 0, 2]]
            a, b = project(line + np.r_[focus[:2], 0.0])[:, :2].astype(int)
            cv2.line(rgb, a, b, (222, 230, 235), 1, cv2.LINE_AA)
    pelvis, nodes, items = visuals()
    for j, r in enumerate(rigs):
        mats = {pelvis: pose(r)}
        for q, (name, parent, base, axis) in zip(r[13:66], nodes, strict=True):
            mat = mats[parent] @ base
            mat[:3, :3] = (
                mat[:3, :3] @ Rotation.from_rotvec(axis * q).as_matrix()
            )
            mats[name] = mat
        center = project(np.r_[r[:2], 0.0])[:2].astype(int)
        cv2.ellipse(
            rgb,
            center,
            (int(scale * 0.24), int(scale * 0.055)),
            0,
            0,
            360,
            (208, 218, 225),
            -1,
            cv2.LINE_AA,
        )
        for part, vertices, faces, dark in items:
            mat = mats[part]
            pos = project(vertices @ mat[:3, :3].T + mat[:3, 3])
            color = (
                (43, 60, 77)
                if dark
                else ((187, 206, 218) if j == 0 else (110, 187, 193))
            )
            shade(rgb, depth, pos, faces, np.array(color), light)
    box = trimesh.creation.box(extents=data["sizes"])
    box.apply_transform(pose(s))
    shade(
        rgb,
        depth,
        project(box.vertices),
        np.asarray(box.faces, dtype=np.int32),
        np.array([245, 152, 46]),
        light,
    )
    cv2.rectangle(rgb, (0, 0), (WIDTH, 43), (21, 40, 56), -1)
    label(rgb, title, (20, 29), 0.67, (245, 248, 250))
    label(rgb, f"{i / 50:.2f} s", (WIDTH - 94, 29), 0.56, (158, 217, 220))
    cv2.rectangle(rgb, (0, HEIGHT - 43), (WIDTH, HEIGHT), (251, 252, 253), -1)
    label(
        rgb,
        f"Box {s[2] * 100:5.1f} cm     Ref {float(ref[i, 2]) * 100:5.1f} cm",
        (20, HEIGHT - 16),
    )
    if preview:
        label(
            rgb,
            "KINEMATIC REFERENCE",
            (WIDTH - 235, HEIGHT - 16),
            0.51,
            (17, 110, 123),
        )
    elif frame >= len(trace) - 1:
        word = "COMPLETE" if data["success"][0] else "FAILED"
        label(rgb, f"{word}    frame {i}", (WIDTH - 212, HEIGHT - 16))
    else:
        hands = (rigs[:, -12:].reshape(-1, 6).max(-1) > 1.0).sum()
        label(
            rgb,
            f"Hand contact   {hands}/{2 * len(rigs)}",
            (WIDTH - 215, HEIGHT - 16),
        )
    return rgb


def render(run: Path, preview=False):
    if preview:

        def sample(n):
            c = Clip(n)
            return dict(trace=c.states, ref=c.box, sizes=c.size)

        cases = [
            ("Solo   /   WEAVE", sample(1)),
            ("Two G1s   /   retargeted", sample(2)),
        ]
    else:
        cases = []
        for task in ("solo", "co"):
            for arm in ("independent", "joint"):
                path = run / arm / task / f"trace_{UPDATES:05d}.pt"
                data = torch.load(path, weights_only=True, map_location="cpu")
                cases.append(
                    (f"{task.title()}   /   {arm}   /   episode 0", data)
                )
    dest = run / ("reference.mp4" if preview else "comparison.mp4")
    stream = imageio_ffmpeg.write_frames(
        str(dest),
        (WIDTH * 2, HEIGHT * len(cases) // 2),
        fps=25,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        output_params=["-threads", "4", "-movflags", "+faststart"],
    )
    stream.send(None)
    try:
        count = max(len(data["trace"]) for _, data in cases)
        frames = list(range(0, count, 2))
        if frames[-1] != count - 1:
            frames.append(count - 1)
        for frame in frames:
            tiles = [
                draw(data, frame, title, preview) for title, data in cases
            ]
            full = np.vstack(
                [np.hstack(tiles[i : i + 2]) for i in range(0, len(tiles), 2)]
            )
            stream.send(full)
            if frame in (0, 150, 236):
                cv2.imwrite(
                    str(dest.with_name(f"{dest.stem}_{frame}.jpg")),
                    cv2.cvtColor(full, cv2.COLOR_RGB2BGR),
                )
        for _ in range(12):
            stream.send(full)
    finally:
        stream.close()
    print("VIDEO", dest, flush=True)
