"""Batched damped least squares for floating-base G1 retargeting."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def vector(node, key):
    return np.fromstring(node.get(key, "0 0 0"), sep=" ")


def chain(clip, table, links):
    nodes = []
    parents = [[]]
    for i, j in enumerate(links):
        parent = j.find("parent").get("link")
        transform = np.eye(4)
        while True:
            origin = j.find("origin")
            local = np.eye(4)
            if origin is not None:
                local[:3, :3] = Rotation.from_euler(
                    "xyz", vector(origin, "rpy")
                ).as_matrix()
                local[:3, 3] = vector(origin, "xyz")
            transform = local @ transform
            if parent in clip.bodies:
                break
            j = table[parent]
            parent = j.find("parent").get("link")
        k = clip.bodies.index(parent)
        parents.append(parents[k] + [i])
        nodes.append(
            (
                k,
                transform[:3, 3],
                transform[:3, :3],
                vector(links[i].find("axis"), "xyz"),
            )
        )
    return nodes, parents


def fk(nodes, root, rotation, q):
    count = len(q)
    p = np.empty((count, 54, 3))
    rotations = np.empty((count, 54, 3, 3))
    axis = np.empty((count, 53, 3))
    p[:, 0] = root
    rotations[:, 0] = rotation
    for i, (parent, offset, rot, u) in enumerate(nodes):
        origin = rotations[:, parent] @ rot
        p[:, i + 1] = p[:, parent] + rotations[:, parent] @ offset
        axis[:, i] = origin @ u
        rotations[:, i + 1] = (
            origin @ Rotation.from_rotvec(q[:, i, None] * u).as_matrix()
        )
    return p, axis


def solve(
    clip, table, links, b, root_rotation, q, center, p, rotation, agent, data
):
    nodes, parents = chain(clip, table, links)
    root = b[:, 0].copy()
    ref = q.copy()
    world, _ = fk(nodes, root, root_rotation, q)
    err = np.linalg.norm(world - b, axis=-1).mean()
    if err > 0.015:
        raise ValueError(f"URDF and WEAVE pose mismatch: {err:.4f} m")
    fixed = root.copy()
    # Map hands through the actual rigid box orientation, including its tilt.
    from holomotion.scripts.weave_hoi.lift.surfaces import resize_hands

    local = resize_hands(
        clip, (data["body_pos_w"] - p[:, None]) @ rotation, clip.key_ids
    )
    if agent:
        local[:, :, :2] *= -1
    target = center[:, None] + local @ rotation.transpose(0, 2, 1)
    t = np.arange(len(q))
    touch = np.flatnonzero(
        (data["contact_label"][:, clip.hand_ids] > 0).any(-1)
    )
    gate = np.clip(
        np.minimum(t - touch[0] + 40, touch[-1] + 40 - t) / 40, 0.0, 1.0
    )
    gate = gate**2 * (3 - 2 * gate)
    ids = clip.key_ids
    goal = b[:, ids].copy()
    hands = [i for i, k in enumerate(clip.keys) if "ankle" not in k]
    feet = [i for i in range(len(ids)) if i not in hands]
    goal[:, hands] += gate[:, None, None] * (
        target[:, np.array(ids)[hands]] - goal[:, hands]
    )
    # Project each update into the actuated joint limits.
    limits = np.array(
        [
            [float(j.find("limit").get(k)) for k in ("lower", "upper")]
            for j in links
        ]
    )
    w = np.ones(len(ids))
    w[12::2] = 0.45
    w[feet] = 8.0
    ancestors = np.zeros((len(ids), 29))
    for row, link in enumerate(ids):
        ancestors[row, [i for i in parents[link] if i < 29]] = 1.0
    eye = np.eye(3)
    damping = np.diag([0.12] * 3 + [0.002] * 29)
    for _ in range(44):
        world, axis = fk(nodes, root, root_rotation, q)
        separation = world[:, ids, None] - world[:, None, 1:30]
        dr = (
            np.cross(axis[:, None, :29], separation)
            * ancestors[None, :, :, None]
        )
        jacobian = np.concatenate(
            [np.broadcast_to(eye, (*dr.shape[:2], 3, 3)), dr], axis=2
        ).swapaxes(-1, -2)
        jacobian = (jacobian * w[None, :, None, None]).reshape(len(q), -1, 32)
        residual = ((goal - world[:, ids]) * w[None, :, None]).reshape(
            len(q), -1, 1
        )
        prior = np.column_stack((fixed - root, ref[:, :29] - q[:, :29]))
        jt = jacobian.transpose(0, 2, 1)
        lhs = jt @ jacobian + damping
        rhs = jt @ residual + (prior @ damping)[:, :, None]
        step = np.linalg.solve(lhs, rhs)[:, :, 0]
        # Re-solve without joint directions blocked by a hard stop.
        for _ in range(2):
            blocked = (
                (q[:, :29] <= limits[:29, 0] + 1e-5) & (step[:, 3:] < 0)
            ) | ((q[:, :29] >= limits[:29, 1] - 1e-5) & (step[:, 3:] > 0))
            lhs[:, np.arange(3, 32), np.arange(3, 32)] += blocked * 1000
            step = np.linalg.solve(lhs, rhs)[:, :, 0]
        root += step[:, :3].clip(-0.015, 0.015)
        q[:, :29] += step[:, 3:].clip(-0.1, 0.1)
        q[:, :29] = np.clip(q[:, :29], *limits[:29].T)
    q[:, :29] = gaussian_filter1d(q[:, :29], 1, axis=0)
    root = gaussian_filter1d(root, 1, axis=0)
    world, _ = fk(nodes, root, root_rotation, q)
    error = np.linalg.norm(world[:, ids] - goal, axis=-1)
    report = getattr(clip, "ik_report", {})
    report[f"robot{agent}"] = {
        "source_fk_mm": round(float(err) * 1000, 2),
        "hand_mean_mm": round(float(error[touch][:, hands].mean() * 1000), 2),
        "hand_max_mm": round(float(error[touch][:, hands].max() * 1000), 2),
        "ankle_max_mm": round(float(error[:, feet].max() * 1000), 2),
    }
    clip.ik_report = report
    return world, q
