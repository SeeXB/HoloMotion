"""Compile local hand corrections with the reference legs and torso fixed."""

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from holomotion.scripts.training.prepare_r1_fixed_contacts import (
    ContactEqualities,
)
from holomotion.scripts.training.prepare_r1_grip_finetune import (
    PALM_NORMALS,
    PALM_POINTS,
)
from holomotion.src.env.reference_tracking.robot_contract import robot_contract


def compile_arms(old, new, weight, scene):
    model = mujoco.MjModel.from_xml_path(str(scene))
    contacts = dict(
        active=np.ones((len(old), 2), bool),
        object_points_local=np.zeros((len(old), 2, 3)),
        object_normals_local=np.zeros((len(old), 2, 3)),
        robot_points_local=PALM_POINTS,
        robot_normals_local=PALM_NORMALS,
    )
    selected = np.arange(14, 24)
    eq = ContactEqualities(model, contacts, selected)
    indices = selected + 7
    delta = np.zeros((len(old), 26))
    previous = np.zeros(10)
    targets_all = {}
    for f in np.flatnonzero(weight > 0):
        eq.configure(new[f], f)
        desired = [
            (p.copy(), n.copy())
            for _, p, n, _, _ in eq.geometry(new[f, indices])
        ]
        targets_all[f] = desired
        eq.configure(old[f], f)
        q0 = old[f, indices].copy()
        lower = np.maximum(
            model.jnt_range[15:25, 0] + 1e-7, q0 - 1.5 * weight[f]
        )
        upper = np.minimum(
            model.jnt_range[15:25, 1] - 1e-7, q0 + 1.5 * weight[f]
        )

        def residual(q):
            values = []
            for h, p, n, _, _ in eq.geometry(q):
                values.extend((p - desired[h][0]) / 0.001)
                values.extend(np.cross(n, desired[h][1]) / 0.03)
                values.append(min(n @ desired[h][1] - 0.5, 0) / 0.03)
            return np.r_[values, (q - q0) * 0.02, (q - q0 - previous) * 0.03]

        def jacobian(q):
            values = []
            for h, _, n, jp, dn in eq.geometry(q):
                values.extend(jp / 0.001)
                values.extend(np.cross(dn.T, desired[h][1]).T / 0.03)
                values.append(
                    desired[h][1] @ dn / 0.03
                    if n @ desired[h][1] < 0.5
                    else np.zeros(10)
                )
            return np.vstack([values, np.eye(10) * 0.02, np.eye(10) * 0.03])

        margin = np.minimum((upper - lower) / 4, 1e-10)
        solution = least_squares(
            residual,
            np.clip(q0 + previous, lower + margin, upper - margin),
            jac=jacobian,
            bounds=(lower, upper),
            max_nfev=100,
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-9,
        )
        previous = solution.x - q0
        delta[f, 14:24] = previous
    inactive = weight == 0
    smooth = (
        gaussian_filter1d(delta[:, 14:24], sigma=1, axis=0) * weight[:, None]
    )
    q = np.clip(
        old[:, indices] + smooth,
        model.jnt_range[15:25, 0],
        model.jnt_range[15:25, 1],
    )
    q[inactive] = old[inactive][:, indices]
    velocity = np.asarray(robot_contract("r1").velocity)[selected]
    step = velocity * 0.02 * 0.99
    for _ in range(4):
        for f in range(1, len(q)):
            if not inactive[f]:
                q[f] = np.clip(q[f], q[f - 1] - step, q[f - 1] + step)
        for f in range(len(q) - 2, -1, -1):
            if not inactive[f]:
                q[f] = np.clip(q[f], q[f + 1] - step, q[f + 1] + step)
    delta[:, 14:24] = q - old[:, indices]
    delta[inactive] = 0
    errors = []
    for f, desired in targets_all.items():
        eq.configure(old[f], f)
        for h, p, n, _, _ in eq.geometry(q[f]):
            errors.append(
                [
                    f,
                    h,
                    np.linalg.norm(p - desired[h][0]),
                    np.degrees(np.arccos(np.clip(n @ desired[h][1], -1, 1))),
                ]
            )
    errors = np.asarray(errors)
    return delta, dict(
        scope="arms_only",
        maximum_achieved_palm_position_error_m=float(errors[:, 2].max()),
        maximum_achieved_normal_error_deg=float(errors[:, 3].max()),
        joint_velocity_limit_fraction=float(
            (abs(np.diff(q, axis=0)) / 0.02 / velocity).max()
        ),
    )
