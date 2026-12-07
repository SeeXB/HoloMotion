"""Ground-plane box offsets measured in the robot's initial heading frame."""

import numpy as np


def override_box_width(motion, profile, width_m=None):
    """Change evaluation collision width without changing motion references."""
    if width_m is None:
        return
    if not np.isfinite(width_m) or not 0 < width_m <= 1:
        raise ValueError("Expected a finite box width in meters within (0, 1]")
    if motion.box_vertices is not None:
        raise ValueError("Box width studies require cuboid collision geometry")
    original = dict(motion.box, size_m=list(motion.box["size_m"]))
    replacement = dict(original, size_m=[width_m, *original["size_m"][1:]])
    motion.box = replacement
    profile["declared_evaluation_box"] = original
    profile["evaluation_box"] = replacement
    profile["physical_width_override_m"] = width_m
    profile["robot_reference_unchanged"] = True


def yawed_box_quaternion(quaternion_wxyz, yaw_deg=0.0):
    """Rotate only the initial free box around world up, CCW from above."""
    quaternion = np.asarray(quaternion_wxyz)
    if (
        quaternion.shape != (4,)
        or not np.isfinite(quaternion).all()
        or not np.isclose(np.linalg.norm(quaternion), 1, atol=1e-5)
        or not np.isfinite(yaw_deg)
        or abs(yaw_deg) > 180
    ):
        raise ValueError("Expected a unit WXYZ quaternion and finite box yaw")
    # Preserve the established nominal reset bit-for-bit.
    if yaw_deg == 0:
        return quaternion.copy()
    cosine, sine = (
        np.cos(np.radians(yaw_deg) / 2),
        np.sin(np.radians(yaw_deg) / 2),
    )
    w, x, y, z = quaternion
    return np.array(
        [
            cosine * w - sine * z,
            cosine * x - sine * y,
            cosine * y + sine * x,
            cosine * z + sine * w,
        ]
    )


def offset_xy(forward, toward_robot_m=0.0, lateral_m=0.0):
    forward = np.asarray(forward, dtype=float)
    values = np.r_[forward, toward_robot_m, lateral_m]
    if forward.shape != (2,) or not np.isfinite(values).all():
        raise ValueError("Expected a finite heading and fixture offsets")
    length = np.linalg.norm(forward)
    if length < 1e-6:
        raise ValueError("Initial heading has no horizontal direction")
    forward = forward / length
    left = np.array([-forward[1], forward[0]])
    return -toward_robot_m * forward + lateral_m * left


def initial_penetration(model, data):
    """Reject fixture shifts that start inside the robot collision meshes."""
    import mujoco

    box = model.geom("grip_box_surface").id
    body = model.geom_bodyid[box]
    minimum = 0.0
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] in (0, body):
            continue
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        minimum = min(
            minimum,
            mujoco.mj_geomDistance(
                model,
                data,
                geom,
                box,
                0.005,
                np.zeros(6),
            ),
        )
    return -float(minimum)
