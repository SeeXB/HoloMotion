"""Trajectory-local joint-target offsets, with optional virtual coordinates."""

import numpy as np


def quaternion_wxyz(matrix):
    """Stable matrix conversion without adding an inference dependency."""
    r = np.asarray(matrix, dtype=float)
    q = (
        np.sqrt(
            np.maximum(
                1e-15,
                [
                    1 + np.trace(r),
                    1 + r[0, 0] - r[1, 1] - r[2, 2],
                    1 - r[0, 0] + r[1, 1] - r[2, 2],
                    1 - r[0, 0] - r[1, 1] + r[2, 2],
                ],
            )
        )
        / 2
    )
    w, x, y, z = q
    candidates = np.array(
        [
            [
                w,
                (r[2, 1] - r[1, 2]) / (4 * w),
                (r[0, 2] - r[2, 0]) / (4 * w),
                (r[1, 0] - r[0, 1]) / (4 * w),
            ],
            [
                (r[2, 1] - r[1, 2]) / (4 * x),
                x,
                (r[0, 1] + r[1, 0]) / (4 * x),
                (r[0, 2] + r[2, 0]) / (4 * x),
            ],
            [
                (r[0, 2] - r[2, 0]) / (4 * y),
                (r[0, 1] + r[1, 0]) / (4 * y),
                y,
                (r[1, 2] + r[2, 1]) / (4 * y),
            ],
            [
                (r[1, 0] - r[0, 1]) / (4 * z),
                (r[0, 2] + r[2, 0]) / (4 * z),
                (r[1, 2] + r[2, 1]) / (4 * z),
                z,
            ],
        ]
    )
    value = candidates[np.argmax(q)]
    value /= np.linalg.norm(value)
    return value if value[0] >= 0 else -value


class KinematicOffset:
    def __init__(self, directory, config, frames):
        settings = config["kinematic_compensation"]
        name = settings["file"]
        if name not in config["files"]:
            raise ValueError("Unchecksummed kinematic offset")
        self.mode = settings["mode"]
        if self.mode not in {"targets_only", "virtual_coordinates"}:
            raise ValueError("Unknown kinematic compensation mode")
        with np.load(directory / name, allow_pickle=False) as data:
            weight = data["active_weight"].copy()
            self.q = data["joint_pos_offset"].copy()
            self.qd = data["joint_vel_offset"].copy()
            self.rotation = data["root_rotation_transform"].copy()
            self.gyro = data["gyro_offset"].copy()
        for value, shape in [
            (weight, (frames,)),
            (self.q, (frames, 26)),
            (self.qd, (frames, 26)),
            (self.rotation, (frames, 3, 3)),
            (self.gyro, (frames, 3)),
        ]:
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError("Invalid kinematic offset arrays")
        if np.any((weight < 0) | (weight > 1)):
            raise ValueError("Grasp weights must lie in [0, 1]")
        self.active = weight > 0
        inactive = ~self.active
        if (
            not (self.q[inactive] == 0).all()
            or not (self.qd[inactive] == 0).all()
            or not (self.gyro[inactive] == 0).all()
            or not np.array_equal(
                self.rotation[inactive],
                np.tile(np.eye(3), (inactive.sum(), 1, 1)),
            )
        ):
            raise ValueError("Compensation must be exactly zero outside grasp")
        if abs(self.q).max() > 1.6 or not (self.q[:, 24:] == 0).all():
            raise ValueError(
                "Offset changes head or exceeds its audited joint envelope"
            )
        if not np.allclose(
            self.rotation.transpose(0, 2, 1) @ self.rotation,
            np.eye(3),
            atol=1e-6,
        ) or not np.allclose(np.linalg.det(self.rotation), 1, atol=1e-6):
            raise ValueError("Invalid reference rotation transforms")

    def observation_state(self, state, frame):
        if not self.active[frame] or self.mode == "targets_only":
            return state
        from holomotion.src.deployment.supermimic_r1 import rotation_wxyz

        result = state.copy()
        result[7:33] -= self.q[frame]
        result[39:65] -= self.qd[frame]
        b = self.rotation[frame]
        if not np.array_equal(b, np.eye(3)):
            result[3:7] = quaternion_wxyz(rotation_wxyz(state[3:7]) @ b)
        result[36:39] = b.T @ state[36:39] + self.gyro[frame]
        return result
