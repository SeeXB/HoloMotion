"""A single reference point per hand, expressed in the box frame."""

import numpy as np

MARKERS = ("L_thumb_distal", "R_thumb_distal")


def project(x, half):
    """Closest point on a finite face, including points inside the box."""
    signed = np.abs(x) - half
    axis = signed.argmax(-1)
    p = np.clip(x, -half, half)
    n = np.eye(3)[axis] * np.where(x >= 0, 1.0, -1.0)
    p = np.where(n != 0, n * half, p)
    return p, n


def anchors(clip, local):
    """Project the two reference link origins, then resize in box axes.

    The facing robot uses the same coordinates after a half turn about Z.
    Keep anchors tied to the demonstration, not the accuracy of the IK solve.
    """
    ids = [clip.bodies.index(name) for name in MARKERS]
    original = np.asarray(clip.source_size)
    source, _ = project(local[:, ids], original / 2)
    dims = np.asarray(clip.size)
    region = dims.copy()
    if clip.agents == 2:
        region[0] = min(original[0], dims[0] / 2)
    mapped = source * (region / original)
    mapped[..., 0] += (dims[0] - region[0]) / 2
    # A former end face can be internal after lengthening the box.
    target, normal = project(mapped, dims / 2)
    return target, normal, target - source


def resize_hands(clip, local, ids):
    """Move the whole hand by its anchor displacement; leave fingers intact."""
    active = (
        (clip.contacts.detach().cpu().numpy() > 0).reshape(-1, 2, 6).any(-1)
    )
    for k in range(2):
        frames = np.flatnonzero(active[:, k])
        if not len(frames):
            raise ValueError("No labelled contact for hand")
        shift = clip.hand_shift[:, k].copy()
        for ax in range(3):
            shift[:, ax] = np.interp(
                np.arange(len(shift)), frames, shift[frames, ax]
            )
        hand = [*ids[6 * k : 6 * (k + 1)], ids[12 + 2 * k]]
        local[:, hand] += shift[:, None]
    return local
