"""The same two link-to-box displacements in PhysX and SuperMimic."""

import torch

from holomotion.scripts.weave_hoi.lift.dynamics import contact, points, rows
from holomotion.scripts.weave_hoi.lift.surfaces import MARKERS
from holomotion.src.env.reference_tracking.rotations import (
    quat_to_mat,
    so3_log,
)


class BoxTargets:
    def __init__(self, clip):
        self.c = clip
        ids = [clip.hand_names.index(name) for name in MARKERS]
        self.ids = torch.tensor(ids, device=clip.device)
        self.target = clip.hand_target
        self.normal = clip.hand_normal
        self.support = clip.contacts[:, ids] > 0
        self.rot = quat_to_mat(clip.box[:, 3:7])
        # The second G1 faces the first. Express both in the first role's axes.
        self.role = torch.stack(
            [clip.sign, clip.sign, torch.ones_like(clip.sign)], -1
        )

    def offsets(self, s, t, rot):
        """Signed XYZ in metres, using the link origins already in state."""
        marker = points(rows(s)).index_select(-2, self.ids)
        local = (marker - s[..., None, None, :3]) @ rot.unsqueeze(-3)
        return local * self.role[:, None, :] - self.target[t].unsqueeze(-3)

    def transitions(self, start, after, t):
        """Time-major transitions. t is the destination reference frame.

        Channels are the single rigid box, then L/R for each G1. Use the
        pre-reset endpoint for physics, exactly as for a model step.
        """
        rot = quat_to_mat(after[..., 3:7])
        ref = self.rot[t]
        dp = (
            (after[..., :3] - self.c.box[t, :3]).unsqueeze(-2) @ ref
        ).squeeze(-2)
        dw = so3_log(ref.transpose(-2, -1) @ rot)
        pose = torch.cat([dp / 0.05, dw / 0.2], -1)
        offset = self.offsets(after, t, rot)
        initial = self.offsets(start, t[0] - 1, quat_to_mat(start[..., 3:7]))
        previous = torch.cat([initial[None], offset[:-1]], 0)
        touch = contact(rows(after))
        prev_touch = torch.cat([contact(rows(start))[None], touch[:-1]], 0)
        # Subtract reference motion before measuring tangential drift. Never
        # call a planned regrasp, a face change, or free motion a slip.
        normal = self.normal[t]
        same = (normal == self.normal[t - 1]).all(-1)
        held = self.support[t] & self.support[t - 1] & same
        sliding = held.unsqueeze(-2) & prev_touch & touch
        tangent = (offset - previous) * (1 - normal.abs()).unsqueeze(-3)
        drift = tangent * sliding[..., None]
        hands = torch.cat((offset, drift), -1) / 0.02
        values = torch.cat((pose.unsqueeze(-2), hands.flatten(-3, -2)), -2)
        box = torch.ones_like(t[..., None], dtype=torch.bool)
        active = self.support[t].unsqueeze(-2).expand_as(touch)
        return (
            values,
            torch.cat((box, active.flatten(-2)), -1),
            torch.cat((box, touch.flatten(-2)), -1),
        )
