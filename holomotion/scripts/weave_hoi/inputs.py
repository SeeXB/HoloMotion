"""Pair Weave G1 physical trajectories with retargeted hand plans."""

import hashlib
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from holomotion.src.env.reference_tracking.rotations import quat_to_mat

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("WEAVE_ROOT", ROOT / "data/weave")).expanduser()
WEAVE = ROOT / "thirdparties/hoi/Weave"
PIN = "d839eb298358b71aedd0407c7ba9bbb05c14e05e"
HASHES = {
    name: sha
    for sha, name in (
        line.split()
        for line in Path(__file__)
        .with_name("SHA256SUMS")
        .read_text()
        .splitlines()
    )
}
DT = 0.02
# MotionCommandCfg.future_offsets in Weave. The current frame is handled
# separately and the remaining offsets are only for known reference hands.
PREVIEW = (5, 10, 15, 20)


def fingers():
    """Follow the object contact sensor's body order in upstream env_cfg."""
    rev = subprocess.check_output(
        ["git", "-C", str(WEAVE), "rev-parse", "HEAD"], text=True
    ).strip()
    if rev != PIN:
        raise ValueError("Initialize the pinned Weave submodule")
    path = (
        WEAVE / "source/g1_hoi_learning/g1_hoi_learning/tasks/hoi/env_cfg.py"
    )
    source = (
        path.read_text()
        .split("# robot.body_names order", 1)[1]
        .split("]", 1)[0]
    )
    order = re.findall(r'Robot/([\w]+)"', source)
    config = yaml.safe_load((WEAVE / "configs/track/train.yaml").read_text())
    patterns = config["env"]["rewards"]["contact"]["params"]["hand_body_names"]
    ids = [
        i
        for i, n in enumerate(order)
        if any(re.fullmatch(p, n) for p in patterns)
    ]
    if len(set(order)) != 54 or len(ids) != 12:
        raise ValueError("Unknown Weave body layout")
    return {order[i]: i for i in ids}


def verified(kind, split):
    (name,) = [n for n in HASHES if n.startswith(f"{kind}/{split}/")]
    path = DATA / name
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != HASHES[name]:
            raise ValueError(f"Invalid digest for {name}")
    return np.load(path, allow_pickle=False)


def layout(f):
    names = f["motion_names"].tolist()
    lengths = f["motion_lengths"].astype(np.int64)
    if (
        len(set(names)) != len(lengths)
        or len(names) != len(lengths)
        or (lengths <= 32).any()
    ):
        raise ValueError("Invalid smallbox clip boundaries")
    if f["fps"].item() != 50 or set(f["object_names"]) != {"smallbox"}:
        raise ValueError("Expected 50 Hz smallbox trajectories")
    return names, lengths


def starts(lengths, horizon, device):
    """Return indices whose next horizon frames belong to the same clip."""
    lens = torch.as_tensor(lengths, device=device)
    last = torch.repeat_interleave(lens.cumsum(0), lens)
    rows = torch.arange(len(last), device=device)
    return rows[rows + horizon < last]


def tensor(value, device):
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite Weave data")
    return torch.as_tensor(
        np.ascontiguousarray(value), device=device, dtype=torch.float32
    )


@dataclass
class Clips:
    names: list
    lengths: np.ndarray
    state: tuple
    hands: torch.Tensor
    velocity: torch.Tensor
    contact: torch.Tensor
    plan: tuple | None = None

    def at(self, index):
        return tuple(t[index] for t in self.state)

    def windows(self, horizon):
        return starts(self.lengths, horizon, self.hands.device)

    def with_preview(self):
        from dataclasses import replace

        hands, labels = self.plan
        lens = torch.as_tensor(self.lengths, device=hands.device)
        last = torch.repeat_interleave(lens.cumsum(0) - 1, lens)
        t = torch.arange(len(last), device=hands.device)
        indices = torch.minimum(
            t[:, None] + t.new_tensor(PREVIEW), last[:, None]
        )
        delta = hands[indices] - hands[:, None]
        return replace(
            self,
            plan=(
                hands,
                labels,
                delta.flatten(1, 2),
                labels[indices].flatten(1),
            ),
        )


def load(split, device, with_plan):
    cols = list(fingers().values())
    with verified("rollout", split) as f:
        names, lengths = layout(f)
        p, q, v, w = [
            tensor(f["object_" + field + "_w"], device)
            for field in ("pos", "quat", "lin_vel", "ang_vel")
        ]
        if len(p) != sum(lengths) or (q.norm(dim=-1) - 1).abs().max() > 1e-3:
            raise ValueError("Invalid position or rotation data")
        empty = p[:, :0]
        state = (p, quat_to_mat(q), v, w, empty, empty)
        clips = Clips(
            names,
            lengths,
            state,
            tensor(f["body_pos_w"][:, cols], device),
            tensor(f["body_lin_vel_w"][:, cols], device),
            tensor(f["contact_label"][:, cols], device),
        )
    if with_plan:
        clips.plan = load_plan(split, clips, cols, device)
    return clips


def check_disjoint(train, test):
    def groups(data):
        return {s.split("_v")[0] for s in data.names}

    if groups(train) & groups(test):
        raise ValueError("A demonstration appears in both splits")


def match_frames(names, lengths, rollout_names, rollout_lengths):
    offset = np.cumsum(lengths) - lengths
    table = {
        name: (i, n) for name, i, n in zip(names, offset, lengths, strict=True)
    }
    matched = []
    for name, n in zip(rollout_names, rollout_lengths, strict=True):
        key = name.removesuffix("__policy_rollout")
        if key not in table or table[key][1] != n:
            raise ValueError(f"No aligned reference for {name}")
        matched.append(np.arange(n) + table[key][0])
    return np.concatenate(matched)


def load_plan(split, clips, cols, device):
    with verified("reference", split) as f:
        index = match_frames(*layout(f), clips.names, clips.lengths)
        # Use initial box positions only to verify the shared origin.
        first = np.cumsum(clips.lengths) - clips.lengths
        origin = tensor(f["object_pos_w"][index[first]], device)
        if (origin - clips.state[0][first]).norm(dim=-1).max() > 1e-3:
            raise ValueError("Reference and rollout origins disagree")
        hands = tensor(f["body_pos_w"][:, cols][index], device)
        labels = tensor(f["contact_label"][:, cols][index], device)
    return hands, labels
