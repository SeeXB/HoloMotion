"""Write a synthetic R1 reference clip for the PPO smoke recipe."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from omegaconf import OmegaConf


def write_reference_clip(
    output_dir: Path,
    clip_name: str,
    *,
    root_pos: np.ndarray,
    root_rot: np.ndarray,
    dof_pos: np.ndarray,
    dof_names: list[str],
    body_names: list[str],
    fps: int,
) -> None:
    """Write one compact HoloMotion clip with XYZW root rotations."""
    frames = len(root_pos)
    output_dir.mkdir(parents=True, exist_ok=False)
    shard = "shard.h5"
    with h5py.File(output_dir / shard, "x") as h5:
        h5["ref_root_pos"] = root_pos
        h5["ref_root_rot"] = root_rot
        h5["ref_dof_pos"] = dof_pos
    manifest = {
        "version": 1,
        "dof_names": dof_names,
        "body_names": body_names,
        "hdf5_shards": [{"file": shard}],
        "clips": {
            clip_name: {
                "shard": 0,
                "start": 0,
                "length": frames,
                "metadata": {"motion_fps": fps},
            },
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    from holomotion.scripts.tools.smoke_r1_isaaclab import ROBOT_CFG

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    robot = OmegaConf.load(ROBOT_CFG).robot
    dof_names = list(robot.dof_names)
    frames = 120
    root_pos = np.zeros((frames, 3), dtype=np.float32)
    root_pos[:, 2] = 0.8
    root_rot = np.zeros((frames, 4), dtype=np.float32)
    root_rot[:, 3] = 1.0

    write_reference_clip(
        args.output_dir,
        "r1_zero_pose",
        root_pos=root_pos,
        root_rot=root_rot,
        dof_pos=np.zeros((frames, len(dof_names)), dtype=np.float32),
        dof_names=dof_names,
        body_names=list(robot.body_names),
        fps=50,
    )


if __name__ == "__main__":
    main()
