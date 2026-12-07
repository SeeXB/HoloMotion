"""Mix an unchanged R1 box clip with a long measured official-Stance clip."""

import argparse
import copy
import json
from pathlib import Path

import h5py
import numpy as np

from holomotion.src.utils.artifacts import atomic_json, fingerprint


def prepare(source, output, seconds=60):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty dataset output")
    metadata = json.loads(source.read_text())
    if metadata["robot"] != "r1" or len(metadata["clips"]) != 1:
        raise ValueError("Expected one R1 source clip")
    original = next(iter(metadata["clips"].values()))
    shard = source.parent / metadata["hdf5_shards"][original["shard"]]["file"]
    if seconds < 10 or not np.isfinite(seconds):
        raise ValueError("Standing reference must cover at least 10 seconds")
    length = round(seconds * 50) + 1
    output.mkdir(parents=True, exist_ok=True)
    with h5py.File(shard) as src, h5py.File(output / "motions.h5", "w") as dst:
        for name in src:
            data = src[name][
                original["start"] : original["start"] + original["length"]
            ]
            if not np.isfinite(data).all():
                raise ValueError(f"Nonfinite source: {name}")
            standing = np.repeat(data[:1], length, axis=0)
            dst[name] = np.concatenate((data, standing))
            np.testing.assert_array_equal(dst[name][: len(data)], data)
    metadata = copy.deepcopy(metadata)
    metadata["dataset_id"] += "_standing_finetune"
    original["shard"], original["start"] = 0, 0
    metadata["clips"] = {next(iter(metadata["clips"])): original}
    metadata["clips"][f"r1_official_stance_{seconds:g}s"] = dict(
        shard=0,
        start=original["length"],
        length=length,
        motion_fps=50,
        metadata=dict(source_id="measured_official_stance", motion_fps=50),
    )
    metadata["hdf5_shards"] = [dict(file="motions.h5")]
    metadata["provenance"]["standing_finetune"] = dict(
        source_manifest=str(source.resolve()),
        source_manifest_sha256=fingerprint(source),
        source_motion_sha256=fingerprint(shard),
        standing_seconds=seconds,
        source_frame=0,
        original_clip_unchanged=True,
        standing_root_and_joints_constant=True,
        interaction_rewards=False,
        reset_sampling="Uniform across original and standing clips",
    )
    atomic_json(output / "manifest.json", metadata)
    atomic_json(
        output / "validation.json",
        dict(
            checks_passed=True,
            original_clip_unchanged=True,
            pure_standing_frames=length,
            input_sha256={
                str(p.resolve()): fingerprint(p) for p in (source, shard)
            },
            output_sha256={
                p.name: fingerprint(p)
                for p in (output / "manifest.json", output / "motions.h5")
            },
        ),
    )
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=60)
    args = parser.parse_args()
    print(
        json.dumps(
            prepare(args.source, args.output, args.seconds)["clips"], indent=2
        )
    )


if __name__ == "__main__":
    main()
