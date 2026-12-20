"""Recover a WEAVE run with the native episode-boundary contract."""

import json
from pathlib import Path

import torch

from holomotion.src.algo.supermimic.checkpoint import validate_checkpoint

CONTRACT = Path(__file__).with_name("graph_resume.json")


def pack_replay(replay):
    """Store shared endpoints once, preserving all reset exceptions."""
    if "data" not in replay or not replay["size"]:
        return replay
    data = dict(replay["data"])
    delta = {}
    for key, source, shift in (("s1", "s", -1), ("a_prev", "a", 1)):
        x = data.pop(key)
        y = data[source]
        # Always save the open edge. No continuity assumption at resets or
        # the cursor wrap. Compare bits to preserve signed zeros and NaNs.
        changed = torch.ones(x.shape[:2], dtype=torch.bool)
        src = y[1:] if shift < 0 else y[:-1]
        dst = x[:-1] if shift < 0 else x[1:]
        mask = changed[:-1] if shift < 0 else changed[1:]
        for a, b, m in zip(
            src.split(16), dst.split(16), mask.split(16), strict=True
        ):
            m.copy_((a.view(torch.int32) != b.view(torch.int32)).any(-1))
        delta[key] = (changed, x[changed])
    return dict(replay, data=data, lift_endpoints_v1=delta)


def unpack_replay(replay):
    if "lift_endpoints_v1" not in replay:
        return replay
    result = dict(replay)
    delta = result.pop("lift_endpoints_v1")
    data = result["data"] = dict(replay["data"])
    for key, source, shift in (("s1", "s", -1), ("a_prev", "a", 1)):
        mask, values = delta[key]
        value = torch.roll(data[source], shifts=shift, dims=0)
        value[mask] = values
        data[key] = value
    return result


def validate_resume(bundle, spec):
    """Allow a pinned eager-to-graph execution change only for this task."""
    saved = bundle["specification"]
    if saved.get("contact_transfer") != spec.get("contact_transfer"):
        raise ValueError("Contact transfer recipe changed")
    for key in (
        "task",
        "joint",
        "reference",
        "weave_sha",
        "control_scale",
        "control_offset",
    ):
        if saved[key] != spec[key]:
            raise ValueError(f"Lift resume changed {key}")
    check = spec
    if saved["source_sha256"] != spec["source_sha256"]:
        contract = json.loads(CONTRACT.read_text())
        before, after = saved["source_sha256"], spec["source_sha256"]
        changes = {
            name: [before.get(name), after.get(name)]
            for name in before.keys() | after.keys()
            if before.get(name) != after.get(name)
        }
        # The manifest cannot include its own digest.
        manifest = str(CONTRACT.relative_to(CONTRACT.parents[4]))
        if (
            changes.pop(manifest, None) != [None, after[manifest]]
            or changes != contract
        ):
            raise ValueError("Unreviewed source change in WEAVE graph resume")
        flags = dict(
            compile=[False, True],
            training_cuda_graph=[False, True],
            pi_microbatch=[256, 4096],
        )
        args = spec["arguments"].copy()
        for key, pair in flags.items():
            if [saved["arguments"][key], args[key]] != pair:
                raise ValueError(f"Unexpected graph migration for {key}")
            args[key] = pair[0]
        spec["graph_migration"] = dict(execution=flags, sources=changes)
        check = dict(spec, arguments=args, source_sha256=before)
    migrating = validate_checkpoint(bundle, check)
    bundle["replay"] = unpack_replay(bundle["replay"])
    return migrating
