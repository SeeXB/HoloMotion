"""Check the paired initial models and V11 learning snapshots."""

import argparse
import hashlib
from pathlib import Path

import torch

from holomotion.src.agent.backbone import V9, fingerprint
from holomotion.src.agent.controller import ROLES, confirmed
from holomotion.src.agent.io import digest, encoded, read, write


def load(path):
    return torch.load(path, weights_only=False, mmap=True, map_location="cpu")


def tensor_digest(state):
    h = hashlib.sha256()
    for k, x in sorted(state.items()):
        h.update(encoded([k, str(x.dtype), list(x.shape)]).encode())
        h.update(
            x.detach()
            .cpu()
            .contiguous()
            .reshape(-1)
            .view(torch.uint8)
            .numpy()
            .tobytes()
        )
    return h.hexdigest()


def initial(root):
    assert read(root / "run.json")["mode"] == "formal"
    audit = {}
    for role in ROLES:
        p = root / role / "checkpoint_initial.pt"
        if not p.exists():
            p = next(
                (root / "resume_history").glob(
                    "*/" + role + "/checkpoint_initial.pt"
                )
            )
        current = load(p)
        base = load(V9 / role / "checkpoint_initial.pt")
        v9 = base["specification"]
        cfg = current["specification"]
        assert current["schedule"]["vector_steps"] == 0
        assert current["contact_transfer"]["version"] == 0
        assert current["contact_transfer"]["current"] is None
        models = {}
        for k in ("pi", "critic", "wm"):
            a, b = base[k], current[k]
            models[k] = dict(
                v9=tensor_digest(a),
                v11=tensor_digest(b),
                exact=sum(n in b and torch.equal(a[n], b[n]) for n in a),
                tensors=len(a),
            )
        changes = {
            k: [v9["arguments"][k], v]
            for k, v in cfg["arguments"].items()
            if v != v9["arguments"][k]
        }
        assert set(changes) == {"output", "max_vector_steps", "device"}
        assert all(
            fingerprint(root / "engine" / fname) == sha
            for fname, sha in cfg["source_sha256"].items()
        )
        audit[role] = dict(
            models=models,
            exact=all(v["v9"] == v["v11"] for v in models.values()),
            source_count=len(cfg["source_sha256"]),
            argument_changes=changes,
        )
    write(root / "initialization_audit.json", audit)
    return audit


def snapshots(root):
    info = read(root / "run.json")
    out = {}
    for step in range(2000, 10001, 2000):
        pair = []
        for role in ROLES:
            name = f"checkpoint_step_{step:07d}.pt"
            path = root / role / name
            if not path.exists():
                path = next(
                    (root / "resume_history").glob("*/" + role + "/" + name),
                    None,
                )
            if path is None:
                break
            q = load(path)
            state = q["contact_transfer"]
            assert step == q["schedule"]["vector_steps"] == state["step"]
            assert state["experiment"] == info["experiment_id"]
            assert state["memory_ref"] == digest(state["current"])
            v = state["version"]
            if v:
                assert (
                    confirmed(root, v)["active_digest"] == state["memory_ref"]
                )
            pair.append(
                dict(
                    role=role,
                    version=v,
                    digest=state["memory_ref"],
                    actor_sha256=tensor_digest(q["pi"]),
                    file_sha256=fingerprint(path),
                    actor_updates=q["schedule"]["actor_updates"],
                    world_updates=q["schedule"]["world_updates"],
                    dynamic_rng_bytes=state["random"].numel(),
                )
            )
        if len(pair) == 2:
            assert (
                pair[0]["version"] == pair[1]["version"]
                and pair[0]["digest"] == pair[1]["digest"]
            )
            out[str(step)] = pair
    write(root / "checkpoint_audit.json", out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    p = parser.parse_args().root.resolve()
    audit = initial(p)
    print(
        encoded(
            dict(
                exact={r: x["exact"] for r, x in audit.items()},
                checkpoints=list(snapshots(p)),
            )
        )
    )
