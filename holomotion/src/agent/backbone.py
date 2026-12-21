"""Build an isolated V9 runtime from verified historical sources."""

import hashlib
import shutil
from pathlib import Path

from holomotion.src.agent.io import read, write

ROOT = Path(__file__).resolve().parents[3]
V9 = ROOT / "outputs/hoi/grip_radius_v9_lift030_20261218/joint30k"
AGENT = Path("holomotion/src/agent")
CORE = Path("holomotion/src/algo/supermimic")


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise RuntimeError(f"Unexpected V9 integration point in {path.name}")
    path.write_text(text.replace(old, new))


def assemble(target):
    target.mkdir(parents=True, exist_ok=False)
    seen = {}
    for role in ("co", "solo"):
        old = V9 / role
        spec = read(old / "specification.json")
        if spec["contact_transfer"]["version"] != "grip_radius_v9":
            raise ValueError("Wrong baseline")
        if role == "co" and (
            spec["paired_world"]["architecture"] != "two_g1_one_box_v1"
            or spec["actor_frame"] != "facing_yaw_v1"
        ):
            raise ValueError("Wrong co architecture")
        if spec["arguments"] != read(V9 / (role + "_config.json"))["config"]:
            raise ValueError("V9 launch differs from saved config")
        for name, h in spec["source_sha256"].items():
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("Invalid V9 source path")
            src = old / "source_snapshot" / name
            if fingerprint(src) != h or seen.setdefault(name, h) != h:
                raise ValueError("V9 snapshot mismatch " + name)
            if name.startswith("thirdparties/"):
                if fingerprint(ROOT / name) != h:
                    raise ValueError("WEAVE changed")
                continue
            dst = target / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        write(target / (role + "_baseline.json"), spec)
    (target / "thirdparties").symlink_to(
        ROOT / "thirdparties", target_is_directory=True
    )
    # Preserve the namespace package resolution ahead of the working tree.
    for d in (target / "holomotion").rglob("*"):
        if (
            d.is_dir()
            and (ROOT / d.relative_to(target) / "__init__.py").exists()
            and not (d / "__init__.py").exists()
        ):
            (d / "__init__.py").write_text(
                "from pkgutil import extend_path\n__path__ = "
                "extend_path(__path__, __name__)\n"
            )
    shutil.copytree(
        ROOT / AGENT,
        target / AGENT,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".env*"),
    )
    # V9 was a 30k schedule. Ending at 10k must not compress blink_lr.
    replace(
        target / CORE / "training.py",
        "schedule.vector_steps, args.max_vector_steps, args.lr",
        "schedule.vector_steps, 30000, args.lr",
    )
    # Pass the sampled reset age instead of guessing the origin of imagination.
    replace(
        target / CORE / "imagination.py",
        "                    done.detach(),\n                )",
        "                    done.detach(),\n                    "
        'ep_step=s["ep_step"],\n                )',
    )
    # Report after the native update, outside captured kernels.
    key = "        if checkpoint_due or evaluation_due:\n"
    replace(
        target / CORE / "training.py",
        key,
        """        if task.exchange.finish_step(schedule, learner, event):
            save(f"offline_{schedule.vector_steps:07d}")
            task.exchange.note_offline()
            raise RuntimeError("V11 offline: saved recoverable learning state")
"""
        + key,
    )
    write(target / "baseline_hashes.json", seen)
    return seen
