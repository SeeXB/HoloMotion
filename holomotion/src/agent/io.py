"""Single-writer immutable versions and atomic snapshots."""

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import yaml


def read(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except FileNotFoundError:
        return default


def encoded(x):
    return json.dumps(
        x,
        separators=(",", ":"),
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
    )


def digest(x):
    return hashlib.sha256(encoded(x).encode()).hexdigest()


def write(p, x):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile("w", dir=p.parent, delete=False) as f:
        f.write(encoded(x))
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, p)


def append(p, x):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    with p.open("a") as f:
        f.write(encoded(x) + "\n")


def lines(p):
    if not p.exists():
        return []
    rows = []
    for s in p.read_text().splitlines(keepends=True):
        if s.endswith("\n"):
            rows.append(json.loads(s))
    return rows


def config():
    return yaml.safe_load(
        Path(__file__).with_name("agent_config.yaml").read_text()
    )


def runtime(root):
    return read(Path(root) / "run.json")["config"]


def millis():
    return time.time_ns() // 1000000
