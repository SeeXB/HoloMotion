"""Publish a native rolling checkpoint with space for one disk replay."""

import os
import shutil
import tempfile
from pathlib import Path

from holomotion.scripts.weave_hoi.lift.native import rolling_checkpoint


def _publish(source, dest):
    pending = dest.with_suffix(".pt.tmp")
    shutil.copyfile(source, pending)
    with pending.open("rb") as f:
        os.fsync(f.fileno())
    pending.replace(dest)


def staged_checkpoint(path, bundle, *, staging):
    """Keep the old replay until its successor is complete in staging.

    The link is only live while copying the complete new replay onto disk.
    On failure, retain the staging directory and the last readable file.
    """
    recovery = path.with_name("checkpoint_recovery.pt")
    if path.stem == "checkpoint_initial" or not recovery.exists():
        return rolling_checkpoint(path, bundle)

    folder = Path(tempfile.mkdtemp(prefix="lift-", dir=staging)).resolve()
    snapshot = folder / path.name
    rolling_checkpoint(snapshot, bundle)
    final = path.stem == "checkpoint_final"
    full = snapshot if final else folder / recovery.name
    if not final:
        _publish(snapshot, path)
    # Only this run's rolling file can be replaced. Model snapshots and
    # previous experiments are never moved to the staging filesystem.
    link = recovery.with_suffix(".pt.link")
    link.symlink_to(full)
    link.replace(recovery)
    _publish(full, recovery)
    if final:
        recovery.replace(path)
    else:
        snapshot.unlink()
    full.unlink()
    folder.rmdir()
