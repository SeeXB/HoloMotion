"""Task extension, legacy selection and controller launch boundaries."""

import fcntl
import json
import os
from types import SimpleNamespace

import pytest

from holomotion.src.deployment import r1_launcher as launcher


def registry_fixture(tmp_path):
    entries = {}
    for name, clip in (
        ("003", "box003"),
        ("032", "box032"),
        ("003-22k", "box003"),
    ):
        bundle = tmp_path / "models" / name
        bundle.mkdir(parents=True)
        (bundle / "manifest.json").write_text(
            json.dumps(dict(robot="r1", reference_clip=clip))
        )
        entries[name] = dict(bundle=str(bundle), reference_clip=clip)
    entries["003"].update(
        bundle_env="R1_003_BUNDLE", replay_env="R1_003_REPLAY"
    )
    entries["032"]["experimental_authorization"] = "models/032/auth.json"
    entries["003-22k"]["replay"] = "validation/old22k.npz"
    path = tmp_path / "tasks.json"
    path.write_text(
        json.dumps(
            dict(schema="r1_tasks_v1", default_task="003", tasks=entries)
        )
    )
    return path, launcher.load_registry(path)


def test_default_profile_preserves_003_without_trial_authorization(tmp_path):
    _, registry = registry_fixture(tmp_path)
    task = launcher.resolve_task(tmp_path, registry, environment={})
    assert task.name == "003" and task.authorization is None
    assert task.replay == tmp_path / "models/003/preflight_replay.npz"


def test_add_motion_by_config_without_launcher_changes(tmp_path):
    path, registry = registry_fixture(tmp_path)
    registry["tasks"]["new-motion"] = dict(registry["tasks"]["003"])
    registry["default_task"] = "new-motion"
    path.write_text(json.dumps(registry))
    task = launcher.resolve_task(
        tmp_path, launcher.load_registry(path), environment={}
    )
    assert task.name == "new-motion"


def test_profile_alias_retains_its_explicit_replay(tmp_path):
    _, registry = registry_fixture(tmp_path)
    registry["tasks"]["003-alias"] = dict(
        registry["tasks"]["003"], replay="alias.npz"
    )
    task = launcher.resolve_task(
        tmp_path, registry, "003-alias", environment={}
    )
    assert task.replay == tmp_path / "alias.npz"


def test_existing_003_override_selects_matching_rollback_replay(tmp_path):
    _, registry = registry_fixture(tmp_path)
    environment = {"R1_003_BUNDLE": registry["tasks"]["003-22k"]["bundle"]}
    task = launcher.resolve_task(
        tmp_path, registry, "003", environment=environment
    )
    assert task.replay == tmp_path / "validation/old22k.npz"
    environment["R1_003_REPLAY"] = "custom.npz"
    task = launcher.resolve_task(
        tmp_path, registry, "003", environment=environment
    )
    assert task.replay == tmp_path / "custom.npz"


def test_unknown_or_wrong_motion_cannot_resolve_to_another_task(tmp_path):
    _, registry = registry_fixture(tmp_path)
    with pytest.raises(ValueError, match="Unknown task"):
        launcher.resolve_task(tmp_path, registry, "missing", environment={})
    with pytest.raises(ValueError, match="does not match"):
        launcher.resolve_task(
            tmp_path,
            registry,
            "003",
            bundle=registry["tasks"]["032"]["bundle"],
            environment={},
        )


def test_check_only_invokes_preflight_and_keeps_trial_record(
    tmp_path, monkeypatch
):
    _, registry = registry_fixture(tmp_path)
    task = launcher.resolve_task(tmp_path, registry, "032", environment={})
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(launcher.subprocess, "run", run)
    monkeypatch.setattr(
        launcher.os, "execv", lambda *_: pytest.fail("Check attempted control")
    )
    assert launcher.launch(tmp_path, task) == 0
    assert len(calls) == 1
    assert "holomotion.src.deployment.r1_preflight" in calls[0]
    assert "--experimental-authorization" in calls[0]
    assert "--enable-robot" not in calls[0]


def test_failed_preflight_cannot_start_controller(tmp_path, monkeypatch):
    _, registry = registry_fixture(tmp_path)
    task = launcher.resolve_task(tmp_path, registry, environment={})
    monkeypatch.setattr(
        launcher.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=7),
    )
    monkeypatch.setattr(
        launcher.os,
        "execv",
        lambda *_: pytest.fail("Failed check attempted control"),
    )
    assert launcher.launch(tmp_path, task, run=True) == 7


def test_legacy_lock_blocks_every_task_before_preflight(tmp_path, monkeypatch):
    _, registry = registry_fixture(tmp_path)
    task = launcher.resolve_task(tmp_path, registry, "032", environment={})
    lock_path = tmp_path / "not_for_commit/r1_deploy/validation/003.lock"
    lock_path.parent.mkdir(parents=True)
    monkeypatch.setattr(
        launcher.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("Already locked"),
    )
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="Another R1 launcher"):
            launcher.launch(tmp_path, task)


def test_control_exec_keeps_lock_and_same_trial_record(tmp_path, monkeypatch):
    _, registry = registry_fixture(tmp_path)
    task = launcher.resolve_task(tmp_path, registry, "032", environment={})
    monkeypatch.setattr(
        launcher.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0),
    )
    monkeypatch.setattr(launcher, "existing_robot_runtimes", lambda: [])
    inherit, real_inherit = [], os.set_inheritable

    class MockExecError(Exception):
        pass

    def set_inheritable(fd, flag):
        inherit.append(fd)
        real_inherit(fd, flag)

    def fake_exec(_python, command):
        assert inherit and os.get_inheritable(inherit[0])
        assert "--enable-robot" in command
        assert command[
            command.index("--experimental-authorization") + 1
        ] == str(task.authorization)
        raise MockExecError  # No hardware command is executed by this test.

    monkeypatch.setattr(launcher.os, "set_inheritable", set_inheritable)
    monkeypatch.setattr(launcher.os, "execv", fake_exec)
    with pytest.raises(MockExecError):
        launcher.launch(tmp_path, task, run=True, interface="lo")


def test_process_guard_finds_python_controller_without_bridge(tmp_path):
    proc = tmp_path / "123"
    proc.mkdir()
    (proc / "cmdline").write_bytes(
        b"python\0-m\0holomotion.src.deployment.supermimic_r1\0"
    )
    assert launcher.existing_robot_runtimes(tmp_path) == ["123"]
