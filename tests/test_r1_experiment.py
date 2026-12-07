"""Explicit trials preserve simulation evidence and hardware boundaries."""

import hashlib
import json

import pytest

from holomotion.src.deployment.r1_experiment import qualification


def artifact(tmp_path):
    config = dict(
        simulation_passed=False,
        exported_simulation_passed=False,
        numerical_precision_passed=True,
        reference_clip="sub10_largebox_032",
        source_checkpoint_sha256="checkpoint032",
        files={"policy.onnx": "policy032", "reference.npz": "reference032"},
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(config))
    record = dict(
        schema="r1_operator_started_trial_v1",
        robot="r1",
        scope="operator_started_trial",
        acknowledged_simulation_failure=True,
        reference_clip=config["reference_clip"],
        checkpoint_sha256=config["source_checkpoint_sha256"],
        model_sha256=config["files"]["policy.onnx"],
        reference_sha256=config["files"]["reference.npz"],
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        user_request="Upload these final models for operator-started trials",
    )
    auth = tmp_path / "experiment_authorization.json"
    auth.write_text(json.dumps(record))
    return config, auth


def test_default_launch_still_rejects_failed_simulation(tmp_path):
    config, _ = artifact(tmp_path)
    with pytest.raises(RuntimeError, match="simulation gate failed"):
        qualification(tmp_path, config)


def test_authorized_trial_does_not_relabel_simulation_success(tmp_path):
    config, auth = artifact(tmp_path)
    result = qualification(tmp_path, config, auth)
    assert result["experimental"] and not result["simulation_passed"]
    assert not config["simulation_passed"]
    assert not config["exported_simulation_passed"]


@pytest.mark.parametrize("changed", ["policy.onnx", "reference.npz"])
def test_trial_record_cannot_be_reused_for_other_artifacts(tmp_path, changed):
    config, auth = artifact(tmp_path)
    config["files"][changed] = "different"
    with pytest.raises(RuntimeError, match="exact bundle"):
        qualification(tmp_path, config, auth)


def test_manifest_change_invalidates_trial_record(tmp_path):
    config, auth = artifact(tmp_path)
    (tmp_path / "manifest.json").write_text("changed")
    with pytest.raises(RuntimeError, match="exact bundle"):
        qualification(tmp_path, config, auth)


def test_trial_never_overrides_failed_numerical_precision(tmp_path):
    config, auth = artifact(tmp_path)
    config["numerical_precision_passed"] = False
    with pytest.raises(RuntimeError, match="Numerical precision"):
        qualification(tmp_path, config, auth)
