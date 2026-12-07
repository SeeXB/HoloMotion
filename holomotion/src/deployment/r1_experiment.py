"""Bind an explicitly requested R1 trial to one unchanged model bundle."""

import hashlib
import json
from pathlib import Path


def qualification(bundle, config, authorization=None):
    """Keep the default simulation gate and separately record user trials."""
    if config.get("numerical_precision_passed") is False:
        raise RuntimeError("Numerical precision gate failed")
    simulation_passed = bool(
        config.get("simulation_passed", False)
        and config.get("exported_simulation_passed", False)
    )
    if authorization is None:
        if not simulation_passed:
            raise RuntimeError(
                "Native/exported full-clip simulation gate failed; "
                "this bundle has no explicit experimental authorization"
            )
        return dict(experimental=False, simulation_passed=True)
    authorization = Path(authorization)
    record = json.loads(authorization.read_text())
    expected = dict(
        schema="r1_operator_started_trial_v1",
        robot="r1",
        scope="operator_started_trial",
        acknowledged_simulation_failure=True,
        reference_clip=config["reference_clip"],
        checkpoint_sha256=config["source_checkpoint_sha256"],
        model_sha256=config["files"]["policy.onnx"],
        reference_sha256=config["files"]["reference.npz"],
        manifest_sha256=hashlib.sha256(
            (Path(bundle) / "manifest.json").read_bytes()
        ).hexdigest(),
    )
    if any(record.get(key) != value for key, value in expected.items()):
        raise RuntimeError(
            "Experimental authorization does not match this exact bundle"
        )
    if (
        not isinstance(record.get("user_request"), str)
        or not record["user_request"].strip()
    ):
        raise RuntimeError("Experimental authorization lacks the user request")
    return dict(
        experimental=True,
        simulation_passed=simulation_passed,
        authorization_sha256=hashlib.sha256(
            authorization.read_bytes()
        ).hexdigest(),
        reference_clip=config["reference_clip"],
        scope=record["scope"],
    )
