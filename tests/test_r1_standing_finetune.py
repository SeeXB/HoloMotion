"""Fine-tune model lineage and retain an unchanged box reference."""

import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
from torch import nn

from holomotion.scripts.training.export_supermimic import (
    select_reference_manifest,
)
from holomotion.scripts.training.prepare_r1_standing_finetune import prepare
from holomotion.src.algo.supermimic.checkpoint import initialize_finetuning


def model_fixture(tmp_path):
    learner = SimpleNamespace(
        **{name: nn.Linear(2, 2) for name in ("wm", "pi", "critic")}
    )
    spec = dict(
        actor_observation_dim=84,
        goal_dim=670,
        robot_contract={"joints": ["r1"]},
        parameters={"actor": 6},
        arguments={"profile": "paper", "hist": 10, "goal_frames": 10},
    )
    weights = {
        name: {
            k: torch.ones_like(v)
            for k, v in getattr(learner, name).state_dict().items()
        }
        for name in ("wm", "pi", "critic")
    }
    checkpoint = tmp_path / "parent.pt"
    torch.save(
        dict(specification=spec, schedule={"actor_updates": 20000}, **weights),
        checkpoint,
    )
    return learner, spec, checkpoint


def test_finetune_inherits_models_and_records_fresh_learning_state(tmp_path):
    learner, spec, checkpoint = model_fixture(tmp_path)
    report = initialize_finetuning(checkpoint, learner, spec)
    for name in ("wm", "pi", "critic"):
        for value in getattr(learner, name).state_dict().values():
            torch.testing.assert_close(value, torch.ones_like(value))
    assert report["parent_actor_updates"] == 20000
    assert report["replay_reset"] and report["optimizers_reset"]


def test_invalid_transfer_rejects_before_any_live_model_changes(tmp_path):
    learner, spec, checkpoint = model_fixture(tmp_path)
    before = {
        n: {k: v.clone() for k, v in getattr(learner, n).state_dict().items()}
        for n in ("wm", "pi", "critic")
    }
    source = torch.load(checkpoint, weights_only=False)
    source["critic"]["weight"] = torch.zeros(3, 3)
    torch.save(source, checkpoint)
    with pytest.raises(ValueError, match="Invalid fine-tuning weights"):
        initialize_finetuning(checkpoint, learner, spec)
    for name in before:
        for key, value in before[name].items():
            torch.testing.assert_close(
                getattr(learner, name).state_dict()[key], value
            )


def test_mixed_standing_data_keeps_original_clip_and_static_frame_zero(
    tmp_path,
):
    source = tmp_path / "source"
    source.mkdir()
    arrays = {
        "ref_dof_pos": np.arange(44 * 26, dtype=np.float32).reshape(44, 26),
        "ref_root_pos": np.zeros((44, 3), dtype=np.float32),
    }
    with h5py.File(source / "motions.h5", "w") as stream:
        for name, values in arrays.items():
            stream[name] = values
    manifest = dict(
        robot="r1",
        dataset_id="test",
        clips={"003": dict(shard=0, start=0, length=44)},
        hdf5_shards=[dict(file="motions.h5")],
        provenance={},
    )
    path = source / "manifest.json"
    path.write_text(json.dumps(manifest))
    output = tmp_path / "mixed"
    result = prepare(path, output, 10)
    assert len(result["clips"]) == 2
    with h5py.File(output / "motions.h5") as stream:
        for name, values in arrays.items():
            np.testing.assert_array_equal(stream[name][:44], values)
            np.testing.assert_array_equal(
                stream[name][44:], np.repeat(values[:1], 501, axis=0)
            )
    original = path.read_bytes()
    selection = select_reference_manifest(
        output / "manifest.json", "003", tmp_path / "selection"
    )
    assert list(json.loads(selection.read_text())["clips"]) == ["003"]
    assert path.read_bytes() == original
