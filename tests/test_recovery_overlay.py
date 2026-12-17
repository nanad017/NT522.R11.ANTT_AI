import base64
import hashlib
import json
from pathlib import Path

import pytest


@pytest.mark.parametrize("quote", ["'", '"'])
def test_overlay_from_training_notebook(tmp_path, monkeypatch, quote):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from stage_xai_rescore import _code_overlay

    raw = b"frozen training code"
    encoded = base64.b64encode(raw).decode()
    cell = {"source": [f"raw = base64.b64decode({quote}{encoded}{quote})"]}
    notebook = tmp_path / "run.ipynb"
    notebook.write_text(json.dumps({"cells": [cell]}))
    assert _code_overlay(notebook) == (encoded, hashlib.sha256(raw).hexdigest())


def test_final_report_can_be_recovered_without_replacing_predictions(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from summarize_fixed_epoch_curves import load_epoch

    original = tmp_path / "training"
    extra = tmp_path / "recovery"
    frozen = original / "model/seed_2026/metrics/predictions.parquet"
    frozen.parent.mkdir(parents=True)
    frozen.touch()
    name = "xai_v2/model-2026-validation-v2.json"
    for root in (extra, original):
        report = root / name
        report.parent.mkdir(parents=True)
        report.touch()
        assert load_epoch([], [original, extra], "model", 2026, 16) == (frozen, report)


@pytest.mark.parametrize("compressed", [True, False])
def test_recovery_mount_checks_content(tmp_path, monkeypatch, compressed):
    from zipfile import ZipFile

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from stage_recall_recovery import prepare_saved

    mount = tmp_path / ("bundle" if compressed else "datasets/owner/bundle")
    mount.mkdir(parents=True)
    name = "model/checkpoint.json"
    if compressed:
        with ZipFile(mount / "saved.zip", "w") as archive:
            archive.writestr(name, b"checkpoint")
    else:
        (mount / "model").mkdir()
        (mount / name).write_bytes(b"checkpoint")
    target = tmp_path / "saved"
    manifest = {name: hashlib.sha256(b"checkpoint").hexdigest()}
    prepare_saved(tmp_path, "owner/bundle", target, manifest)
    assert (target / name).read_bytes() == b"checkpoint"
    with pytest.raises(ValueError, match="Recovery input mismatch"):
        prepare_saved(tmp_path, "owner/bundle", target, {name: "bad"})


def test_replay_masks_only_target_graph(monkeypatch):
    import torch
    from torch_geometric.data import Batch, Data

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from probe_validation_batch import replay_scorer

    batch = Batch.from_data_list([Data(x=torch.ones(n, 2)) for n in (1, 2, 3)])

    def model(x, edges, group):
        return torch.stack([x.sum(), x.sum() * 2, x.sum() * 3])

    score = replay_scorer(model, batch, 1, {"network": 0})
    assert score({"network"}) == 20
    assert score(set()) == 24
    assert batch.x.eq(1).all()
