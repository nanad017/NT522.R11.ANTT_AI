"""Check original and transfer validation runs, including per-epoch checkpoint contents."""

import csv
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import yaml
from audit_bounded_rescore import audit
from safetensors import safe_open
from stage_xai_rescore import _code_overlay

from android_models.training.transfer_fixed import BACKBONES, VARIANTS, method_config

SEEDS = (13, 42, 2026)


def baseline(k, model, seed):
    name = "graphsage-fixed" if model == "graphsage" else f"fixed-gnn-s{seed}"
    return k / "xai-v2-collected" / name / "v1" / "apkdetect"


def collected(k, model, seed):
    with Path("archive/results/transfer-17/jobs.csv").open() as stream:
        (row,) = (
            r for r in csv.DictReader(stream) if r["model"] == model and int(r["seed"]) == seed
        )
    collector = row["collector"]
    name = collector.removeprefix("transfer17-")
    stage = k / "transfer-17"
    ref = (stage / f"{name}.accepted").read_text().strip()
    assert ref == row["ref"]
    folder = k / "xai-v2-collected" / collector / ("v" + ref.split("/")[-1])
    assert json.loads((folder / ".collected.json").read_text())["ref"] == ref
    assert (
        ref.rsplit("/", 1)[0]
        == json.loads((stage / name / "kernel-metadata.json").read_text())["id"]
    )
    root = folder / "apkdetect"
    provenance = json.loads((root / "provenance.json").read_text())
    assert (
        provenance["code_overlay_sha256"]
        == _code_overlay(stage / name / "run.ipynb")[1]
        == row["overlay_sha256"]
    )
    assert f"{model}:{seed}" in provenance["jobs"] and provenance["xai_splits"] == ["validation"]
    return root


def check(k, model):
    recipe = yaml.safe_load(Path("configs/models/fixed_epoch.yaml").read_text())["fixed_epoch"]
    backbone = VARIANTS[model][0] if model in VARIANTS else model
    for seed in SEEDS:
        base = baseline(k, backbone, seed)
        ref = json.loads((base / backbone / f"seed_{seed}/checkpoints/checkpoint.json").read_text())
        assert all(
            ref["training"][key] == value for key, value in recipe.items() if key in ref["training"]
        )
        assert ref["model"]["kind"] == backbone and ref["best_epoch"] == 15
        root = base if model == backbone else collected(k, model, seed)
        run = root / model / f"seed_{seed}"
        history = json.loads((run / "history.json").read_text())
        assert len(history) == 16 and all(np.isfinite(row["train_loss"]) for row in history)
        if model != backbone:
            method = method_config(model)
            if method["rank_weight"]:
                assert [h["rank_pairs"] for h in history] == [0] + [128] * 15
                assert all(h["negative_pool"] == 4180 for h in history[1:])
            if method["node_weight"]:
                assert history[0]["train_extra_loss"] > 0
            for i in range(17):
                ck = run / "checkpoints"
                if i < 16:
                    ck = ck / "epochs" / f"epoch_{i:02d}"
                    with ZipFile(ck / "training_state.pt") as z:
                        assert z.testzip() is None
                meta = json.loads((ck / "checkpoint.json").read_text())
                assert meta["method"] == method and meta["best_epoch"] == min(i, 15)
                for key in (
                    "architecture",
                    "model",
                    "seed",
                    "edge_use",
                    "train_sha_hash",
                    "batch_policy",
                ):
                    assert meta[key] == ref[key], (model, key)
                assert meta["training"] == {
                    **ref["training"],
                    "predict_splits": ["train", "validation"],
                }
                with safe_open(ck / "checkpoint.safetensors", framework="np") as state:
                    keys = state.keys()
                    assert keys and all(np.isfinite(state.get_tensor(key)).all() for key in keys)
        print(model, audit(root, root, seed, 16, model), flush=True)


if __name__ == "__main__":
    for name in sys.argv[2:] or BACKBONES:
        check(Path(sys.argv[1]), name)
