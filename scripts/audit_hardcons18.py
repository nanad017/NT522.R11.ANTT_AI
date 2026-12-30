"""Audit all 33 Round-18 validation runs (hc18_*), including per-epoch checkpoints."""
import csv
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import yaml
from audit_bounded_rescore import audit
from safetensors import safe_open
from stage_xai_rescore import _code_overlay

from android_models.training.hardcons_fixed import SPECS, method_config
from android_models.training.late_b2 import WEIGHTS

SEEDS = (13, 42, 2026)


def collected(k: Path, model: str, seed: int) -> Path:
    campaign, prefix = ("late-b2-20", "resume20-") if model in WEIGHTS else ("hardcons-18", "hc18-")
    with Path(f"archive/results/{campaign}/jobs.csv").open() as stream:
        (row,) = (
            r for r in csv.DictReader(stream) if r["model"] == model and int(r["seed"]) == seed
        )
    collector = row["collector"]
    stem = collector.removeprefix(prefix)
    stage = k / ("resume-b2-20" if model in WEIGHTS else campaign)
    ref = (stage / f"{stem}.accepted").read_text().strip()
    assert ref == row["ref"]
    folder = k / "xai-v2-collected" / collector / ("v" + ref.split("/")[-1])
    assert json.loads((folder / ".collected.json").read_text())["ref"] == ref
    assert ref.rsplit("/", 1)[0] == json.loads((stage / stem / "kernel-metadata.json").read_text())["id"]
    root = folder / "apkdetect"
    provenance = json.loads((root / "provenance.json").read_text())
    assert (
        provenance["code_overlay_sha256"]
        == _code_overlay(stage / stem / "run.ipynb")[1]
        == row["overlay_sha256"]
    )
    assert f"{model}:{seed}" in provenance["jobs"] and provenance["xai_splits"] == ["validation"]
    return root


def check(k: Path, model: str) -> None:
    config = yaml.safe_load(Path("configs/models/fixed_epoch.yaml").read_text())
    recipe = config["fixed_epoch"]
    method = (dict(config["methods"]["gcn_res64_s02"], node_weight=WEIGHTS[model],
                   paired_start_epoch_index=12) if model in WEIGHTS else method_config(model))
    for seed in SEEDS:
        root = collected(k, model, seed)
        run = root / model / f"seed_{seed}"
        history = json.loads((run / "history.json").read_text())
        assert len(history) == 16 and all(np.isfinite(row["train_loss"]) for row in history)
        if method["rank_weight"]:
            assert [h["rank_pairs"] for h in history] == [0] + [128] * 15
            assert all(h["negative_pool"] == 4180 for h in history[1:])
        if model in WEIGHTS:
            provenance = json.loads((root / "provenance.json").read_text())
            assert provenance["parent_ref"] == "hiulhuy/apkdetect-bounded-birch-ridge/1"
            assert provenance["resume_epoch_index"] == 12
            base = k / "xai-v2-collected/bounded-gcn_res64_s02/v1/apkdetect/gcn_res64_s02"
            assert history[:12] == json.loads((base / f"seed_{seed}/history.json").read_text())[:12]
            assert [h["dropout_views"] for h in history[12:]] == [2] * 4
            assert [h["node_weight"] for h in history[12:]] == [WEIGHTS[model]] * 4
            for row in history[12:]:
                loss = row["train_extra_loss"]
                assert np.isfinite(loss) and (loss > 0 if row["node_weight"] else loss == 0)
        elif method["node_weight"]:
            assert history[0]["train_extra_loss"] > 0
        for i in range(17):
            ck = run / "checkpoints"
            if i < 16:
                ck = ck / "epochs" / f"epoch_{i:02d}"
                with ZipFile(ck / "training_state.pt") as z:
                    assert z.testzip() is None
            if model in WEIGHTS and i < 12:
                for name in ("checkpoint.json", "checkpoint.safetensors", "training_state.pt"):
                    rel = f"seed_{seed}/checkpoints/epochs/epoch_{i:02d}/{name}"
                    digest = hashlib.sha256((ck / name).read_bytes()).hexdigest()
                    assert digest == provenance["inherited_sha256"][rel]
                    assert digest == hashlib.sha256((base / rel).read_bytes()).hexdigest()
                continue
            meta = json.loads((ck / "checkpoint.json").read_text())
            assert meta["method"] == method and meta["best_epoch"] == min(i, 15)
            assert meta["model"]["kind"] == method.get("backbone", "gcn")
            assert all(meta["training"][key] == value for key, value in recipe.items() if key in meta["training"])
            assert meta["training"]["predict_splits"] == ["train", "validation"]
            with safe_open(ck / "checkpoint.safetensors", framework="np") as state:
                keys = list(state.keys())
                assert keys and all(np.isfinite(state.get_tensor(key)).all() for key in keys)
        print(model, seed, audit(root, root, seed, 16, model), flush=True)


if __name__ == "__main__":
    models = sys.argv[2:] or list(SPECS.keys())
    for name in models:
        check(Path(sys.argv[1]), name)
    tag = "LATE20" if set(models) == set(WEIGHTS) else "HC18"
    print(f"{tag}_AUDIT_OK ({len(models)} models x 3 seeds)")
