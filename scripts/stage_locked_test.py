"""One frozen Hard Consistent candidate. Reuse the training notebook and original validation scores."""

import hashlib
import inspect
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
from stage_recall_recovery import prepare_saved
from stage_xai_rescore import _code_overlay

MODEL = "gcn_fpr_hard_consistent"


def evaluate(saved, work, data, cache, source, model_name):
    import shutil
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import pandas as pd
    import torch

    from android_models.features.graph_cache import GraphCache
    from android_models.training.fast_gnn import predict
    from android_models.training.gnn import load_trained_gnn

    torch.set_num_threads(2)
    reports = work / "xai_v2"
    reports.mkdir(exist_ok=True)
    test = GraphCache(cache, "test")
    assert len(test) == 903
    for seed in (13, 42, 2026):
        relative = Path(model_name) / f"seed_{seed}"
        folder = work / relative
        shutil.copytree(saved / relative, folder)
        net, metadata = load_trained_gnn(folder / "checkpoints", "cuda:0")
        assert metadata["best_epoch"] == 15 and metadata["seed"] == seed
        file = folder / "metrics/predictions.parquet"
        frozen = pd.read_parquet(file)
        (threshold,) = frozen.threshold.unique()
        assert frozen.split.value_counts().to_dict() == {"train": 8368, "validation": 584}
        logits, labels = predict(net, test, torch.device("cuda:0"), metadata["training"])
        assert np.isfinite(logits).all()
        prob = 1 / (1 + np.exp(-logits))
        extra = (
            test.table[["apk_sha256", "year"]]
            .copy()
            .assign(
                split="test",
                label=labels,
                logit=logits,
                probability=prob,
                prediction=(prob >= threshold).astype(int),
                threshold=threshold,
            )
        )
        for key in ("view", "model_run_id", "view_hash", "coverage_status"):
            (value,) = frozen[key].unique()
            extra[key] = value
        frame = pd.concat([frozen, extra[frozen.columns]], ignore_index=True)
        assert frame.apk_sha256.is_unique and len(frame) == 9855
        frame.to_parquet(file, index=False)
        del net
    torch.cuda.empty_cache()

    def lane(index):
        for seed in (13, 42, 2026)[index::2]:
            subprocess.run(
                [
                    sys.executable,
                    str(source / "scripts/explain_v2.py"),
                    "--data",
                    str(data),
                    "--experiments",
                    str(work),
                    "--model",
                    model_name,
                    "--seed",
                    str(seed),
                    "--split",
                    "test",
                    "--device",
                    f"cuda:{index}",
                    "--mask-batch-size",
                    "1",
                    "--output",
                    str(reports / f"{model_name}-{seed}-test-v2.json"),
                ],
                cwd=source,
                check=True,
            )

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lane, range(2)))


def stage(k):
    original = k / "fpr-17" / MODEL
    version = k / "xai-v2-collected" / f"fpr17-{MODEL}" / "v1"
    ref = original.with_suffix(".accepted").read_text().strip()
    root = version / "apkdetect"
    nb = json.loads((original / "run.ipynb").read_text())
    meta = json.loads((original / "kernel-metadata.json").read_text())
    assert meta["id"] + "/1" == ref == json.loads((version / ".collected.json").read_text())["ref"]
    assert (
        _code_overlay(original / "run.ipynb")[1]
        == json.loads((root / "provenance.json").read_text())["code_overlay_sha256"]
    )
    out = k / "locked-17" / MODEL
    dataset = out / "dataset"
    dataset.mkdir(parents=True, exist_ok=True)
    meta.update(id="heykewtiie/apkdetect-locked-cedar-bay", title="APKDetect Locked Cedar Bay")
    dataset_id = meta["id"] + "-runs"
    meta["dataset_sources"].append(dataset_id)
    (dataset / "dataset-metadata.json").write_text(
        json.dumps(
            {"id": dataset_id, "title": meta["title"] + " Runs", "licenses": [{"name": "other"}]}
        )
    )
    rates = pd.read_csv(
        "archive/results/fpr-17/final/validation-logit-rates.csv", float_precision="round_trip"
    )
    lock = {}
    manifest = {}
    with ZipFile(dataset / "saved.zip", "x", ZIP_DEFLATED) as bundle:
        for seed in (13, 42, 2026):
            run = root / MODEL / f"seed_{seed}"
            frame = pd.read_parquet(run / "metrics/predictions.parquet")
            (cutoff,) = frame.threshold.unique()
            val = frame.query("split == 'validation' and label == 0")
            caps = rates[(rates.model == MODEL) & (rates.seed == seed) & (rates.group == "all")]
            assert set(caps.cap) == {1, 3, 5} and len(val) == 300
            assert all((val.logit >= r.threshold).sum() <= 3 * r.cap for r in caps.itertuples())
            lock[str(seed)] = {
                "max_f1_probability": float(cutoff),
                "logit_caps": dict(zip(caps.cap.astype(str), caps.threshold)),
            }
            for key in (
                "metrics/predictions.parquet",
                "checkpoints/checkpoint.json",
                "checkpoints/checkpoint.safetensors",
            ):
                path = run / key
                name = str(path.relative_to(root))
                raw = path.read_bytes()
                manifest[name] = hashlib.sha256(raw).hexdigest()
                bundle.writestr(name, raw)
    protocol = {
        "model": MODEL,
        "epoch": 16,
        "training_ref": ref,
        "thresholds": lock,
        "saved_hashes": manifest,
    }
    (out / "lock.json").write_text(json.dumps(protocol, indent=2))
    nb["cells"][0]["source"] = ["# Locked evaluation of Hard Consistent, epoch 16"]
    pre = f"""from contextlib import nullcontext
{inspect.getsource(prepare_saved)}
saved = prepare_saved(Path("/kaggle/input"), {dataset_id!r}, Path("/tmp/locked-saved"), {manifest!r})
provenance.update({protocol!r}, xai_splits=["test"])
(work / "provenance.json").write_text(json.dumps(provenance, indent=2))
sys.path.insert(0, str(source / "src"))
"""
    nb["cells"][-2]["source"] = pre.splitlines(True) + nb["cells"][-2]["source"]
    nb["cells"][-1]["source"] = (
        inspect.getsource(evaluate) + f"\nevaluate(saved, work, data, cache, source, {MODEL!r})\n"
    ).splitlines(True)
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "locked", "exec")
    (out / "run.ipynb").write_text(json.dumps(nb))
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
