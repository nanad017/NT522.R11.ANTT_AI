#!/usr/bin/env python3
"""Rebuild the classical sparse matrix from the processed dataset, then train classical baselines.

Used for the fixed-round XGBoost rerun (owner decision 10/12/2026: validation sets only the
threshold, never the number of trees). The vectorizer is refit on train only and must reproduce
the feature hash and per-split row hashes of the original runs, so the new runs see exactly the
same matrix. Output follows ``experiments/<model>/seed_<seed>/{checkpoints,logs,metrics}``, which
``scripts/rank_detection.py`` reads.

    python scripts/train_classical_fixed.py --data <ml-fcg-by-split> --matrix /tmp/classical \
        --output /kaggle/working/apkdetect --model xgboost --seeds 13 42 2026
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from android_models.catalog import load_catalog  # noqa: E402
from android_models.contracts import load_config  # noqa: E402
from android_models.features.classical import (  # noqa: E402
    fit_vectorizer,
    iter_named_records,
    transform_records,
)
from android_models.registry import write_json_atomic  # noqa: E402
from android_models.training.classical import train_classical  # noqa: E402

# Hashes recorded in the original runs (experiments/<model>/seed_*/logs/data.json).
EXPECTED = {
    "feature_hash": "a7c7438dbc8ed9065bb34bcf1de34814979fb18c61598afc69f6bd1c0358a335",
    "train": "c3d707742f740043fe20fe116549e0674542ac6835fd6bf9d57dcb375842df47",
    "validation": "4419a3f80be4ab9e47fa680317b9a3c0fccf599c4f285dc3fc566e59d91d7865",
    "test": "7641ea9ae2c7b0007ce283d434bbcb230a45749a4c64cba61420ba78ce971d1a",
}
LAYOUT = {
    "checkpoints": ("checkpoint.json", "checkpoint.skops", "checkpoint.ubj"),
    "logs": ("fit.json", "data.json"),
    "metrics": (
        "metrics.json",
        "metrics-all-splits.json",
        "metrics-by-year.parquet",
        "threshold.json",
        "predictions.parquet",
        "diagnostics.json",
    ),
}


def build_matrix(data: Path, matrix: Path, limit: int | None) -> dict:
    rows = [r for r in load_catalog(data / "metadata/catalog.parquet", artifact_root=data) if r.get("classical_path")]
    if limit:
        by_split: dict[str, list] = {}
        for row in sorted(rows, key=lambda r: r["apk_sha256"]):
            by_split.setdefault(row["split"], []).append(row)
        rows = [row for split in by_split.values() for row in split[:limit]]
    if not (matrix / "matrix-metadata.json").is_file():
        t0 = time.time()
        fit_vectorizer(iter_named_records([r for r in rows if r["split"] == "train"]), matrix)
        print(f"[matrix] vectorizer fit in {time.time() - t0:.0f}s", flush=True)
        transform_records(iter_named_records(rows), matrix / "vectorizer.json", matrix)
        print(f"[matrix] transform done in {time.time() - t0:.0f}s", flush=True)
    return json.loads((matrix / "matrix-metadata.json").read_text())


def check_hashes(metadata: dict) -> None:
    found = {"feature_hash": metadata["feature_hash"]}
    found.update({split: info["row_sha_hash"] for split, info in metadata["splits"].items()})
    wrong = {key: (found.get(key), value) for key, value in EXPECTED.items() if found.get(key) != value}
    if wrong:
        raise SystemExit(f"rebuilt matrix differs from the original runs: {wrong}")
    print("[matrix] feature hash and row hashes match the original runs", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="ml-fcg-by-split root")
    parser.add_argument("--matrix", type=Path, required=True, help="where to build or reuse the sparse matrix")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/models/full_ml_fcg.yaml")
    parser.add_argument("--model", default="xgboost", choices=("xgboost", "random_forest", "linear_svm"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[13, 42, 2026])
    parser.add_argument("--n-jobs", type=int, default=os.cpu_count())
    parser.add_argument("--override", nargs="*", default=[], help="param=value (YAML scalars)")
    parser.add_argument("--limit", type=int, help="smoke test: first N APKs per split, hash check skipped")
    args = parser.parse_args()

    metadata = build_matrix(args.data, args.matrix, args.limit)
    if args.limit:
        print("[matrix] --limit given: hash check skipped (smoke test only)", flush=True)
    else:
        check_hashes(metadata)

    import yaml

    params = dict(load_config(args.config)["classical"][args.model])
    if "n_jobs" in params:
        params["n_jobs"] = args.n_jobs
    for item in args.override:
        key, value = item.split("=", 1)
        params[key] = yaml.safe_load(value)
    print(f"[train] {args.model} params: {json.dumps(params, sort_keys=True)}", flush=True)

    summary = []
    for seed in args.seeds:
        raw = args.output / "_raw" / f"{args.model}-seed_{seed}"
        shutil.rmtree(raw, ignore_errors=True)
        t0 = time.time()
        result = train_classical(args.model, args.matrix, raw, params, seed)
        write_json_atomic(
            raw / "data.json",
            {
                "contract": "classical-sparse-matrix-v1",
                "feature_hash": metadata["feature_hash"],
                "splits": metadata["splits"],
                "source": str(args.data),
            },
        )
        dest = args.output / args.model / f"seed_{seed}"
        shutil.rmtree(dest, ignore_errors=True)
        for group, names in LAYOUT.items():
            (dest / group).mkdir(parents=True, exist_ok=True)
            for name in names:
                if (raw / name).is_file():
                    shutil.copy2(raw / name, dest / group / name)
        shutil.rmtree(raw)
        row = {
            "model": args.model,
            "seed": seed,
            "seconds": round(time.time() - t0, 1),
            "best_iteration": result.get("best_iteration"),
            "validation_pr_auc": result["validation_pr_auc"],
            "test_pr_auc": result["metrics"].get("test", {}).get("pr_auc"),
        }
        summary.append(row)
        print(f"[DONE] {json.dumps(row)}", flush=True)
    shutil.rmtree(args.output / "_raw", ignore_errors=True)
    write_json_atomic(args.output / f"{args.model}-summary.json", {"params": params, "runs": summary})


if __name__ == "__main__":
    main()
