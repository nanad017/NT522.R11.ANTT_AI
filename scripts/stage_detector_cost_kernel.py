#!/usr/bin/env python3
"""Stage one Kaggle host for comparable CPU detector latency and memory measurements."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from stage_fixed_epoch_kernel import DATASET, DOCKER_IMAGE, _cell, _overlay

SEEDS = (13, 42, 2026)
DEFAULT_GNNS = ("gcn", "gat", "gin", "gine", "graphsage", "gsat_gine_sc", "dual_channel_gine", "gnamrff")
GNNS = DEFAULT_GNNS + ("gcn_mean", "gcn_top", "gcn_concept", "gcn_concept48", "gcn48",
            "gcn_concept32", "gcn32", "gcn_concept_mean", "gcn_concept01", "gcn_concept10")
GNNS += tuple(f"gcn_{mode}{width}" for width in (64, 48, 32) for mode in ("res", "rank", "both"))
GNNS += ("gcn_res64_s01", "gcn_res64_s02", "gcn_res64_s035", "gcn_res64_b10", "gcn_res64_b20", "gcn_res48_b15")
GNNS += ("gcn_s02_sqrt", "gcn_s035_sqrt", "gcn_node_control", "gcn_node_consistency")
GNNS += tuple(f"gcn_fpr_{mode}_{view}" for mode in ("hard", "random")
              for view in ("single", "double", "consistent"))
ML_ARTIFACTS = "minhgia2026/apkdetect-xai-run-artifacts"
FEATURE_HASH = "a7c7438dbc8ed9065bb34bcf1de34814979fb18c61598afc69f6bd1c0358a335"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--id", required=True)
    p.add_argument("--title", required=True)
    p.add_argument("--roots", type=Path, nargs="+", required=True, help="Collected GNN run roots")
    p.add_argument("--gnns", nargs="+", choices=GNNS, default=DEFAULT_GNNS,
                   help="GNNs with three collected checkpoints to include (default: all)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gnn-only", action="store_true", help="Measure only the requested GNN checkpoints")
    p.add_argument("--split", choices=("validation", "test"), default="test")
    args = p.parse_args()
    if args.split == "validation" and not args.gnn_only:
        p.error("Validation cost is GNN-only")
    gnns = tuple(dict.fromkeys(args.gnns))
    owner, slug = args.id.split("/")
    if (not args.gnn_only and owner != "trietbackup") or re.sub(r"[^a-z0-9]+", "-", args.title.lower()).strip("-") != slug:
        p.error("Use trietbackup, which owns the fixed XGBoost kernels, and a title matching the slug")
    dataset_slug = f"{slug}-runs"
    xgb_sources = [f"{owner}/apkdetect-xgb-fixed-s{seed}-maple-dune" for seed in SEEDS]

    assets = args.out / "dataset"
    assets.mkdir(parents=True, exist_ok=True)
    with ZipFile(assets / "detector-runs.zip", "w", compression=ZIP_DEFLATED, compresslevel=9) as z:
        for kind in gnns:
            for seed in SEEDS:
                path = Path(kind) / f"seed_{seed}"
                matches = [root / path for root in args.roots if (root / path).is_dir()]
                if len(matches) != 1:
                    raise ValueError(f"Expected one run for {path}, got {matches}")
                for name in ("checkpoints/checkpoint.safetensors", "checkpoints/checkpoint.json",
                             "metrics/predictions.parquet"):
                    dest = Path("detector-runs") / path / name
                    if args.split == "validation" and name.endswith(".parquet"):
                        import pandas as pd

                        val = pd.read_parquet(matches[0] / name, filters=[("split", "=", "validation")])
                        if len(val) != 584 or not val.apk_sha256.is_unique:
                            raise ValueError(f"Invalid validation predictions for {path}")
                        z.writestr(dest.as_posix(), val.to_parquet(index=False))
                    else:
                        z.write(matches[0] / name, dest)
    (assets / "dataset-metadata.json").write_text(json.dumps({
        "id": f"{owner}/{dataset_slug}", "title": f"{args.title} Runs",
        "licenses": [{"name": "other"}],
    }, indent=2) + "\n")

    blob, digest = _overlay()
    setup = f'''import base64, hashlib, io, json, os, subprocess, sys
from pathlib import Path
from zipfile import ZipFile

raw = base64.b64decode({blob!r})
if hashlib.sha256(raw).hexdigest() != {digest!r}:
    raise ValueError("Code overlay checksum mismatch")
source = Path("/tmp/apkdetect-cost-source")
with ZipFile(io.BytesIO(raw)) as archive:
    archive.extractall(source)
out = Path("/kaggle/working/apkdetect")
out.mkdir(exist_ok=True)
stderr = subprocess.run(["lscpu"], capture_output=True, text=True, check=True).stdout
(out / "cpu.txt").write_text(stderr)

inputs = Path("/kaggle/input")
def dataset(owner, slug):
    candidates = [inputs / "datasets" / owner / slug, inputs / slug]
    return next(p for p in candidates if p.is_dir())

data = dataset("minhgia2026", "apkdetect-androzoo-10k-processed") / "dataset/ml-fcg-by-split"
ml_bundle = dataset("minhgia2026", "apkdetect-xai-run-artifacts")
ml = ml_bundle / "experiments"
if not ml.is_dir() and (ml_bundle / "xai-run-artifacts.zip").is_file():
    ml_scratch = Path("/tmp/apkdetect-cost-classical")
    with ZipFile(ml_bundle / "xai-run-artifacts.zip") as archive:
        members = [name for name in archive.namelist()
                   if name.startswith(("experiments/linear_svm/", "experiments/random_forest/"))]
        archive.extractall(ml_scratch, members=members)
    ml = ml_scratch / "experiments"
bundle = dataset({owner!r}, {dataset_slug!r})
gnn = bundle / "detector-runs"
if not gnn.is_dir() and (bundle / "detector-runs.zip").is_file():
    with ZipFile(bundle / "detector-runs.zip") as archive:
        archive.extractall("/tmp/apkdetect-cost-checkpoints")
    gnn = Path("/tmp/apkdetect-cost-checkpoints/detector-runs")
runs = []
for model in {(gnns if args.gnn_only else gnns + ("linear_svm", "random_forest", "xgboost"))!r}:
    for seed in {SEEDS!r}:
        if model == "xgboost":
            slug = f"apkdetect-xgb-fixed-s{{seed}}-maple-dune"
            candidates = [inputs / "notebooks" / {owner!r} / slug, inputs / slug]
            root = next(p / "apkdetect" for p in candidates if (p / "apkdetect").is_dir())
        else:
            root = gnn if model in {gnns!r} else ml
        run = root / model / f"seed_{{seed}}"
        if not (run / "metrics/predictions.parquet").is_file():
            raise FileNotFoundError(run)
        runs.append({{"model": model, "seed": seed, "path": str(run)}})
manifest = out / "runs.json"
manifest.write_text(json.dumps(runs, indent=2))
'''
    if args.gnn_only:
        setup = setup[:setup.index("ml_bundle =")] + setup[setup.index("bundle = dataset(", setup.index("ml = ml_bundle")):]
    run = f'''import importlib.metadata
packages = {{"torch-geometric": "2.8.0", "safetensors": "0.6.2", "skops": "0.13.0",
            "scikit-learn": "1.9.1", "xgboost": "3.4.1", "zstandard": "0.25.0"}}
installed = {{dist.metadata["Name"].lower(): dist.version for dist in importlib.metadata.distributions()}}
missing = [f"{{name}}=={{version}}" for name, version in packages.items() if installed.get(name) != version]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=True)
(out / "provenance.json").write_text(json.dumps({{"code_overlay_sha256": {digest!r},
    "versions": {{name: importlib.metadata.version(name) for name in (*packages, "numpy", "scipy", "torch")}}}},
    indent=2) + "\\n")
scratch = Path("/tmp/apkdetect-cost")
import shutil
try:
    subprocess.run([sys.executable, str(source / "scripts/benchmark_detector_cost.py"),
                    "--data", str(data), "--output", str(scratch), "--manifest", str(manifest),
                    "--split", {args.split!r}, "--feature-hash", {FEATURE_HASH!r}], check=True)
finally:
    reports = sorted(scratch.glob("*-cost.json"))
    for report in reports:
        shutil.copy(report, out / report.name)
if len(reports) != len(runs):
    raise ValueError("Incomplete cost benchmark")
'''
    notebook = {
        "cells": [_cell("markdown", f"# {args.title}\n\nCPU single-APK inference, two threads."),
                  _cell("code", setup), _cell("code", run)],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    meta = {
        "id": args.id, "title": args.title, "code_file": "run.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "docker_image": DOCKER_IMAGE,
        "dataset_sources": [DATASET, *([] if args.gnn_only else [ML_ARTIFACTS]), f"{owner}/{dataset_slug}"],
        "kernel_sources": [] if args.gnn_only else xgb_sources,
    }
    (args.out / "run.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")
    (args.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Staged {args.id}, code {digest[:12]}", flush=True)


if __name__ == "__main__":
    main()
