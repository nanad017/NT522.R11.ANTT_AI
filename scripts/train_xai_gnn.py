#!/usr/bin/env python3
"""Uniform Kaggle/local trainer for Phương án 1 (MBFT) and Phương án 2 (ConceptGINE).

Always saves full safetensors checkpoints + config metadata + predictions.parquet under
<output>/<model_name>/seed_<seed>/ so checkpoints can be pulled and reconstructed identically.
"""

from __future__ import annotations

import argparse
import gc
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import yaml

from android_models.catalog import load_catalog
from android_models.registry import write_json_atomic
from android_models.training.concept_gnn import train_concept_gine
from android_models.training.mbft import train_mbft_gnn

SEEDS = (13, 42, 2026)


def _train_one(
    method: str,
    kind: str,
    model_name: str,
    data_root: Path,
    experiments_out: Path,
    config: dict,
    seed: int,
    device: str,
    run_xai_splits: list[str],
    cpu_threads: int,
) -> dict:
    catalog = load_catalog(data_root / "metadata/catalog.parquet", artifact_root=data_root)
    run_dir = experiments_out / model_name / f"seed_{seed}"
    cfg = dict(config)
    cfg["device"] = device
    cfg["torch_num_threads"] = cpu_threads

    if method == "mbft":
        fit = train_mbft_gnn(catalog, "fcg", kind, run_dir, cfg, seed)
    elif method == "concept_gine":
        fit = train_concept_gine(catalog, "fcg", run_dir, cfg, seed)
    else:
        raise ValueError(f"unsupported training method: {method}")

    # The XAI scorer runs as a subprocess on the same GPU. Release this process's cached
    # CUDA memory first: ConceptGINE seed 42 kept ~10.7 GB after training and the test
    # scoring subprocess hit OOM (dinhan25/apkdetect-conceptgine-velvet-peak/1).
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    xai_outputs: dict[str, str] = {}
    for split in run_xai_splits:
        out_json = experiments_out / "xai_v2" / f"{model_name}-{seed}-{split}-v2.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(Path(__file__).with_name("explain_v2.py")),
            "--data",
            str(data_root),
            "--experiments",
            str(experiments_out),
            "--model",
            model_name,
            "--seed",
            str(seed),
            "--split",
            split,
            "--device",
            device,
            "--mask-batch-size",
            "1",
            "--cpu-threads",
            str(cpu_threads),
            "--output",
            str(out_json),
        ]
        subprocess.run(cmd, check=True)
        xai_outputs[split] = str(out_json)

    print(
        f"[DONE] {model_name} seed={seed} on {device}: "
        f"val_ap={fit['metrics']['validation']['pr_auc']:.4f} "
        f"test_ap={fit['metrics']['test']['pr_auc']:.4f} "
        f"time={fit['runtime_seconds']/60:.1f}m",
        flush=True,
    )
    return {
        "model": model_name,
        "seed": seed,
        "device": device,
        "best_epoch": fit["best_epoch"],
        "val_pr_auc": fit["metrics"]["validation"]["pr_auc"],
        "test_pr_auc": fit["metrics"]["test"]["pr_auc"],
        "test_roc_auc": fit["metrics"]["test"]["roc_auc"],
        "test_f1": fit["metrics"]["test"]["f1"],
        "test_mcc": fit["metrics"]["test"]["mcc"],
        "runtime_seconds": fit["runtime_seconds"],
        "xai_outputs": xai_outputs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("mbft", "concept_gine"), required=True)
    parser.add_argument("--kind", choices=("gcn", "gat", "gin", "gine"), default="gine")
    parser.add_argument("--model-name", required=True, help="Output folder name under --output")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--device", default="auto", help="auto (uses all CUDA GPUs) or cpu/cuda:0")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--xai-splits", nargs="*", choices=("validation", "test"), default=[])
    parser.add_argument("--override", nargs="*", default=[], help="key=value overrides for config")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    raw_cfg = yaml.safe_load(args.config.read_text())
    cfg = dict(raw_cfg.get(args.method, raw_cfg.get("common_gnn", raw_cfg)))
    for item in args.override:
        key, val = item.split("=", 1)
        cfg[key] = yaml.safe_load(val)

    os.environ["OMP_NUM_THREADS"] = str(args.cpu_threads)
    os.environ["MKL_NUM_THREADS"] = str(args.cpu_threads)

    args.output.mkdir(parents=True, exist_ok=True)
    if args.device == "auto" and torch.cuda.is_available():
        n_gpu = torch.cuda.device_count()
        if n_gpu > 1 and len(args.seeds) > 1:
            # Spawn isolated per-GPU subprocesses (avoids GIL contention and fork-in-thread issues).
            procs = []
            for gpu_idx in range(n_gpu):
                seed_subset = args.seeds[gpu_idx::n_gpu]
                if not seed_subset:
                    continue
                sub_env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_idx))
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--method",
                    args.method,
                    "--kind",
                    args.kind,
                    "--model-name",
                    args.model_name,
                    "--config",
                    str(args.config),
                    "--data",
                    str(args.data),
                    "--output",
                    str(args.output),
                    "--seeds",
                    *map(str, seed_subset),
                    "--device",
                    "cuda:0",
                    "--cpu-threads",
                    str(args.cpu_threads),
                    "--worker",
                ]
                if args.xai_splits:
                    cmd += ["--xai-splits", *args.xai_splits]
                if args.override:
                    cmd += ["--override", *args.override]
                procs.append((gpu_idx, seed_subset, subprocess.Popen(cmd, env=sub_env)))
            for gpu_idx, seed_subset, proc in procs:
                rc = proc.wait()
                if rc != 0:
                    raise SystemExit(f"GPU {gpu_idx} worker failed (seeds={seed_subset}, rc={rc})")
            # Collect per-seed fit.json summaries into unified train-summary.json.
            import json as _json

            results = []
            for s in args.seeds:
                fit = _json.loads((args.output / args.model_name / f"seed_{s}" / "fit.json").read_text())
                results.append(
                    {
                        "model": args.model_name,
                        "seed": s,
                        "best_epoch": fit["best_epoch"],
                        "val_pr_auc": fit["metrics"]["validation"]["pr_auc"],
                        "test_pr_auc": fit["metrics"]["test"]["pr_auc"],
                        "test_roc_auc": fit["metrics"]["test"]["roc_auc"],
                        "test_f1": fit["metrics"]["test"]["f1"],
                        "test_mcc": fit["metrics"]["test"]["mcc"],
                        "runtime_seconds": fit["runtime_seconds"],
                    }
                )
        else:
            results = [
                _train_one(
                    args.method,
                    args.kind,
                    args.model_name,
                    args.data,
                    args.output,
                    cfg,
                    s,
                    "cuda:0",
                    args.xai_splits,
                    args.cpu_threads,
                )
                for s in args.seeds
            ]
    else:
        dev = "cpu" if args.device == "auto" else args.device
        results = [
            _train_one(
                args.method,
                args.kind,
                args.model_name,
                args.data,
                args.output,
                cfg,
                s,
                dev,
                args.xai_splits,
                args.cpu_threads,
            )
            for s in args.seeds
        ]

    if args.worker:
        # Per-GPU workers share one output folder; only the parent writes the merged summary.
        return
    write_json_atomic(
        args.output / f"{args.model_name}-train-summary.json",
        {
            "method": args.method,
            "kind": args.kind,
            "model_name": args.model_name,
            "config": cfg,
            "runs": sorted(results, key=lambda r: r["seed"]),
        },
    )


if __name__ == "__main__":
    main()
