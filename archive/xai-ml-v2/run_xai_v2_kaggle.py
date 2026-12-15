#!/usr/bin/env python3
"""Run two-tier XAI v2 benchmark jobs on Kaggle T4 x2 (GNN) or CPU (classical ML)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np
import torch

from android_models.registry import write_json_atomic

CLASSICAL = ("linear_svm", "random_forest", "xgboost")
GRAPH = ("gcn", "gat", "gin", "gine")
SEEDS = (13, 42, 2026)


def _run_one(
    args: argparse.Namespace,
    model: str,
    seed: int,
    device: str,
    batch: int,
    budget: tuple[int, int] | None,
) -> dict:
    run = args.output / f"{model}-{seed}-v2"
    result_path = run.with_suffix(".json")
    log_path = run.with_suffix(".log")
    cmd = [
        sys.executable,
        str(Path(__file__).with_name("explain_v2.py")),
        "--data",
        str(args.data),
        "--experiments",
        str(args.experiments),
        "--model",
        model,
        "--seed",
        str(seed),
        "--split",
        args.split,
        "--device",
        device,
        "--mask-batch-size",
        str(batch),
        "--cpu-threads",
        str(args.cpu_threads),
        "--output",
        str(result_path),
    ]
    if args.limit is not None:
        cmd += ["--limit", str(args.limit)]
    if budget is not None:
        cmd += ["--mask-graph-budget", str(budget[0]), str(budget[1])]
    if model in CLASSICAL:
        cmd += ["--vectorizer", str(args.vectorizer)]
    if args.skip_tier2:
        cmd += ["--skip-tier2"]

    env = dict(
        os.environ,
        OMP_NUM_THREADS=str(args.cpu_threads),
        MKL_NUM_THREADS=str(args.cpu_threads),
        OPENBLAS_NUM_THREADS=str(args.cpu_threads),
    )
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""

    with log_path.open("w") as log:
        proc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)

    outcome: dict = {
        "model": model,
        "seed": seed,
        "device": device,
        "mask_batch_size": batch,
        "returncode": proc.returncode,
        "log": log_path.name,
    }
    if proc.returncode == 0:
        res = json.loads(result_path.read_text())
        rows = res["rows"]
        outcome.update(
            result=result_path.name,
            runtime=res["runtime"],
            apks=len(rows),
            cohort_sha_hash=res["cohort_sha_hash"],
            tier1_median_s=median(r["tier1"]["seconds"] for r in rows),
            tier2_median_s=(
                median(r["tier2"]["seconds"] for r in rows) if rows[0].get("tier2") else None
            ),
            max_score_error=max(r["tier1"]["absolute_score_error"] for r in rows),
        )
    print(f"xai_v2 {model} seed {seed} on {device}: exit {proc.returncode}", flush=True)
    return outcome


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("gpu", "cpu"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--experiments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--vectorizer", type=Path)
    parser.add_argument("--pilot-report", type=Path)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--skip-tier2", action="store_true")
    args = parser.parse_args()

    models = tuple(args.models) if args.models else (GRAPH if args.mode == "gpu" else CLASSICAL)
    if args.mode == "cpu" and args.vectorizer is None:
        parser.error("--vectorizer is required for CPU mode")

    batches: dict[str, int] = {m: 1 for m in models}
    budgets: dict[str, tuple[int, int] | None] = {m: None for m in models}
    if args.mode == "gpu":
        n_gpu = torch.cuda.device_count()
        if n_gpu < 1:
            parser.error("GPU mode requires at least one CUDA device")
        if args.pilot_report and args.pilot_report.exists():
            pilot = json.loads(args.pilot_report.read_text())
            rec = pilot.get("recommended_mask_batches", {})
            for m in models:
                if m in rec:
                    b = int(rec[m])
                    batches[m] = b
                    matches = [
                        row
                        for row in pilot.get("outcomes", [])
                        if row["model"] == m
                        and row["mask_batch_size"] == b
                        and row["returncode"] == 0
                        and row.get("matches_batch_one")
                    ]
                    if len(matches) == 1:
                        budgets[m] = (
                            b * int(matches[0]["peak_graph_nodes"]),
                            b * int(matches[0]["peak_graph_edges"]),
                        )

    args.output.mkdir(parents=True, exist_ok=True)
    outcomes: list[dict] = []
    if args.mode == "gpu":
        n_gpu = torch.cuda.device_count()
        jobs = [(m, s) for s in args.seeds for m in models]

        def worker(gpu_idx: int, subset: list[tuple[str, int]]) -> list[dict]:
            return [
                _run_one(args, m, s, f"cuda:{gpu_idx}", batches[m], budgets[m]) for m, s in subset
            ]

        with ThreadPoolExecutor(max_workers=n_gpu) as pool:
            futs = [pool.submit(worker, i, jobs[i::n_gpu]) for i in range(n_gpu)]
            for fut in futs:
                outcomes.extend(fut.result())
    else:
        for s in args.seeds:
            for m in models:
                outcomes.append(_run_one(args, m, s, "cpu", 1, None))

    write_json_atomic(
        args.output / "run-summary.json",
        {
            "protocol": "xai_v2_two_tier_calibrated",
            "mode": args.mode,
            "split": args.split,
            "cpu_threads": args.cpu_threads,
            "outcomes": outcomes,
        },
    )
    if any(row["returncode"] != 0 for row in outcomes):
        raise SystemExit("At least one XAI v2 job failed. Check logs in output directory.")


if __name__ == "__main__":
    main()
