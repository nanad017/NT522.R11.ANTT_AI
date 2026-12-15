#!/usr/bin/env python3
"""Profile and run the APK XAI benchmark on Kaggle T4 ×2 or CPU."""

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
from explain import CLASSICAL, GRAPH

from android_models.registry import write_json_atomic

SEEDS = (13, 42, 2026)


def run_checkpoint(args, model: str, seed: int, device: str, batch: int) -> dict:
    run = args.output / f"{model}-{seed}-batch{batch}"
    result_path = run.with_suffix(".json")
    log_path = run.with_suffix(".log")
    command = [
        sys.executable,
        str(Path(__file__).with_name("explain.py")),
        "--data",
        str(args.data),
        "--experiments",
        str(args.experiments),
        "--model",
        model,
        "--seed",
        str(seed),
        "--device",
        device,
        "--mask-batch-size",
        str(batch),
        "--cpu-threads",
        str(args.cpu_threads),
        "--split",
        "validation" if args.mode.startswith("pilot") else "test",
        "--output",
        str(result_path),
    ]
    if args.mode.startswith("pilot"):
        command += ["--limit", str(args.limit), "--stress-graphs", str(args.stress_graphs)]
    if model in args.mask_graph_budgets:
        command += ["--mask-graph-budget", *map(str, args.mask_graph_budgets[model])]
    if model in CLASSICAL:
        command += ["--vectorizer", str(args.vectorizer)]
    child_env = dict(
        os.environ,
        OMP_NUM_THREADS=str(args.cpu_threads),
        MKL_NUM_THREADS=str(args.cpu_threads),
        OPENBLAS_NUM_THREADS=str(args.cpu_threads),
    )
    if device == "cpu":
        child_env["CUDA_VISIBLE_DEVICES"] = ""
    with log_path.open("w") as log:
        completed = subprocess.run(
            command, env=child_env, stdout=log, stderr=subprocess.STDOUT, check=False
        )
    outcome = {
        "model": model,
        "seed": seed,
        "device": device,
        "mask_batch_size": batch,
        "returncode": completed.returncode,
        "log": log_path.name,
    }
    if completed.returncode == 0:
        result = json.loads(result_path.read_text())
        rows = result["rows"]
        outcome.update(
            result=result_path.name,
            runtime=result["runtime"],
            cohort_sha_hash=result["cohort_sha_hash"],
            apks=len(rows),
            median_apk_seconds=median(row["seconds"] for row in rows),
            p95_apk_seconds=float(np.percentile([row["seconds"] for row in rows], 95)),
            peak_graph_nodes=max(row.get("nodes", 0) for row in rows),
            peak_graph_edges=max(row.get("edges", 0) for row in rows),
            max_score_error=max(row["absolute_score_error"] for row in rows),
            forward_passes=sum(row["forward_passes"] for row in rows),
        )
    print(
        f"{args.mode} {model} seed {seed} batch {batch} on {device}: exit {completed.returncode}",
        flush=True,
    )
    return outcome


def run_gpu_queue(args, jobs: list[tuple[str, int, int]], index: int) -> list[dict]:
    return [run_checkpoint(args, model, seed, f"cuda:{index}", size) for model, seed, size in jobs]


def matches_baseline(candidate: dict, baseline: dict) -> bool:
    if any(
        candidate[key] != baseline[key]
        for key in ("cohort_sha_hash", "checkpoints_sha256", "concepts")
    ):
        return False
    for actual, expected in zip(candidate["rows"], baseline["rows"], strict=True):
        if actual["apk_sha256"] != expected["apk_sha256"]:
            return False
        for concept in baseline["concepts"]:
            if not np.isclose(
                actual["single_deletion"][concept],
                expected["single_deletion"][concept],
                rtol=1e-4,
                atol=1e-5,
            ):
                return False
        for left, right in zip(actual["curves"], expected["curves"], strict=True):
            if any(
                not np.isclose(left[key], value, rtol=1e-4, atol=1e-5)
                for key, value in right.items()
            ):
                return False
    return True


def recommend(outcomes: list[dict], directory: Path, max_reserved: float) -> dict:
    recommended = {}
    for model in GRAPH:
        successful = [row for row in outcomes if row["model"] == model and row["returncode"] == 0]
        baseline = next((row for row in successful if row["mask_batch_size"] == 1), None)
        if baseline is None:
            continue
        reference = json.loads((directory / baseline["result"]).read_text())
        eligible = []
        for row in successful:
            result = json.loads((directory / row["result"]).read_text())
            memory = row["runtime"]["cuda"]
            row["reserved_fraction"] = memory["peak_reserved_bytes"] / memory["total_bytes"]
            row["matches_batch_one"] = matches_baseline(result, reference)
            if row["matches_batch_one"] and row["reserved_fraction"] <= max_reserved:
                eligible.append(row)
        if eligible:
            recommended[model] = min(eligible, key=lambda row: row["runtime"]["seconds"])[
                "mask_batch_size"
            ]
    return recommended


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("pilot-gpu", "pilot-cpu", "test-gpu", "test-cpu"), required=True
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--experiments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vectorizer", type=Path)
    parser.add_argument("--pilot-report", type=Path)
    parser.add_argument("--uniform-mask-batch", type=int, choices=[1])
    parser.add_argument("--test-seed", type=int, choices=SEEDS)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--stress-graphs", type=int, default=2)
    parser.add_argument("--mask-batches", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--max-reserved-fraction", type=float, default=0.8)
    args = parser.parse_args()
    gpu = args.mode.endswith("gpu")
    pilot = args.mode.startswith("pilot")
    if not 0 <= args.stress_graphs <= args.limit or min(args.limit, args.cpu_threads) < 1:
        parser.error("invalid subset or CPU thread count")
    if (
        not 0 < args.max_reserved_fraction <= 1
        or min(args.mask_batches) < 1
        or 1 not in args.mask_batches
    ):
        parser.error("GPU pilot batches must include 1, and memory fraction must be in (0, 1]")
    if not gpu and args.vectorizer is None:
        parser.error("CPU modes require --vectorizer")
    if pilot and args.uniform_mask_batch is not None:
        parser.error("--uniform-mask-batch is for test runs")
    if args.test_seed is not None and args.mode != "test-cpu":
        parser.error("--test-seed is for sharding test-cpu across notebooks")
    seeds = SEEDS[:1] if pilot else SEEDS
    if args.test_seed is not None:
        seeds = (args.test_seed,)
    if gpu and (
        torch.cuda.device_count() != 2
        or any("T4" not in torch.cuda.get_device_name(i) for i in range(2))
    ):
        parser.error("GPU modes require Kaggle GPU T4 ×2")
    selected = {}
    args.mask_graph_budgets = {}
    if args.mode == "test-gpu":
        if args.pilot_report is None:
            parser.error("--pilot-report is required for the official GPU run")
        report = json.loads(args.pilot_report.read_text())
        selected = report.get("recommended_mask_batches", {})
        if (
            report.get("mode") != "pilot-gpu"
            or report.get("cpu_threads") != args.cpu_threads
            or set(selected) != set(GRAPH)
            or any(type(n) is not int or n < 1 for n in selected.values())
        ):
            parser.error("pilot report must qualify all GNNs with the same CPU thread setting")
        if args.uniform_mask_batch is not None:
            selected = dict.fromkeys(GRAPH, args.uniform_mask_batch)
        for model, batch in selected.items():
            measurements = [
                row
                for row in report.get("outcomes", [])
                if row["model"] == model
                and row["mask_batch_size"] == batch
                and row["returncode"] == 0
                and row.get("matches_batch_one")
            ]
            if len(measurements) != 1:
                parser.error(f"pilot report has no unique qualifying measurement for {model}")
            measured = measurements[0]
            if args.uniform_mask_batch is None:
                args.mask_graph_budgets[model] = (
                    batch * measured["peak_graph_nodes"],
                    batch * measured["peak_graph_edges"],
                )

    args.output.mkdir(parents=True, exist_ok=True)
    outcomes = []
    if gpu:
        phases = sorted(set(args.mask_batches)) if pilot else [None]
        for batch in phases:
            jobs = [
                (model, seed, batch or selected[model])
                for seed in seeds
                for model in GRAPH
            ]
            with ThreadPoolExecutor(max_workers=2) as pool:
                workers = [
                    pool.submit(run_gpu_queue, args, jobs[index::2], index) for index in range(2)
                ]
                for worker in workers:
                    outcomes.extend(worker.result())
    else:
        for seed in seeds:
            for model in CLASSICAL:
                outcomes.append(run_checkpoint(args, model, seed, "cpu", 1))

    recommendations = (
        recommend(outcomes, args.output, args.max_reserved_fraction)
        if args.mode == "pilot-gpu"
        else {}
    )
    write_json_atomic(
        args.output / "run-summary.json",
        {
            "mode": args.mode,
            "cpu_threads": args.cpu_threads,
            "outcomes": outcomes,
            "recommended_mask_batches": recommendations,
            "max_reserved_fraction": args.max_reserved_fraction
            if args.mode == "pilot-gpu"
            else None,
        },
    )
    if args.mode == "pilot-gpu":
        if set(recommendations) != set(GRAPH):
            raise SystemExit("At least one GNN did not qualify. Inspect run-summary.json and logs.")
    elif any(row["returncode"] != 0 for row in outcomes):
        raise SystemExit("At least one benchmark run failed. Inspect run-summary.json and logs.")


if __name__ == "__main__":
    main()
