#!/usr/bin/env python3
"""Measure CPU single-APK detector cost from a precomputed input to a verdict."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ML = {"linear_svm", "random_forest", "xgboost"}
THREADS = 2


def peak_rss_mib() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024
    raise RuntimeError("Linux VmHWM is required for the RSS benchmark")


def prepare_matrix(args, cohort) -> None:
    from scipy import sparse

    from android_models.catalog import load_catalog
    from android_models.features.classical import fit_vectorizer, iter_named_records, vectorize_features

    matrix = args.output / "vectors"
    matrix.mkdir(parents=True, exist_ok=True)
    rows = load_catalog(args.data / "metadata/catalog.parquet", artifact_root=args.data)
    vocabulary = args.output / "vocabulary"
    info = fit_vectorizer(iter_named_records([r for r in rows if r["split"] == "train"]), vocabulary)
    if info["feature_hash"] != args.feature_hash:
        raise ValueError("Rebuilt feature vocabulary does not match the locked training matrix")
    from android_models.features.classical import load_vectorizer

    vectorizer, _ = load_vectorizer(vocabulary / "vectorizer.json")
    for row in iter_named_records(cohort):
        vector = vectorize_features(vectorizer, [row["features"]])
        sparse.save_npz(matrix / f"{row['apk_sha256']}.npz", vector, compressed=False)


def cost_cohort(args):
    from android_models.catalog import load_catalog

    rows = load_catalog(args.data / "metadata/catalog.parquet", artifact_root=args.data)
    rows = sorted((r for r in rows if r["split"] == args.split), key=lambda r: r["apk_sha256"])
    if len(rows) != (584 if args.split == "validation" else 903):
        raise ValueError("Unexpected cohort size for requested split")
    return rows


def worker(args) -> None:
    import numpy as np
    import pyarrow.parquet as pq
    from threadpoolctl import threadpool_limits

    from android_models.registry import write_json_atomic

    reference = pq.read_table(args.run / "metrics/predictions.parquet",
                              filters=[("split", "=", args.split)]).to_pandas().sort_values("apk_sha256")
    rows = cost_cohort(args)
    if list(reference[["apk_sha256", "label", "year"]].itertuples(index=False, name=None)) != [
        (r["apk_sha256"], r["label"], r["year"]) for r in rows
    ]:
        raise ValueError("Requested cohort does not match saved predictions")
    threshold, = reference.threshold.unique()
    reference = reference.set_index("apk_sha256")
    known_score = "score" if "score" in reference and reference.score.notna().all() else "probability"

    if args.model in ML:
        from scipy import sparse

        from android_models.models.classical import load_classical, model_scores

        model, metadata = load_classical(args.run / "checkpoints")
        if metadata["seed"] != args.seed or metadata["model_kind"] != args.model:
            raise ValueError("ML checkpoint identity mismatch")
        if args.model == "random_forest":
            model.n_jobs = THREADS
        if args.model == "xgboost":
            model.set_params(device="cpu", n_jobs=THREADS)

        def load(row):
            return sparse.load_npz(args.output / "vectors" / f"{row['apk_sha256']}.npz")

        def predict(sample):
            return float(model_scores(model, args.model, sample)[0][0])
    else:
        import torch

        from android_models.features.graph import load_graph
        from explain_v2 import _load_any_gnn

        torch.set_num_threads(THREADS)
        torch.set_num_interop_threads(1)
        model, metadata = _load_any_gnn(args.run / "checkpoints", "cpu")
        if metadata["seed"] != args.seed:
            raise ValueError("GNN checkpoint seed mismatch")

        def load(row):
            return load_graph(row, "fcg")

        def predict(sample):
            edge_attr = sample.edge_attr if metadata["edge_use"] else None
            with torch.inference_mode():
                # Match fast_gnn.predict: store the float32 logit then apply sigmoid in float64.
                logit = model(sample.x, sample.edge_index, edge_attr=edge_attr).float().item()
                return float(1.0 / (1.0 + np.exp(-np.float64(logit))))

    reports = []
    measured = rows[: args.limit]
    with threadpool_limits(limits=THREADS):
        for row in measured[:8]:
            predict(load(row))
        for row in measured:
            sha = row["apk_sha256"]
            sample = load(row)
            # Reset Linux's resident-set high-water mark after staging this APK in RAM.
            # Model, live input and allocator reservations remain part of the measured RSS.
            Path("/proc/self/clear_refs").write_text("5\n")
            samples_ms = []
            for _ in range(3):
                started = perf_counter_ns()
                score = predict(sample)
                verdict = score >= threshold
                samples_ms.append((perf_counter_ns() - started) / 1e6)
            memory = peak_rss_mib()
            saved = reference.loc[sha]
            error = abs(score - float(saved[known_score]))
            if not np.isfinite([score, error]).all():
                raise ValueError(f"Prediction parity failed for {args.model} seed {args.seed}, {sha}: {error}")
            reports.append({"apk_sha256": sha, "year": row["year"], "label": row["label"],
                            "latency_ms": median(samples_ms), "peak_rss_mib": memory,
                            "verdict": bool(verdict), "score_error": error,
                            "reference_verdict": bool(saved[known_score] >= threshold)})
            del sample
    # Retain diagnostic measurements even if the final parity audit rejects this run.
    failures = sum(r["score_error"] > 1e-4 or r["verdict"] != r["reference_verdict"] for r in reports)
    print(f"{args.model} seed {args.seed}: {failures} parity exceptions", flush=True)
    peak = max(reports, key=lambda row: row["peak_rss_mib"])
    cpu_model = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                     if line.startswith("model name"))
    summary = {"split": args.split, "model": args.model, "seed": args.seed, "apks": len(reports),
               "latency_ms_p95": float(np.percentile([r["latency_ms"] for r in reports], 95)),
               "peak_rss_mib": peak["peak_rss_mib"], "peak_rss_apk": peak["apk_sha256"],
               "cpu_model": cpu_model, "threads": THREADS, "platform": platform.platform(),
               "scope": "ram_precomputed_input_to_verdict", "rows": reports}
    write_json_atomic(args.output / f"{args.model}-{args.seed}-cost.json", summary)
    print({key: value for key, value in summary.items() if key != "rows"}, flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--manifest", type=Path, help="JSON list of model, seed and absolute run directories")
    p.add_argument("--run", type=Path)
    p.add_argument("--model")
    p.add_argument("--seed", type=int)
    p.add_argument("--limit", type=int, help="Smoke only. Still checks full cohort alignment.")
    p.add_argument("--feature-hash")
    p.add_argument("--split", choices=("validation", "test"), default="test")
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.run is not None:
        worker(args)
        return
    if args.manifest is None:
        p.error("--manifest is required for the benchmark")
    runs = json.loads(args.manifest.read_text())
    if any(run["model"] in ML for run in runs):
        if not args.feature_hash:
            p.error("--feature-hash is required when measuring ML")
        prepare_matrix(args, cost_cohort(args)[: args.limit])
    env = dict(os.environ, OMP_NUM_THREADS=str(THREADS), OPENBLAS_NUM_THREADS=str(THREADS),
               MKL_NUM_THREADS=str(THREADS), NUMEXPR_NUM_THREADS=str(THREADS))
    for run in runs:
        cmd = [sys.executable, __file__, "--split", args.split, "--data", str(args.data), "--output", str(args.output),
               "--run", run["path"], "--model", run["model"], "--seed", str(run["seed"])]
        if args.limit is not None:
            cmd += ["--limit", str(args.limit)]
        subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
