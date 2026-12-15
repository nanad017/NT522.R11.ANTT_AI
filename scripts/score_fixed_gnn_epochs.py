#!/usr/bin/env python3
"""Score saved common GNN epochs on validation using the existing XAI v2 evaluator."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def predict_epoch(args: argparse.Namespace) -> None:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    from android_models.features.graph_cache import GraphCache
    from android_models.metrics import choose_threshold
    from android_models.training.fast_gnn import predict
    from android_models.training.gnn import load_trained_gnn

    torch.set_num_threads(2)
    checkpoint = args.work / "checkpoints"
    model, metadata = load_trained_gnn(checkpoint, args.device)
    validation = GraphCache(args.cache, "validation")
    logits, labels = predict(model, validation, torch.device(args.device), metadata["training"])
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    threshold = choose_threshold(labels, probabilities)["threshold"]

    final = pq.read_table(
        args.original / "metrics/predictions.parquet",
        filters=[("split", "=", "validation")],
    ).to_pandas().sort_values("apk_sha256")
    if final.apk_sha256.tolist() != validation.table.apk_sha256.tolist() or not np.array_equal(final.label, labels):
        raise ValueError("Validation cohort differs from the original run")
    if metadata["best_epoch"] == 15 and not np.allclose(final.logit, logits, atol=1e-4, rtol=0):
        raise ValueError("Epoch 16 does not reproduce the original checkpoint predictions")
    final = final.assign(logit=logits, probability=probabilities, threshold=threshold,
                         prediction=(probabilities >= threshold).astype(int))
    out = args.work / "metrics"
    out.mkdir()
    pq.write_table(pa.Table.from_pandas(final, preserve_index=False), out / "predictions.parquet")


def score(args: argparse.Namespace, job: str, device: str) -> None:
    model, seed, number = job.split(":")
    epoch = int(number)
    if not 1 <= epoch <= 16:
        raise ValueError(f"Expected one-based epoch from 1 to 16: {job}")
    original = args.source / model / f"seed_{seed}"
    snapshot = original / "checkpoints" / "epochs" / f"epoch_{epoch - 1:02d}"
    target = args.output / f"epoch_{epoch:02d}" / model / f"seed_{seed}"
    target.mkdir(parents=True, exist_ok=True)
    report = target / f"{model}-{seed}-validation-v2.json"
    status = target / "status.json"
    if report.is_file() and (target / "metrics/predictions.parquet").is_file():
        return
    with TemporaryDirectory(dir=target) as scratch:
        experiments = Path(scratch)
        work = experiments / model / f"seed_{seed}"
        work.mkdir(parents=True)
        (work / "checkpoints").symlink_to(snapshot, target_is_directory=True)
        prediction = [sys.executable, __file__, "--cache", str(args.cache), "--original", str(original),
                      "--work", str(work), "--device", device]
        subprocess.run(prediction, check=True)
        explain = [sys.executable, str(ROOT / "scripts/explain_v2.py"), "--data", str(args.data),
                   "--experiments", str(experiments), "--model", model, "--seed", seed, "--device", device,
                   "--split", "validation", "--mask-batch-size", "1", "--output", str(report)]
        result = subprocess.run(explain, stderr=subprocess.PIPE, text=True)
        (target / "metrics").mkdir(exist_ok=True)
        (work / "metrics/predictions.parquet").replace(target / "metrics/predictions.parquet")
        if result.returncode:
            if "ValueError: Non-monotonic Platt calibrator slope" not in result.stderr:
                raise RuntimeError(f"XAI v2 failed for {job}:\n{result.stderr}")
            record = {"status": "xai_unavailable", "reason": result.stderr.strip().splitlines()[-1]}
        else:
            record = {"status": "complete"}
        status.write_text(json.dumps(record) + "\n")
    print(f"{job}: {record['status']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "source", "data", "output", "original", "work"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--jobs", nargs="+")
    args = parser.parse_args()
    if args.work is not None:
        predict_epoch(args)
        return
    if not all((args.cache, args.source, args.data, args.output, args.jobs)):
        parser.error("Scoring requires --cache, --source, --data, --output and --jobs")
    if len(set(args.jobs)) != len(args.jobs):
        parser.error("--jobs contains duplicates")

    def lane(index: int) -> None:
        for job in args.jobs[index::2]:
            score(args, job, f"cuda:{index}" if args.device == "auto" else args.device)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lane, range(2)))


if __name__ == "__main__":
    main()
