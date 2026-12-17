#!/usr/bin/env python3
"""Aggregate locked validation epochs for the fixed-epoch GNN comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rank_detection import SEEDS
from rank_xai_v2 import summarize_tier1, summarize_tier2
from android_models.metrics import binary_metrics

MODELS = ("gcn", "gat", "gin", "gine", "graphsage")
TIERS = ("tier1", "tier2")


def load_epoch(roots: list[Path], final_roots: list[Path], model: str, seed: int, epoch: int):
    if epoch == 16:
        # A recovery notebook can supply the report without replacing frozen predictions.
        name = f"{model}-{seed}-validation-v2.json"
        for root in final_roots:
            predictions = root / model / f"seed_{seed}" / "metrics/predictions.parquet"
            if predictions.is_file():
                report = root / "xai_v2" / name
                if not report.is_file():
                    report = next((r / "xai_v2" / name for r in final_roots
                                   if (r / "xai_v2" / name).is_file()), report)
                return predictions, report
    else:
        for root in roots:
            work = root / f"epoch_{epoch:02d}" / model / f"seed_{seed}"
            predictions = work / "metrics/predictions.parquet"
            if predictions.is_file():
                return predictions, work / f"{model}-{seed}-validation-v2.json"
    return None, None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", type=Path, nargs="+", required=True)
    parser.add_argument("--final-roots", type=Path, nargs="+", required=True)
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cohort = None
    config = None
    individual, summary = [], []

    for model in args.models:
        for epoch in range(1, 17):
            detection, reports = [], []
            for seed in SEEDS:
                predictions, report_path = load_epoch(args.roots, args.final_roots, model, seed, epoch)
                if predictions is None:
                    continue
                frame = pd.read_parquet(predictions, filters=[("split", "=", "validation")]).sort_values("apk_sha256")
                observed = list(frame[["apk_sha256", "label", "year"]].itertuples(index=False, name=None))
                if cohort is None:
                    cohort = observed
                if len(observed) != 584 or len(set(frame.apk_sha256)) != 584 or observed != cohort:
                    raise ValueError(f"Cohort mismatch: {predictions}")
                threshold, = frame.threshold.unique()
                metrics = binary_metrics(frame.label.to_numpy(), frame.probability.to_numpy(), float(threshold))
                detection.append(metrics)
                one = {"model": model, "seed": seed, "epoch": epoch, **metrics}
                if report_path.is_file():
                    import hashlib

                    report = json.loads(report_path.read_text())
                    with predictions.open("rb") as stream:
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    report_cohort = [(r["apk_sha256"], r["label"], r["year"]) for r in report["rows"]]
                    if (report["model"], report["seed"], report["split"], report["predictions_sha256"]) != (
                        model, seed, "validation", digest
                    ) or report_cohort != cohort:
                        raise ValueError(f"Report does not match predictions: {report_path}")
                    keys = ("concepts", "tier1_budgets", "tier1_random_trials", "tier2_ratios",
                            "tier2_random_trials", "benchmark_seed")
                    config = config or {key: report[key] for key in keys}
                    if any(report[key] != config[key] for key in keys):
                        raise ValueError(f"XAI configuration mismatch: {report_path}")
                    reports.append(report)
                one["xai_available"] = report_path.is_file()
                individual.append(one)

            row = {"model": model, "epoch": epoch, "detection_seeds": len(detection), "xai_seeds": len(reports)}
            if len(detection) == len(SEEDS):
                for name in ("pr_auc", "roc_auc", "f1", "mcc", "tpr", "fpr"):
                    values = [seed_metrics[name] for seed_metrics in detection]
                    row[name] = float(np.mean(values))
                    row[f"{name}_sd"] = float(np.std(values, ddof=1))
            if len(reports) == len(SEEDS):
                tier1, _ = summarize_tier1(reports)
                tier2, _ = summarize_tier2(reports)
                row.update(t1_delta_c=tier1["delta_c"], t2_delta_c=tier2["delta_c"],
                           t1_kappa3=tier1["kappa"][3], t2_kappa10=tier2["kappa"][10])
                for tier in TIERS:
                    seconds = [apk[tier]["seconds"] for report in reports for apk in report["rows"]]
                    row[f"{tier}_seconds_p50"], row[f"{tier}_seconds_p95"] = np.quantile(seconds, [0.5, 0.95])
                row["xai_seconds_per_run"] = float(np.mean([report["runtime"]["seconds"] for report in reports]))
                peaks = [report["runtime"].get("cuda", {}).get("peak_allocated_bytes") for report in reports]
                if all(peak is not None for peak in peaks):
                    row["xai_peak_allocated_gib"] = max(peaks) / 2**30
            summary.append(row)

    pd.DataFrame(individual).drop(columns=["confusion_matrix"], errors="ignore").to_csv(
        args.output / "validation-per-seed.csv", index=False
    )
    pd.DataFrame(summary).to_csv(args.output / "validation-by-epoch.csv", index=False)


if __name__ == "__main__":
    main()
