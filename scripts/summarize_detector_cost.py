#!/usr/bin/env python3
"""Summarize audited CPU detector latency and memory results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stage_detector_cost_kernel import DEFAULT_GNNS, GNNS, SEEDS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gnns", nargs="+", choices=GNNS, default=DEFAULT_GNNS,
                        help="Expected GNNs in the staged manifest (default: all)")
    parser.add_argument("--graph-stats", type=Path, help="Locked FCG strata for reporting p95 on APKs with code")
    parser.add_argument("--gnn-only", action="store_true")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    args = parser.parse_args()
    reports = [json.loads(p.read_text()) for p in sorted(args.input.glob("*-cost.json"))]
    models = args.gnns if args.gnn_only else [*args.gnns, "linear_svm", "random_forest", "xgboost"]
    expected = {(kind, seed) for kind in models for seed in SEEDS}
    actual = {(r["model"], r["seed"]) for r in reports}
    if actual != expected or len(reports) != len(expected):
        raise ValueError(f"Unexpected or missing model/seed pairs: {expected ^ actual}")
    scope = {(r["cpu_model"], r["threads"], r["platform"], r["scope"]) for r in reports}
    if len(scope) != 1:
        raise ValueError(f"Hardware or measurement scope differs: {scope}")
    cohort = [(row["apk_sha256"], row["label"], row["year"]) for row in reports[0]["rows"]]
    size = 584 if args.split == "validation" else 903
    if any(r.get("split", "test") != args.split for r in reports):
        raise ValueError("Mixed or incorrect detector cost splits")
    if len(cohort) != size or len({item[0] for item in cohort}) != size:
        raise ValueError("Invalid detector cohort")
    with_code = None
    if args.graph_stats is not None:
        stats = pd.read_parquet(args.graph_stats).set_index("apk_sha256")
        split_stats = stats[stats.split == args.split].loc[[sha for sha, _, _ in cohort]]
        if not split_stats.index.is_unique or not split_stats["packed_stub"].isin([0, 1]).all():
            raise ValueError("Invalid graph strata for the requested cohort")
        if list(split_stats[["label", "year"]].itertuples(index=False, name=None)) != [
            (label, year) for _, label, year in cohort
        ]:
            raise ValueError("Graph strata labels or years differ from the measured cohort")
        with_code = split_stats["packed_stub"].eq(0).to_numpy()
        if not with_code.any():
            raise ValueError("No APKs with code in the measured cohort")
    summaries = []
    for report in reports:
        rows = report["rows"]
        if [(row["apk_sha256"], row["label"], row["year"]) for row in rows] != cohort:
            raise ValueError(f"Cohort mismatch for {report['model']} seed {report['seed']}")
        latencies = np.array([row["latency_ms"] for row in rows])
        rss = np.array([row["peak_rss_mib"] for row in rows])
        score_errors = np.array([row["score_error"] for row in rows])
        if (
            report["apks"] != len(cohort)
            or not np.all(np.isfinite(latencies) & (latencies > 0))
            or not np.all(np.isfinite(rss) & (rss > 0))
            or any(row["verdict"] != row.get("reference_verdict", row["verdict"]) for row in rows)
            or not np.all(np.isfinite(score_errors) & (score_errors >= 0) & (score_errors <= 1e-4))
            or not np.isclose(np.percentile(latencies, 95), report["latency_ms_p95"])
            or not np.isclose(rss.max(), report["peak_rss_mib"])
        ):
            raise ValueError(f"Cost report audit failed for {report['model']} seed {report['seed']}")
        summary = {key: value for key, value in report.items() if key != "rows"}
        if with_code is not None:
            summary["latency_ms_p95_with_code"] = float(np.percentile(latencies[with_code], 95))
        summaries.append(summary)
    frame = pd.DataFrame(summaries)
    args.output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output / "detector-cost-per-seed.csv", index=False)
    cpu, threads, _, _ = scope.pop()
    headers = ["Mô hình", "p95 latency từ đầu vào đã trích xuất (ms/APK)", "Peak RSS (MiB)"]
    if with_code is not None:
        headers.append(f"p95 latency trên {with_code.sum()} APK có mã (ms/APK)")
    lines = [
        "# Chi phí suy luận detector trên CPU", "",
        f"{size} APK {args.split}, batch 1, {threads} luồng trên {cpu}. "
        "Đo từ đầu vào đã trích xuất trong RAM đến nhãn dự đoán. "
        "Mỗi seed chạy trong tiến trình riêng. Báo trung bình ± SD qua ba seed.", "",
        "| " + " | ".join(headers) + " |",
        "| --- |" + " ---: |" * (len(headers) - 1),
    ]
    for kind, group in frame.groupby("model", sort=True):
        ms, rss = group.latency_ms_p95, group.peak_rss_mib
        values = [kind, f"{ms.mean():.2f} ± {ms.std():.2f}", f"{rss.mean():.1f} ± {rss.std():.1f}"]
        if with_code is not None:
            code_ms = group.latency_ms_p95_with_code
            values.append(f"{code_ms.mean():.2f} ± {code_ms.std():.2f}")
        lines.append("| " + " | ".join(values) + " |")
    (args.output / "DETECTOR_COST.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
