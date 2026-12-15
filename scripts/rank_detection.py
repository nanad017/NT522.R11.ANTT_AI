#!/usr/bin/env python3
"""Uniform detection comparison for ML baselines, GNN baselines and new GNN methods.

Every run is read from ``<root>/<model>/seed_<seed>/metrics/predictions.parquet`` and checked before
it is scored: identical APK sets and labels per split, one frozen threshold per run, and that
threshold reproduced by ``choose_threshold`` on the run's own validation scores. A model enters the
ranking only with the full seed set. ``--pair new=reference`` adds a paired, label-stratified
bootstrap over test APKs for the seed-averaged PR-AUC difference and a non-inferiority verdict.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score

from android_models.metrics import binary_metrics, choose_threshold
from android_models.registry import write_json_atomic

SEEDS = (13, 42, 2026)
SPLITS = ("train", "validation", "test")
METRICS = ("pr_auc", "roc_auc", "f1", "mcc", "precision", "recall_tpr", "tpr", "fpr")


def _score_field(columns: list[str]) -> str:
    # Classical runs threshold the decision score; GNN runs threshold the probability.
    return "score" if "score" in columns else "probability"


def load_run(path: Path) -> dict[str, Any]:
    table = pq.read_table(path).to_pandas()
    field = _score_field(list(table.columns))
    run: dict[str, Any] = {"path": str(path), "field": field, "splits": {}}
    for split in SPLITS:
        part = table[table["split"] == split].sort_values("apk_sha256")
        run["splits"][split] = {
            "sha": part["apk_sha256"].tolist(),
            "y": part["label"].to_numpy(dtype=np.int64),
            "score": part[field].to_numpy(dtype=np.float64),
        }
    thresholds = table["threshold"].unique()
    if len(thresholds) != 1:
        raise ValueError(f"{path}: expected one frozen threshold, found {len(thresholds)}")
    run["threshold"] = float(thresholds[0])
    val = run["splits"]["validation"]
    recomputed = choose_threshold(val["y"], val["score"])["threshold"]
    run["threshold_reproduced"] = bool(np.isclose(recomputed, run["threshold"], rtol=0, atol=1e-9))
    test = run["splits"]["test"]
    run["test_metrics"] = binary_metrics(test["y"], test["score"], run["threshold"])
    return run


def discover(roots: list[Path]) -> dict[str, dict[int, Path]]:
    found: dict[str, dict[int, Path]] = {}
    for root in roots:
        for path in sorted(root.glob("*/seed_*/metrics/predictions.parquet")):
            model, seed = path.parts[-4], int(path.parts[-3].removeprefix("seed_"))
            if seed in found.get(model, {}):
                raise ValueError(f"{model} seed {seed} found under two roots")
            found.setdefault(model, {})[seed] = path
    return found


def paired_pr_auc_bootstrap(
    new: list[np.ndarray], ref: list[np.ndarray], y: np.ndarray, resamples: int, seed: int
) -> dict[str, float]:
    """Seed-averaged PR-AUC difference (new - reference) with a label-stratified paired bootstrap."""

    def mean_ap(scores: list[np.ndarray], idx: np.ndarray) -> float:
        return float(np.mean([average_precision_score(y[idx], s[idx]) for s in scores]))

    full = np.arange(len(y))
    point = mean_ap(new, full) - mean_ap(ref, full)
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(y == c) for c in (0, 1)]
    # Resampling changes multiplicities, never the order of distinct scores.
    # Integrate precision at the end of each tie group, as in sklearn.
    def prepare(score):
        order = np.argsort(score)[::-1]
        ends = np.r_[np.flatnonzero(np.diff(score[order])), len(order) - 1]
        return order, ends

    def ap(weights, order, ends):
        sorted_weights = weights[:, order]
        tp = np.cumsum(sorted_weights * y[order], axis=1)[:, ends]
        total = np.cumsum(sorted_weights, axis=1)[:, ends]
        precision = tp / np.maximum(total, 1)
        return (precision * np.diff(tp, axis=1, prepend=0)).sum(axis=1) / len(strata[1])

    groups = [[prepare(score) for score in scores] for scores in (new, ref)]
    deltas = np.empty(resamples)
    for start in range(0, resamples, 128):
        batch = deltas[start:start + 128]
        weights = np.zeros((len(batch), len(y)), dtype=np.int32)
        for row in weights:
            idx = np.concatenate([rng.choice(s, size=s.size, replace=True) for s in strata])
            row[:] = np.bincount(idx, minlength=len(y))
        left, right = (np.mean([ap(weights, *item) for item in group], axis=0) for group in groups)
        batch[:] = left - right
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"delta": point, "ci95_low": float(lo), "ci95_high": float(hi)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", type=Path, nargs="+", required=True)
    parser.add_argument("--pair", nargs="*", default=[], help="new_model=reference_model")
    parser.add_argument("--margin", type=float, default=0.01, help="Non-inferiority margin on PR-AUC")
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True, help="Folder for DETECTION.md/json")
    args = parser.parse_args()

    found = discover(args.roots)
    runs = {m: {s: load_run(p) for s, p in sorted(seeds.items())} for m, seeds in found.items()}

    reference = next(iter(next(iter(runs.values())).values()))
    issues: list[str] = []
    for model, seeds in runs.items():
        for seed, run in seeds.items():
            for split in SPLITS:
                a, b = run["splits"][split], reference["splits"][split]
                if a["sha"] != b["sha"] or not np.array_equal(a["y"], b["y"]):
                    issues.append(f"{model} seed {seed}: {split} APKs or labels differ from the reference")
            if not run["threshold_reproduced"]:
                issues.append(f"{model} seed {seed}: stored threshold is not max-F1 on validation")
    if issues:
        raise SystemExit("Comparison is not uniform:\n" + "\n".join(issues))

    entries = []
    for model, seeds in sorted(runs.items()):
        complete = tuple(sorted(seeds)) == SEEDS
        row: dict[str, Any] = {"model": model, "seeds": sorted(seeds), "complete": complete}
        for metric in METRICS:
            values = [seeds[s]["test_metrics"][metric] for s in sorted(seeds)]
            row[metric] = float(np.mean(values))
            row[f"{metric}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        row["score_field"] = next(iter(seeds.values()))["field"]
        entries.append(row)
    entries.sort(key=lambda r: (not r["complete"], -r["pr_auc"], r["model"]))

    y_test = reference["splits"]["test"]["y"]
    pairs = []
    for spec in args.pair:
        new, ref = spec.split("=", 1)
        if new not in runs or ref not in runs:
            pairs.append({"new": new, "reference": ref, "status": "missing model"})
            continue
        shared = sorted(set(runs[new]) & set(runs[ref]))
        result = paired_pr_auc_bootstrap(
            [runs[new][s]["splits"]["test"]["score"] for s in shared],
            [runs[ref][s]["splits"]["test"]["score"] for s in shared],
            y_test,
            args.resamples,
            seed=0,
        )
        complete = tuple(shared) == SEEDS
        verdict = (
            "non-inferior" if result["ci95_low"] > -args.margin else "inferiority not excluded"
        )
        pairs.append(
            {"new": new, "reference": ref, "seeds": shared, "complete": complete,
             "margin": args.margin, **result,
             "verdict": verdict if complete else f"{verdict} (provisional: seeds {shared})"}
        )

    args.output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        args.output / "detection.json",
        {"test_apks": int(y_test.size), "malware": int(y_test.sum()), "models": entries, "pairs": pairs},
    )

    def fmt(row: dict[str, Any], key: str) -> str:
        sd = row.get(f"{key}_sd")
        return f"{row[key]:.4f}" + (f" ± {sd:.4f}" if sd is not None else "")

    lines = [
        "# Detection trên test temporal",
        "",
        (f"Cohort test {y_test.size} APK ({int(y_test.sum())} malware). Mọi run được kiểm tra cùng tập APK và nhãn ở "
        "train/validation/test, một ngưỡng duy nhất và ngưỡng đó tái lập đúng bằng max-F1 trên validation. "
        "Chỉ mô hình đủ seed 13, 42, 2026 được xếp hạng. Sinh bởi `scripts/rank_detection.py`."),
        "",
        "| Mô hình | Seeds | PR-AUC | ROC-AUC | F1 | MCC | TPR (Recall) ↑ | FPR ↓ |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in entries:
        name = r["model"] if r["complete"] else f"{r['model']} (thiếu seed)"
        lines.append(
            f"| {name} | {','.join(map(str, r['seeds']))} | {fmt(r, 'pr_auc')} | {fmt(r, 'roc_auc')} |"
            f" {fmt(r, 'f1')} | {fmt(r, 'mcc')} | {fmt(r, 'tpr')} | {fmt(r, 'fpr')} |"
        )
    if pairs:
        lines += [
            "",
            f"## Non-inferiority so với backbone gốc (biên {args.margin:.2f} PR-AUC)",
            "",
            "Hiệu PR-AUC trung bình theo seed (mới − gốc), CI 95 % bootstrap ghép cặp theo APK, phân tầng theo nhãn.",
            "",
            "| Mới | Gốc | Seeds | ΔPR-AUC | CI 95 % | Kết luận |",
            "| --- | --- | --- | ---: | --- | --- |",
        ]
        for p in pairs:
            if "delta" not in p:
                lines.append(f"| {p['new']} | {p['reference']} | - | - | - | {p['status']} |")
                continue
            lines.append(
                f"| {p['new']} | {p['reference']} | {','.join(map(str, p['seeds']))} | {p['delta']:+.4f} |"
                f" [{p['ci95_low']:+.4f}, {p['ci95_high']:+.4f}] | {p['verdict']} |"
            )
    (args.output / "DETECTION.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
