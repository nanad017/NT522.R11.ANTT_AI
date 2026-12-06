#!/usr/bin/env python3
"""Build the leaderboard from verified results on the locked test cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from explain import BENCHMARK_SEED, BUDGETS, CLASSICAL, GRAPH, RANDOM_TRIALS, graph_mask_batch_size
from run_xai_kaggle import SEEDS
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from android_models.metrics import binary_metrics
from android_models.registry import write_json_atomic

MODELS = CLASSICAL + GRAPH


def win_rate(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    tied = np.isclose(left, right, rtol=1e-4, atol=1e-5)
    return np.where(tied, 0.5, left > right)


def read_run(
    path: Path, model: str, seed: int, cohort: list[tuple],
    batch: int = 1, graph_budget: list[int] | None = None,
) -> dict:
    report = json.loads(path.read_text())
    expected = {
        "model": model,
        "seed": seed,
        "split": "test",
        "mask_batch_size": batch,
        "mask_graph_budget": graph_budget,
        "scope": "security_concept_channels_zero_mask",
        "random_trials": RANDOM_TRIALS,
        "benchmark_seed": BENCHMARK_SEED,
        "budgets": list(BUDGETS),
    }
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Incompatible benchmark configuration in {path}")
    device = report["device"]
    is_expected_device = (
        device == "cpu"
        if model in CLASSICAL
        else device.startswith("cuda:") and "T4" in report["runtime"]["cuda"]["name"]
    )
    if not is_expected_device or report["runtime"]["cpu_threads"] != 2:
        raise ValueError(f"Incompatible runtime in {path}")
    rows = report["rows"]
    if [(row["apk_sha256"], row["label"], row["year"]) for row in rows] != cohort:
        raise ValueError(f"APK identity, label, year, or order differs in {path}")
    effective_batches = [batch] * len(rows)
    if graph_budget is not None:
        effective_batches = [
            graph_mask_batch_size(batch, row["nodes"], row["edges"], *graph_budget)
            for row in rows
        ]
    if [row["effective_mask_batch_size"] for row in rows] != effective_batches:
        raise ValueError(f"Effective batch differs in {path}")
    if any(
        [item["k"] for item in row["curves"]] != list(BUDGETS)
        or sorted(row["ranked_concepts"]) != report["concepts"]
        for row in rows
    ):
        raise ValueError(f"Explanation budgets or concepts differ in {path}")
    return report


def qualified_graph_batches(pilot_path: Path) -> dict[str, tuple[int, list[int]]]:
    pilot = json.loads(pilot_path.read_text())
    selected = pilot["recommended_mask_batches"]
    if pilot["mode"] != "pilot-gpu" or pilot["cpu_threads"] != 2 or set(selected) != set(GRAPH):
        raise ValueError("Expected a two-thread GPU pilot qualifying all GNNs")
    qualified = {}
    for model, batch in selected.items():
        measurements = [
            row for row in pilot["outcomes"]
            if row["model"] == model and row["mask_batch_size"] == batch
            and row["returncode"] == 0 and row["matches_batch_one"]
            and row["reserved_fraction"] <= pilot["max_reserved_fraction"]
        ]
        if len(measurements) != 1:
            raise ValueError(f"Expected one qualifying batch measurement for {model}")
        measured = measurements[0]
        qualified[model] = (
            batch, [batch * measured["peak_graph_nodes"], batch * measured["peak_graph_edges"]]
        )
    return qualified


def operating_metrics(root: Path, report: dict, labels: np.ndarray) -> dict:
    path = root / report["model"] / f"seed_{report['seed']}" / "metrics/predictions.parquet"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != report["predictions_sha256"]:
            raise ValueError(f"Prediction artifact differs from the run in {path}")
    field = "score" if report["model"] in CLASSICAL else "probability"
    stored = pq.read_table(
        path,
        columns=["split", "apk_sha256", "threshold", field],
        filters=[("split", "in", ["test", "validation"])],
    ).to_pylist()
    thresholds = {row["threshold"] for row in stored}
    if {row["split"] for row in stored} != {"validation", "test"} or len(thresholds) != 1:
        raise ValueError(f"Expected one frozen validation threshold in {path}")
    test = sorted((r for r in stored if r["split"] == "test"), key=lambda r: r["apk_sha256"])
    if [r["apk_sha256"] for r in test] != [r["apk_sha256"] for r in report["rows"]]:
        raise ValueError(f"Stored test predictions differ from benchmark in {path}")
    scores = np.array([r[field] for r in test])
    return binary_metrics(labels, scores, thresholds.pop())


def summarize(
    model: str, reports: list[dict], labels: np.ndarray, detection: list[dict]
) -> tuple[dict, np.ndarray]:
    rows = [report["rows"] for report in reports]
    scores = np.array([[row["score"] for row in seed] for seed in rows])
    curves = np.array(
        [
            [
                [
                    [
                        c["deletion"],
                        c["random_deletion"],
                        c["retention_gap"],
                        c["random_retention_gap"],
                    ]
                    for c in row["curves"]
                ]
                for row in seed
            ]
            for seed in rows
        ]
    )
    if not np.isfinite(scores).all() or not np.isfinite(curves).all():
        raise ValueError(f"Non-finite scores for {model}")
    deletion = win_rate(curves[..., 0], curves[..., 1])
    retention = win_rate(curves[..., 3], curves[..., 2])
    by_budget = (deletion + retention) / 2
    # At k=1, single-concept deletion defines the explainer ranking itself.
    primary = by_budget[:, :, 1:].mean(axis=2)
    ap = [row["pr_auc"] for row in detection]
    roc_auc = [row["roc_auc"] for row in detection]
    detector_metrics = (
        "f1",
        "precision",
        "recall_tpr",
        "specificity_tnr",
        "balanced_accuracy",
        "mcc",
        "fpr",
    )
    top_lists = [[row["ranked_concepts"] for row in seed] for seed in rows]
    jaccard = {}
    for k in BUDGETS:
        pairs = (
            (set(a[:k]), set(b[:k]))
            for left, right in combinations(top_lists, 2)
            for a, b in zip(left, right, strict=True)
        )
        jaccard[k] = float(np.mean([len(a & b) / len(a | b) for a, b in pairs]))
    effects = np.array(
        [
            [[row["single_deletion"][c] for c in reports[0]["concepts"]] for row in seed]
            for seed in rows
        ]
    )
    if not np.isfinite(effects).all():
        raise ValueError(f"Non-finite single-deletion effects for {model}")
    active = np.any(np.abs(effects) > 1e-5, axis=-1)
    weights = np.abs(effects[active])
    proportions = weights / weights.sum(axis=-1, keepdims=True)
    safe_proportions = np.where(proportions > 0, proportions, 1.0)
    entropy = -(proportions * np.log(safe_proportions)).sum(axis=-1)
    rank_vectors = rankdata(effects, axis=-1)
    rank_vectors -= rank_vectors.mean(axis=-1, keepdims=True)
    norms = np.linalg.norm(rank_vectors, axis=-1)
    correlations = []
    for a, b in combinations(range(len(SEEDS)), 2):
        eligible = active[a] & active[b] & (norms[a] > 0) & (norms[b] > 0)
        corr = (rank_vectors[a, eligible] * rank_vectors[b, eligible]).sum(axis=-1)
        correlations.extend(corr / (norms[a, eligible] * norms[b, eligible]))
    elapsed = [row["seconds"] for seed in rows for row in seed]
    deletion_gain = curves[..., 0] - curves[..., 1]
    retention_gain = curves[..., 3] - curves[..., 2]
    deletion_scale = np.abs(curves[..., 0]) + np.abs(curves[..., 1])
    retention_scale = curves[..., 2] + curves[..., 3]
    relative_deletion_gain = np.divide(
        deletion_gain, deletion_scale, out=np.zeros_like(deletion_gain), where=deletion_scale > 1e-5
    )
    relative_retention_gain = np.divide(
        retention_gain,
        retention_scale,
        out=np.zeros_like(retention_gain),
        where=retention_scale > 1e-5,
    )
    deletion_step = np.diff(curves[..., 0], axis=-1)
    retention_step = -np.diff(curves[..., 2], axis=-1)
    thresholds = np.array([item["threshold"] for item in detection])[:, None]
    predicted_positive = scores >= thresholds
    delete_positive = scores[..., None] - curves[..., 0] >= thresholds[..., None]
    perturbed_ranking = {}
    for i, k in enumerate(BUDGETS):
        perturbed_ranking[k] = {}
        for name, index in (("top_deletion", 0), ("mean_random_deletion", 1)):
            shifted = scores - curves[..., i, index]
            perturbed_ranking[k].update(
                {
                    f"ap_after_{name}": float(
                        np.mean([average_precision_score(labels, score) for score in shifted])
                    ),
                    f"roc_auc_after_{name}": float(
                        np.mean([roc_auc_score(labels, score) for score in shifted])
                    ),
                }
            )
    raw = dict(
        zip(
            ("deletion", "random_deletion", "retention_gap", "random_retention_gap"),
            curves.mean(axis=(0, 1)).T,
            strict=True,
        )
    )
    return {
        "model": model,
        "ap_mean": float(np.mean(ap)),
        "ap_seed_sd": float(np.std(ap, ddof=1)),
        "roc_auc_mean": float(np.mean(roc_auc)),
        "xai_score": float(primary.mean()),
        "xai_seed_sd": float(primary.mean(axis=1).std(ddof=1)),
        "xai_benign": float(primary[:, labels == 0].mean()),
        "xai_malware": float(primary[:, labels == 1].mean()),
        "detection": {
            key: float(np.mean([row[key] for row in detection])) for key in detector_metrics
        },
        "score_kind": reports[0]["score_kind"],
        "deletion_aopc_sampled": float(curves[..., 0].mean()),
        "deletion_aopc_gain_sampled": float(deletion_gain.mean()),
        "retention_gain_sampled": float(retention_gain.mean()),
        "relative_deletion_gain": float(relative_deletion_gain.mean()),
        "relative_retention_gain": float(relative_retention_gain.mean()),
        "deletion_nondecreasing_step_rate": float((deletion_step >= -1e-5).mean()),
        "retention_nonincreasing_step_rate": float((retention_step >= -1e-5).mean()),
        "attribution_coverage": float(active.mean()),
        "normalized_attribution_entropy": (
            float(entropy.mean() / np.log(effects.shape[-1])) if entropy.size else None
        ),
        "effective_concepts": float(np.exp(entropy).mean()) if entropy.size else None,
        "spearman_between_seeds": float(np.mean(correlations)) if correlations else None,
        "spearman_coverage": len(correlations) / (len(labels) * len(list(combinations(SEEDS, 2)))),
        "runtime": {
            "device": reports[0]["runtime"].get("cuda", {}).get("name", "CPU"),
            "max_mask_batch": reports[0]["mask_batch_size"],
            "median_seconds": float(np.median(elapsed)),
            "p95_seconds": float(np.percentile(elapsed, 95)),
            "mean_forward_passes": float(
                np.mean([row["forward_passes"] for seed in rows for row in seed])
            ),
        },
        "budgets": {
            k: {
                "deletion_win": float(deletion[..., i].mean()),
                "retention_win": float(retention[..., i].mean()),
                "deletion_tie": float((deletion[..., i] == 0.5).mean()),
                "retention_tie": float((retention[..., i] == 0.5).mean()),
                "relative_deletion_gain": float(relative_deletion_gain[..., i].mean()),
                "relative_retention_gain": float(relative_retention_gain[..., i].mean()),
                "deletion_changes_score": float((np.abs(curves[..., i, 0]) > 1e-5).mean()),
                "retention_preserves_score": float((curves[..., i, 2] <= 1e-5).mean()),
                "deletion_positive_to_negative": (
                    float((~delete_positive[..., i][predicted_positive]).mean())
                    if predicted_positive.any()
                    else None
                ),
                "jaccard": jaccard[k],
                "retained_fraction_of_concepts": k / effects.shape[-1],
                **perturbed_ranking[k],
                **{key: float(values[i]) for key, values in raw.items()},
            }
            for i, k in enumerate(BUDGETS)
        },
        "by_seed": {
            seed: {
                "ap": float(ap[i]),
                "roc_auc": float(roc_auc[i]),
                "xai_score": float(primary[i].mean()),
                "operating_metrics": {
                    key: detection[i][key]
                    for key in (*detector_metrics, "threshold", "confusion_matrix")
                },
            }
            for i, seed in enumerate(SEEDS)
        },
    }, primary.mean(axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("catalog", "experiments", "cpu-output", "gpu-output", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--gpu-pilot-report", type=Path, help="Audit dynamic GPU batches against this pilot")
    args = parser.parse_args()
    gpu_batches = qualified_graph_batches(args.gpu_pilot_report) if args.gpu_pilot_report else {}
    data = pq.read_table(
        args.catalog, filters=[("split", "=", "test")], columns=["apk_sha256", "label", "year"]
    ).to_pylist()
    cohort = sorted((row["apk_sha256"], row["label"], row["year"]) for row in data)
    if len(cohort) != 903 or len({row[0] for row in cohort}) != len(cohort):
        raise ValueError("Expected 903 unique test APKs in the AndroZoo 10k catalog")
    labels = np.array([row[1] for row in cohort])
    if set(labels) != {0, 1}:
        raise ValueError("Both benign and malware labels are required")
    entries = []
    paired = {}
    common_concepts = None
    for model in MODELS:
        root = args.cpu_output if model in CLASSICAL else args.gpu_output
        batch, graph_budget = gpu_batches.get(model, (1, None))
        reports = [
            read_run(root / f"{model}-{seed}-batch{batch}.json", model, seed, cohort, batch, graph_budget)
            for seed in SEEDS
        ]
        for report in reports:
            if common_concepts is None:
                common_concepts = report["concepts"]
            if report["concepts"] != common_concepts:
                raise ValueError("Expected identical concept lists for all checkpoints")
        detection = [operating_metrics(args.experiments, report, labels) for report in reports]
        entry, paired[model] = summarize(model, reports, labels, detection)
        entries.append(entry)

    entries.sort(key=lambda row: (-row["xai_score"], row["model"]))
    leader = paired[entries[0]["model"]]
    rng = np.random.default_rng(BENCHMARK_SEED)
    # Use the same sampled APK indices for every model, preserving class prevalence.
    strata = [np.flatnonzero(labels == label) for label in (0, 1)]
    draws = np.concatenate([rng.choice(s, (2_000, len(s))) for s in strata], axis=1)
    ap_order = sorted(entries, key=lambda row: (-row["ap_mean"], row["model"]))
    for place, row in enumerate(ap_order, 1):
        row["ap_rank"] = place
    for place, row in enumerate(entries, 1):
        row["xai_rank"] = place
        delta = paired[row["model"]] - leader
        row["delta_vs_xai_leader_ci95"] = np.quantile(
            delta[draws].mean(axis=1), [0.025, 0.975]
        ).tolist()

    args.output.mkdir(parents=True, exist_ok=True)
    batch_metadata = {"batch": 1}
    if gpu_batches:
        batch_metadata = {"mask_batch_policy": {
            "cpu": 1,
            "gpu": {
                model: {"max_masks": batch, "max_nodes": budget[0], "max_edges": budget[1]}
                for model, (batch, budget) in gpu_batches.items()
            },
        }}
    write_json_atomic(
        args.output / "leaderboard.json",
        {
            "apks": len(cohort),
            "malware": int(labels.sum()),
            "seeds": SEEDS,
            **batch_metadata,
            "concepts": common_concepts,
            "models": entries,
        },
    )
    lines = [
        "# Benchmark AndroZoo 10k",
        "",
        "903 APK test · 3 seed · batch mask động trên GPU · batch mask 1 trên CPU"
        if gpu_batches else "903 APK test · 3 seed · mask batch 1",
        "",
        "| Hạng XAI | Mô hình | XAI | Benign | Malware | Δ XAI với đầu bảng (95% CI) | AP | Hạng AP |",
        "| ---: | --- | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for row in entries:
        lo, hi = row["delta_vs_xai_leader_ci95"]
        lines.append(
            f"| {row['xai_rank']} | {row['model']} | {row['xai_score']:.4f} |"
            f" {row['xai_benign']:.4f} | {row['xai_malware']:.4f} |"
            f" [{lo:.4f}, {hi:.4f}] | {row['ap_mean']:.4f} | {row['ap_rank']} |"
        )
    lines.extend(
        [
            "",
            "## Fidelity, độ ổn định và độ tập trung",
            "",
            "| Mô hình | k | Deletion thắng random | Retention thắng random | Δ deletion tương đối | Δ retention tương đối | Jaccard |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in entries:
        for k, metrics in row["budgets"].items():
            lines.append(
                f"| {row['model']} | {k} | {metrics['deletion_win']:.4f} |"
                f" {metrics['retention_win']:.4f} | {metrics['relative_deletion_gain']:.4f} |"
                f" {metrics['relative_retention_gain']:.4f} | {metrics['jaccard']:.4f} |"
            )
    lines.extend(
        [
            "",
            "## Phân loại với ngưỡng đã khóa trên validation",
            "",
            "| Mô hình | ROC-AUC | F1 | MCC | Precision | Recall | Specificity | FPR | Balanced accuracy |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in ap_order:
        detection = row["detection"]
        metrics = (
            "f1",
            "mcc",
            "precision",
            "recall_tpr",
            "specificity_tnr",
            "fpr",
            "balanced_accuracy",
        )
        values = " | ".join(f"{detection[key]:.4f}" for key in metrics)
        lines.append(f"| {row['model']} | {row['roc_auc_mean']:.4f} | {values} |")
    lines.extend(
        [
            "",
            "## Chi phí giải thích",
            "",
        "Đọc thời gian theo thiết bị và cấu hình batch của từng mô hình.",
        "",
            "| Mô hình | Thiết bị | Mask tối đa mỗi batch | Median s/APK | P95 s/APK | Forward trung bình/APK |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in entries:
        runtime = row["runtime"]
        lines.append(
            f"| {row['model']} | {runtime['device']} | {runtime['max_mask_batch']} | {runtime['median_seconds']:.4f} |"
            f" {runtime['p95_seconds']:.4f} | {runtime['mean_forward_passes']:.2f} |"
        )
    lines += [
        "",
        "Các metric chi tiết, số liệu thô theo đơn vị score và kết quả từng seed có trong leaderboard.json.",
    ]
    (args.output / "leaderboard.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
