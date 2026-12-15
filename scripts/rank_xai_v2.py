#!/usr/bin/env python3
"""Rank FCG GNN explanations with the XAI v2 GNN suite (docs/RESEARCH_GAP_AND_XAI_V2.md).

Only GNN reports enter; classical ML is a detection-only baseline (scripts/rank_detection.py).
Every model is scored on the same cohort, seeds and scoring configuration, and enters the ranking
only with seeds 13, 42 and 2026. Primary metrics, chosen by scripts/analyze_xai_metrics.py:

- T1 ΔC: concept-level characterisation score minus its same-size random baseline (k = 3, 5),
  read together with concept reliance (does the model use concepts) and capture (how much of
  the all-concept effect the top-k concepts carry);
- T2 ΔC: node-level characterisation score minus its random-node baseline (r = 5, 10, 20 %);
- T1 κ@3 and T2 κ@10: chance-corrected cross-seed top-k agreement on the full cohort.

``--pair new=reference`` adds paired, label-stratified bootstrap CIs over APKs for each primary
metric; the Pareto front uses PR-AUC with the four primary metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from android_models.metrics import binary_metrics
from android_models.registry import write_json_atomic
from android_models.xai import (
    cross_seed_stability,
    effective_concepts_and_entropy,
    stratified_paired_bootstrap_ci,
)

SEEDS = (13, 42, 2026)
PRIMARY = ("t1_delta_c", "t2_delta_c", "t1_kappa3", "t2_kappa10")
PRIMARY_LABELS = {
    "t1_delta_c": "T1 ΔC",
    "t2_delta_c": "T2 ΔC",
    "t1_kappa3": "T1 κ@3",
    "t2_kappa10": "T2 κ@10",
}
T1_EVAL = slice(1, None)  # k in {3, 5}; k = 1 only defines the ranking


def _curves(rows: list[dict], tier: str, key: str) -> np.ndarray:
    return np.array([[c[key] for c in row[tier]["curves"]] for row in rows], dtype=np.float64)


def _detection(roots: list[Path], report: dict[str, Any]) -> dict[str, Any]:
    for root in roots:
        path = root / report["model"] / f"seed_{report['seed']}" / "metrics/predictions.parquet"
        if path.exists():
            break
    else:
        raise FileNotFoundError(f"No predictions for {report['model']} seed {report['seed']}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != report["predictions_sha256"]:
            raise ValueError(f"Prediction hash mismatch for {path}")
    stored = {
        r["apk_sha256"]: r
        for r in pq.read_table(path, filters=[("split", "=", report["split"])]).to_pylist()
    }
    ordered = [stored[r["apk_sha256"]] for r in report["rows"]]
    labels = np.array([r["label"] for r in report["rows"]], dtype=np.int64)
    scores = np.array([float(r["probability"]) for r in ordered])
    return binary_metrics(labels, scores, float(ordered[0]["threshold"]))


def summarize_tier1(reports: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    rows = [r["rows"] for r in reports]
    concepts = reports[0]["concepts"]

    def seed_mean(key: str) -> np.ndarray:  # [S, N] averaged over k in {3, 5}
        return np.stack([_curves(s, "tier1", key)[:, T1_EVAL].mean(axis=1) for s in rows])

    delta_c = seed_mean("c_score") - seed_mean("random_c_score")
    delta_fp = seed_mean("fid_pos") - seed_mean("random_fid_pos")
    delta_fn = seed_mean("random_fid_neg") - seed_mean("fid_neg")
    delta_dfr = seed_mean("flipped") - seed_mean("random_flipped")
    all_drop = np.array(
        [[max(r["tier1"]["modality_reliance"]["security_concepts"]["py_drop"], 0.0) for r in s] for s in rows]
    )
    reliance = {
        name: float(
            np.mean([[r["tier1"]["modality_reliance"][name]["abs_prob_delta"] for r in s] for s in rows])
        )
        for name in sorted(rows[0][0]["tier1"]["modality_reliance"])
    }
    attrs = np.array(
        [[[r["tier1"]["attributions"][c] for c in concepts] for r in s] for s in rows], dtype=np.float64
    )
    ids = np.arange(len(concepts))
    stability = cross_seed_stability(
        [[ids] * attrs.shape[1] for _ in range(attrs.shape[0])],
        [list(seed_attrs) for seed_attrs in attrs],
        [len(concepts)] * attrs.shape[1],
        ks=(1, 3, 5),
    )
    summary = {
        "delta_c": float(delta_c.mean()),
        "delta_c_seed_sd": float(delta_c.mean(axis=1).std(ddof=1)) if len(rows) > 1 else None,
        "delta_fid_pos": float(delta_fp.mean()),
        "delta_fid_neg": float(delta_fn.mean()),
        "delta_dfr": float(delta_dfr.mean()),
        "concept_reliance": reliance.get("security_concepts"),
        "opcode_reliance": reliance.get("opcodes"),
        "modality_reliance": reliance,
        # Share of the all-concept effect carried by the top-k concepts (ratio of means).
        "capture": float(delta_fp.mean() / all_drop.mean()) if all_drop.mean() > 1e-9 else None,
        "tau_b": stability["tau_b"],
        "kappa": stability["kappa"],
        "coverage": stability["coverage"],
        **effective_concepts_and_entropy(attrs),
        "median_seconds": float(np.median([r["tier1"]["seconds"] for s in rows for r in s])),
    }
    per_apk = {
        "t1_delta_c": delta_c.mean(axis=0),
        "t1_kappa3": stability["per_apk"]["kappa"][3] if stability["per_apk"] else None,
    }
    return summary, per_apk


def summarize_tier2(
    reports: list[dict[str, Any]], key: str = "tier2"
) -> tuple[dict[str, Any] | None, dict[str, np.ndarray]]:
    if any(row.get(key) is None for r in reports for row in r["rows"]):
        return None, {}
    rows = [r["rows"] for r in reports]

    def seed_mean(name: str) -> np.ndarray:  # [S, N] averaged over the sparsity ratios
        return np.stack([_curves(s, key, name).mean(axis=1) for s in rows])

    delta_c = seed_mean("c_score") - seed_mean("random_c_score")
    delta_fp = seed_mean("fid_pos") - seed_mean("random_fid_pos")
    delta_fn = seed_mean("random_fid_neg") - seed_mean("fid_neg")
    ratios = [c["ratio"] for c in rows[0][0][key]["curves"]]
    i10 = ratios.index(0.1) if 0.1 in ratios else 0
    dfr10 = np.stack(
        [_curves(s, key, "flipped")[:, i10] - _curves(s, key, "random_flipped")[:, i10] for s in rows]
    )
    direct = np.mean([_curves(s, key, "direct_security_ratio")[:, i10] for s in rows])
    base = np.mean([_curves(s, key, "graph_direct_security_base_rate")[:, i10] for s in rows])
    stability = cross_seed_stability(
        [[np.asarray(r[key]["top_unit_ids"]) for r in s] for s in rows],
        [[np.asarray(r[key]["top_unit_scores"]) for r in s] for s in rows],
        [int(r[key]["n_active_units"]) for r in rows[0]],
        ks=(10, 50),
    )
    summary = {
        "method": rows[0][0][key]["method"],
        "delta_c": float(delta_c.mean()),
        "delta_c_seed_sd": float(delta_c.mean(axis=1).std(ddof=1)) if len(rows) > 1 else None,
        "delta_fid_pos": float(delta_fp.mean()),
        "delta_fid_neg": float(delta_fn.mean()),
        "delta_dfr_10pct": float(dfr10.mean()),
        "security_enrichment_10pct": float(direct / base) if base > 1e-9 else None,
        # tau-b has no zero chance level on truncated top-K lists; kappa alone measures stability.
        "kappa": stability["kappa"],
        "coverage": stability["coverage"],
        "truncated_tie_fraction": stability["truncated_tie_fraction"],
        "median_seconds": float(np.median([r[key]["seconds"] for s in rows for r in s])),
    }
    per_apk = {
        "t2_delta_c": delta_c.mean(axis=0),
        "t2_kappa10": stability["per_apk"]["kappa"][10] if stability["per_apk"] else None,
    }
    return summary, per_apk


def prediction_agreement(reports: list[dict[str, Any]]) -> float | None:
    preds = [np.array([r["tier1"]["predicted_class"] for r in rep["rows"]]) for rep in reports]
    pairs = list(combinations(preds, 2))
    return float(np.mean([(a == b).mean() for a, b in pairs])) if pairs else None


def pareto_front(entries: list[dict[str, Any]]) -> set[str]:
    axes = ("pr_auc", *PRIMARY)
    vals = {e["model"]: [e["primary"][a] if a in PRIMARY else e[a] for a in axes] for e in entries}
    front = set()
    for m, v in vals.items():
        if None in v:
            continue
        dominated = any(
            all(o >= x for o, x in zip(other, v, strict=True))
            and any(o > x for o, x in zip(other, v, strict=True))
            for n, other in vals.items()
            if n != m and None not in other
        )
        if not dominated:
            front.add(m)
    return front


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-dir", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--predictions-roots",
        type=Path,
        nargs="+",
        required=True,
        help="Folders holding <model>/seed_<seed>/metrics/predictions.parquet",
    )
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--pair", nargs="*", default=[], help="new_model=reference_model")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    by_model: dict[str, list[dict[str, Any]]] = {}
    skipped: set[str] = set()
    for folder in args.reports_dir:
        for path in sorted(folder.rglob("*-v2.json")):
            data = json.loads(path.read_text())
            if data.get("protocol") != "xai_v2_two_tier_calibrated" or data.get("split") != args.split:
                continue
            if not data["rows"] or "nodes" not in data["rows"][0]:
                skipped.add(data["model"])
                continue
            by_model.setdefault(data["model"], []).append(data)
    if not by_model:
        raise ValueError("No GNN XAI v2 reports found")

    first = next(iter(by_model.values()))[0]
    cohort = [(r["apk_sha256"], r["label"], r["year"]) for r in first["rows"]]
    labels = np.array([c[1] for c in cohort], dtype=np.int64)
    config_keys = (
        "concepts",
        "tier1_budgets",
        "tier1_random_trials",
        "tier2_ratios",
        "tier2_random_trials",
        "benchmark_seed",
        "cohort_sha_hash",
    )

    entries: list[dict[str, Any]] = []
    per_apk: dict[str, dict[str, np.ndarray]] = {}
    for model, reports in sorted(by_model.items()):
        reports.sort(key=lambda r: int(r["seed"]))
        if len({int(r["seed"]) for r in reports}) != len(reports):
            raise ValueError(f"Duplicate seed reports for {model}")
        for rep in reports:
            if [(r["apk_sha256"], r["label"], r["year"]) for r in rep["rows"]] != cohort:
                raise ValueError(f"Cohort mismatch in {model} seed {rep['seed']}")
            diff = [k for k in config_keys if rep.get(k) != first.get(k)]
            if diff:
                raise ValueError(f"Scoring configuration differs in {model} seed {rep['seed']}: {diff}")
        detection = [_detection(args.predictions_roots, r) for r in reports]
        tier1, apk1 = summarize_tier1(reports)
        tier2, apk2 = summarize_tier2(reports)
        tier2_int, _ = summarize_tier2(reports, key="tier2_intrinsic")
        seeds = [int(r["seed"]) for r in reports]
        pr = [d["pr_auc"] for d in detection]
        entry: dict[str, Any] = {
            "model": model,
            "seeds": seeds,
            "complete": tuple(seeds) == SEEDS,
            "pr_auc": float(np.mean(pr)),
            "pr_auc_seed_sd": float(np.std(pr, ddof=1)) if len(pr) > 1 else None,
            "prediction_agreement": prediction_agreement(reports),
            "tier1": tier1,
            "tier2": tier2,
            "primary": {
                "t1_delta_c": tier1["delta_c"],
                "t1_kappa3": tier1["kappa"][3],
                "t2_delta_c": tier2["delta_c"] if tier2 else None,
                "t2_kappa10": tier2["kappa"][10] if tier2 else None,
            },
        }
        if tier2_int is not None:
            entry["tier2_intrinsic"] = tier2_int
        entries.append(entry)
        per_apk[model] = {**apk1, **apk2}

    front = pareto_front([e for e in entries if e["complete"]])
    for e in entries:
        e["pareto"] = e["model"] in front
    entries.sort(key=lambda e: (not e["complete"], not e["pareto"], -e["primary"]["t1_delta_c"], e["model"]))

    pairs: list[dict[str, Any]] = []
    for spec in args.pair:
        new, ref = spec.split("=", 1)
        if new not in per_apk or ref not in per_apk:
            pairs.append({"new": new, "reference": ref, "status": "missing model"})
            continue
        result: dict[str, Any] = {
            "new": new,
            "reference": ref,
            "seeds_new": [int(r["seed"]) for r in by_model[new]],
            "seeds_reference": [int(r["seed"]) for r in by_model[ref]],
        }
        if any(tuple(result[key]) != SEEDS for key in ("seeds_new", "seeds_reference")):
            result["status"] = "thiếu seed"
            pairs.append(result)
            continue
        for metric in PRIMARY:
            a, b = per_apk[new].get(metric), per_apk[ref].get(metric)
            if a is None or b is None:
                continue
            delta = a - b
            result[metric] = {"delta": float(delta.mean()), "ci95": stratified_paired_bootstrap_ci(delta, labels)}
        pairs.append(result)

    args.output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        args.output / "leaderboard_v2.json",
        {
            "protocol": "xai_v2_two_tier_calibrated",
            "suite": "gnn",
            "split": args.split,
            "apks": len(cohort),
            "malware": int(labels.sum()),
            "concepts": first["concepts"],
            "skipped_non_gnn": sorted(skipped),
            "models": entries,
            "pairs": pairs,
        },
    )

    def f(v: float | None, d: int = 4) -> str:
        return "-" if v is None else f"{v:.{d}f}"

    def name(e: dict[str, Any]) -> str:
        return e["model"] + ("" if e["complete"] else " (thiếu seed)") + (" ★" if e["pareto"] else "")

    lines = [
        f"# Bảng xếp hạng XAI GNN — split `{args.split}` ({len(cohort)} APK, {int(labels.sum())} malware)",
        "",
        ("Sinh bởi `scripts/rank_xai_v2.py`. ★ = thuộc Pareto front trên PR-AUC và bốn metric chính, chỉ xét mô hình đủ "
        "3 seed. Mọi Δ so với baseline ngẫu nhiên cùng kích thước; κ là đồng thuận top-k giữa các seed đã trừ mức "
        "ngẫu nhiên."),
        "",
        "## Metric chính",
        "",
        "| Mô hình | Seeds | PR-AUC | T1 ΔC | T2 ΔC | T1 κ@3 | T2 κ@10 | Khớp dự đoán giữa seed |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for e in entries:
        p = e["primary"]
        lines.append(
            f"| {name(e)} | {','.join(map(str, e['seeds']))} | {f(e['pr_auc'])} |"
            f" {f(p['t1_delta_c'])} ± {f(e['tier1']['delta_c_seed_sd'])} | {f(p['t2_delta_c'])} |"
            f" {f(p['t1_kappa3'])} | {f(p['t2_kappa10'])} | {f(e['prediction_agreement'], 3)} |"
        )
    lines += [
        "",
        "## Tier 1 — concept bảo mật",
        "",
        ("Concept reliance là thuộc tính của mô hình (xóa toàn bộ concept làm xác suất đổi bao nhiêu). Capture là chất "
        "lượng xếp hạng (top-k mang bao nhiêu phần tác động đó). T1 ΔC phụ thuộc cả hai."),
        "",
        ("| Mô hình | Concept reliance | Opcode reliance | Capture | ΔFid+ | ΔFid− | ΔDFR | τ-b | κ@1 | κ@5 |"
        " Coverage | Eff. concepts |"),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for e in entries:
        t = e["tier1"]
        lines.append(
            f"| {name(e)} | {f(t['concept_reliance'])} | {f(t['opcode_reliance'])} | {f(t['capture'], 3)} |"
            f" {f(t['delta_fid_pos'])} | {f(t['delta_fid_neg'])} | {f(t['delta_dfr'])} | {f(t['tau_b'])} |"
            f" {f(t['kappa'][1])} | {f(t['kappa'][5])} | {f(t['coverage'], 3)} | {f(t['effective_count'], 2)} |"
        )
    lines += [
        "",
        "## Tier 2 — node",
        "",
        ("| Mô hình | Phương pháp | ΔC | ΔFid+ | ΔFid− | ΔDFR@10% | κ@10 | κ@50 | Tie bị cắt @50 |"
        " Sec-Enrich@10% | s/APK |"),
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for e in entries:
        for suffix, t in (("", e["tier2"]), (" (intrinsic)", e.get("tier2_intrinsic"))):
            if t is None:
                continue
            lines.append(
                f"| {name(e)}{suffix} | {t['method']} | {f(t['delta_c'])} | {f(t['delta_fid_pos'])} |"
                f" {f(t['delta_fid_neg'])} | {f(t['delta_dfr_10pct'])} | {f(t['kappa'][10])} |"
                f" {f(t['kappa'][50])} | {f(t['truncated_tie_fraction'][50], 3)} |"
                f" {f(t['security_enrichment_10pct'], 2)} | {t['median_seconds']:.3f} |"
            )
    if pairs:
        lines += [
            "",
            "## So với backbone gốc (Δ = mới − gốc, CI 95 % bootstrap ghép cặp theo APK)",
            "",
            "| Mới | Gốc | " + " | ".join(PRIMARY_LABELS[m] for m in PRIMARY) + " |",
            "| --- | --- | " + " | ".join("---" for _ in PRIMARY) + " |",
        ]
        for p in pairs:
            if "status" in p:
                lines.append(f"| {p['new']} | {p['reference']} | {p['status']} |" + " |" * (len(PRIMARY) - 1))
                continue
            cells = [
                "-" if p.get(m) is None else f"{p[m]['delta']:+.4f} [{p[m]['ci95'][0]:+.4f}, {p[m]['ci95'][1]:+.4f}]"
                for m in PRIMARY
            ]
            lines.append(f"| {p['new']} | {p['reference']} | " + " | ".join(cells) + " |")
    if skipped:
        lines += ["", f"Bỏ qua báo cáo không phải GNN: {', '.join(sorted(skipped))}."]
    (args.output / "leaderboard_v2.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
