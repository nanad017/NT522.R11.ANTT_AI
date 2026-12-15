#!/usr/bin/env python3
"""Meta-evaluate candidate GNN explanation metrics on collected XAI v2 reports.

For every candidate metric this reports, over model x seed units (or seed pairs for stability):
- discriminability: share of variance between models (eta^2 of a one-way ANOVA) and the F ratio;
  a metric whose seed-to-seed spread swamps the model differences cannot rank models;
- precision: mean width of the 95 % bootstrap CI over APKs for one model-seed unit;
- chance level: the metric's value for the matched random explanation, where one exists;
- redundancy: Spearman correlation between metrics across units.
The criteria follow the reliability analysis of Tomsett et al. (AAAI 2020) for saliency metrics.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import f_oneway, spearmanr

from android_models.xai import cross_seed_stability

BUDGET_SLICE = slice(1, None)  # Tier 1 k in {3, 5}; k = 1 defines the ranking


def per_apk_metrics(report: dict) -> dict[str, np.ndarray]:
    rows = report["rows"]

    def t1(key: str) -> np.ndarray:
        return np.array([[c[key] for c in r["tier1"]["curves"]] for r in rows])[:, BUDGET_SLICE].mean(1)

    def t2(key: str) -> np.ndarray:
        return np.array([[c[key] for c in r["tier2"]["curves"]] for r in rows]).mean(1)

    preds = np.array([r["tier1"]["predicted_class"] for r in rows])
    mal = preds == 1
    out = {
        "T1 C": t1("c_score"),
        "T1 ΔC": t1("c_score") - t1("random_c_score"),
        "T1 ΔFid+": t1("fid_pos") - t1("random_fid_pos"),
        "T1 ΔFid-": t1("random_fid_neg") - t1("fid_neg"),
        "T1 ΔDFR": t1("flipped") - t1("random_flipped"),
        "T2 C": t2("c_score"),
        "T2 ΔC": t2("c_score") - t2("random_c_score"),
        "T2 ΔFid+": t2("fid_pos") - t2("random_fid_pos"),
        "T2 ΔFid-": t2("random_fid_neg") - t2("fid_neg"),
        "T2 ΔDFR": t2("flipped") - t2("random_flipped"),
        "T2 Sec-Enrich": np.array(
            [
                r["tier2"]["curves"][1]["direct_security_ratio"]
                / max(r["tier2"]["curves"][1]["graph_direct_security_base_rate"], 1e-9)
                for r in rows
            ]
        ),
        "Opcode reliance": np.array([r["tier1"]["modality_reliance"]["opcodes"]["abs_prob_delta"] for r in rows]),
        "Concept reliance": np.array(
            [r["tier1"]["modality_reliance"]["security_concepts"]["abs_prob_delta"] for r in rows]
        ),
    }
    out["T1 ΔDFR (mal)"] = np.where(mal, out["T1 ΔDFR"], np.nan)
    return out


def chance_levels(report: dict) -> dict[str, float]:
    rows = report["rows"]
    rc1 = np.array([[c["random_c_score"] for c in r["tier1"]["curves"]] for r in rows])[:, BUDGET_SLICE]
    rc2 = np.array([[c["random_c_score"] for c in r["tier2"]["curves"]] for r in rows])
    return {"T1 C": float(rc1.mean()), "T2 C": float(rc2.mean())}


def bootstrap_width(values: np.ndarray, rng: np.random.Generator, resamples: int = 500) -> float:
    v = values[~np.isnan(values)]
    means = [rng.choice(v, size=v.size, replace=True).mean() for _ in range(resamples)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(hi - lo)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    by_model: dict[str, list[dict]] = defaultdict(list)
    for folder in args.reports_dir:
        for path in sorted(folder.rglob("*-v2.json")):
            data = json.loads(path.read_text())
            if data.get("split") == args.split and data["rows"] and "nodes" in data["rows"][0]:
                by_model[data["model"]].append(data)

    for model, reports in list(by_model.items()):
        seeds = [int(r["seed"]) for r in reports]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"Duplicate seeds for {model}")
        if sorted(seeds) != [13, 42, 2026]:
            print(f"Skipping incomplete model {model} with seeds {seeds}")
            del by_model[model]
    if not by_model:
        raise ValueError("No complete three-seed panel")
    rng = np.random.default_rng(0)
    unit_values: dict[str, dict[tuple[str, int], float]] = defaultdict(dict)
    widths: dict[str, list[float]] = defaultdict(list)
    chance: dict[str, list[float]] = defaultdict(list)
    for model, reports in by_model.items():
        for rep in reports:
            for name, values in per_apk_metrics(rep).items():
                unit_values[name][(model, rep["seed"])] = float(np.nanmean(values))
                widths[name].append(bootstrap_width(values, rng))
            for name, value in chance_levels(rep).items():
                chance[name].append(value)

    # Stability is defined on seed pairs: one unit per (model, pair).
    for model, reports in by_model.items():
        reports = sorted(reports, key=lambda r: r["seed"])
        concepts = reports[0]["concepts"]
        ids = np.arange(len(concepts))
        for a, b in combinations(range(len(reports)), 2):
            pair = [reports[a]["rows"], reports[b]["rows"]]
            t1 = cross_seed_stability(
                [[ids] * len(p) for p in pair],
                [[np.array([r["tier1"]["attributions"][c] for c in concepts]) for r in p] for p in pair],
                [len(concepts)] * len(pair[0]),
                ks=(3,),
            )
            t2 = cross_seed_stability(
                [[np.asarray(r["tier2"]["top_unit_ids"]) for r in p] for p in pair],
                [[np.asarray(r["tier2"]["top_unit_scores"]) for r in p] for p in pair],
                [int(r["tier2"]["n_active_units"]) for r in pair[0]],
                ks=(10,),
            )
            preds = [np.array([r["tier1"]["predicted_class"] for r in p]) for p in pair]
            key = (model, reports[a]["seed"] * 10000 + reports[b]["seed"])
            unit_values["T1 τ-b"][key] = t1["tau_b"]
            unit_values["T1 κ@3"][key] = t1["kappa"][3]
            unit_values["T2 κ@10"][key] = t2["kappa"][10]
            unit_values["Prediction agreement"][key] = float((preds[0] == preds[1]).mean())

    names = list(unit_values)

    def fmt(v: float | None, d: int = 3) -> str:
        return "-" if v is None else f"{v:.{d}f}"

    summary = {}
    for name in names:
        groups = defaultdict(list)
        for (model, _), value in unit_values[name].items():
            groups[model].append(value)
        usable = [np.array(g) for g in groups.values() if len(g) > 1]
        allv = np.concatenate(usable)
        between = sum(g.size * (g.mean() - allv.mean()) ** 2 for g in usable)
        total = ((allv - allv.mean()) ** 2).sum()
        summary[name] = {
            "eta2": float(between / total) if total > 0 else None,
            "F": float(f_oneway(*usable).statistic) if len(usable) > 1 else None,
            "ci95_width": float(np.mean(widths[name])) if widths.get(name) else None,
            "chance": float(np.mean(chance[name])) if chance.get(name) else None,
            "model_means": {m: float(np.mean(v)) for m, v in sorted(groups.items())},
        }

    seed_metrics = [n for n in names if all(isinstance(k[1], int) and k[1] < 10000 for k in unit_values[n])]
    keys = sorted(set.intersection(*(set(unit_values[n]) for n in seed_metrics)))
    corr = {
        a: {b: float(spearmanr([unit_values[a][k] for k in keys], [unit_values[b][k] for k in keys]).statistic)
            for b in seed_metrics}
        for a in seed_metrics
    }

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metric-analysis.json").write_text(
        json.dumps({"models": sorted(by_model), "metrics": summary, "spearman": corr}, indent=2) + "\n"
    )
    models = sorted(by_model)
    lines = [
        "| Metric | η² giữa mô hình | F | CI95 rộng (1 run) | Mức ngẫu nhiên | " + " | ".join(models) + " |",
        "| --- | ---: | ---: | ---: | ---: | " + " | ".join("---:" for _ in models) + " |",
    ]
    for name in names:
        s = summary[name]
        lines.append(
            f"| {name} | {fmt(s['eta2'], 2)} | {fmt(s['F'], 1)} | {fmt(s['ci95_width'])} | {fmt(s['chance'])} | "
            + " | ".join(fmt(s["model_means"].get(m)) for m in models)
            + " |"
        )
    lines += ["", "Spearman giữa metric (đơn vị model × seed):", ""]
    lines.append("| | " + " | ".join(seed_metrics) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in seed_metrics) + " |")
    for a in seed_metrics:
        lines.append(f"| {a} | " + " | ".join(f"{corr[a][b]:+.2f}" for b in seed_metrics) + " |")
    (args.output / "metric-analysis.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
