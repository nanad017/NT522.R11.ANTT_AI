"""Independent ranks against a fixed panel, with separate historical XAI sensitivity."""
from pathlib import Path
import argparse
import json

import pandas as pd

from android_models.training.evidence_fixed import VARIANTS

GNN = ("gcn", "gat", "gin", "gine", "graphsage", "gsat_gine_sc", "dual_channel_gine")
ML = ("linear_svm", "random_forest", "xgboost")
HISTORY = ("concept_gine", "concept_gine_pg")
XAI = ("t1_delta_c", "t2_delta_c", "t1_kappa3", "t2_kappa10")
COST = ("latency_ms_p95", "peak_rss_mib")


def read_table(path):
    rows = json.loads(path.read_text())["models"]
    if any(not r["complete"] or sorted(r["seeds"]) != [13, 42, 2026] for r in rows):
        raise ValueError(f"Incomplete seed panel in {path}")
    return {r["model"]: r for r in rows}


def costs(path):
    data = pd.read_csv(path / "detector-cost-per-seed.csv")
    if any(sorted(group.seed) != [13, 42, 2026] for _, group in data.groupby("model")):
        raise ValueError(f"Incomplete cost panel in {path}")
    return data.groupby("model")[list(COST)].mean().to_dict("index")


def rank(value, baseline, lower=False):
    # Conservative boundary: the candidate must strictly pass the existing cutoff.
    return 1 + sum((v <= value if lower else v >= value) for v in baseline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    root = args.results / "evidence-16"
    det = read_table(root / "detection.json")
    xai = read_table(root / "leaderboard_v2.json")
    history = read_table(args.results / "xai-gnn/leaderboard_v2.json")
    for model in GNN:
        if history[model]["primary"] != xai[model]["primary"]:
            raise ValueError(f"Historical XAI panel changed for {model}")
    current = costs(root / "cost")
    old = costs(args.results / "detector-cost")
    reference = {**old, **current}
    rows = []
    for model in VARIANTS:
        row = {"model": model, "pr_auc": det[model]["pr_auc"]}
        row["pr_auc_rank"] = rank(row["pr_auc"], [det[m]["pr_auc"] for m in GNN + ML])
        for key in XAI:
            row[key] = xai[model]["primary"][key]
            baseline = [xai[m]["primary"][key] for m in GNN]
            row[key + "_rank"] = rank(row[key], baseline)
            row[key + "_rank_including_concepts"] = rank(
                row[key], baseline + [history[m]["primary"][key] for m in HISTORY])
            row[key + "_vs_gcn"] = row[key] - xai["gcn"]["primary"][key]
        for key in COST:
            row[key] = current[model][key]
            row[key + "_rank"] = rank(row[key], [reference[m][key] for m in GNN + ML], lower=True)
            row[key + "_vs_gcn"] = row[key] - current["gcn"][key]
        row["meets_rank_targets"] = (row["pr_auc_rank"] <= 3 and all(row[k + "_rank"] <= 3 for k in XAI)
                                     and all(row[k + "_rank"] <= 4 for k in COST))
        rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.isna().any().any():
        raise ValueError("Missing metric")
    frame.to_csv(root / "independent-ranks.csv", index=False)


if __name__ == "__main__":
    main()
