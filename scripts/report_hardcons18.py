"""Validation-only report for Round 18 (hardcons-18):
- Direction 2: gin_mean (consistent - double, consistent - baseline) vs sum-GIN
- Direction 3: lighter node_weight (0.01, 0.02) on GAT & GraphSAGE vs backbone & 0.05
- Direction 4: lighter node_weight (0.01, 0.02) on B2 (CoRe-GCN) with/without hard ranking vs B2, GCN & 0.05
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from android_models.training.hardcons_fixed import SPECS
from android_models.training.late_b2 import WEIGHTS
from audit_hardcons18 import collected as hc18_collected
from audit_transfer import baseline as transfer_baseline
from audit_transfer import collected as transfer_collected
from rank_detection import SEEDS
from report_fpr_ablation import resolve as fpr_resolve
from report_node_validation import compare
from report_transfer import paired

CONTRASTS = [
    # Direction 2: GIN with mean aggregation
    ("hc18_gin_mean_double", "hc18_gin_mean"),
    ("hc18_gin_mean_consistent", "hc18_gin_mean"),
    ("hc18_gin_mean_consistent", "hc18_gin_mean_double"),
    # Direction 3: GAT & GraphSAGE lighter node consistency
    ("hc18_gat_consistent_w001", "gat"),
    ("hc18_gat_consistent_w002", "gat"),
    ("hc18_gat_consistent_w001", "transfer_gat_double"),
    ("hc18_gat_consistent_w002", "transfer_gat_double"),
    ("hc18_gat_consistent_w001", "transfer_gat_consistent"),
    ("hc18_gat_consistent_w002", "transfer_gat_consistent"),
    ("hc18_graphsage_consistent_w001", "graphsage"),
    ("hc18_graphsage_consistent_w002", "graphsage"),
    ("hc18_graphsage_consistent_w001", "transfer_graphsage_double"),
    ("hc18_graphsage_consistent_w002", "transfer_graphsage_double"),
    ("hc18_graphsage_consistent_w001", "transfer_graphsage_consistent"),
    ("hc18_graphsage_consistent_w002", "transfer_graphsage_consistent"),
    # Direction 4: B2 (CoRe-GCN) lighter node consistency with & without hard ranking
    ("hc18_b2_consistent_w001", "gcn_res64_s02"),
    ("hc18_b2_consistent_w002", "gcn_res64_s02"),
    ("hc18_b2_consistent_w001", "gcn_node_control"),
    ("hc18_b2_consistent_w002", "gcn_node_control"),
    ("hc18_b2_consistent_w001", "gcn_node_consistency"),
    ("hc18_b2_consistent_w002", "gcn_node_consistency"),
    ("hc18_b2_hard_consistent_w001", "gcn_res64_s02"),
    ("hc18_b2_hard_consistent_w002", "gcn_res64_s02"),
    ("hc18_b2_hard_consistent_w001", "gcn_fpr_hard_double"),
    ("hc18_b2_hard_consistent_w002", "gcn_fpr_hard_double"),
    ("hc18_b2_hard_consistent_w001", "gcn_fpr_hard_consistent"),
    ("hc18_b2_hard_consistent_w002", "gcn_fpr_hard_consistent"),
    ("hc18_b2_consistent_w001", "gcn"),
    ("hc18_b2_consistent_w002", "gcn"),
    ("hc18_b2_hard_consistent_w001", "gcn"),
    ("hc18_b2_hard_consistent_w002", "gcn"),
]

REF_MODELS = [
    "gcn", "gat", "graphsage",
    "transfer_gat_double", "transfer_gat_consistent",
    "transfer_graphsage_double", "transfer_graphsage_consistent",
    "gcn_res64_s02", "gcn_node_control", "gcn_node_consistency",
    "gcn_fpr_hard_double", "gcn_fpr_hard_consistent",
]


def resolve_root(k: Path, model: str, seed: int) -> Path:
    if model in SPECS or model in WEIGHTS:
        return hc18_collected(k, model, seed)
    if model in ("gcn", "gat", "graphsage"):
        return transfer_baseline(k, model, seed)
    if model.startswith("transfer_"):
        return transfer_collected(k, model, seed)
    return fpr_resolve(k, model)


def link_view(k: Path, models: list[str], view: Path) -> None:
    (view / "xai_v2").mkdir(parents=True, exist_ok=True)
    for model in models:
        for seed in SEEDS:
            source = resolve_root(k, model, seed)
            run = view / model / f"seed_{seed}"
            run.parent.mkdir(parents=True, exist_ok=True)
            run.symlink_to(source / model / f"seed_{seed}", target_is_directory=True)
            report = f"{model}-{seed}-validation-v2.json"
            (view / "xai_v2" / report).symlink_to(source / "xai_v2" / report)


def main() -> None:
    k = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("archive/results/hardcons-18")
    out.mkdir(parents=True, exist_ok=True)
    models = [*REF_MODELS, *SPECS.keys()]
    with tempfile.TemporaryDirectory() as tmp:
        view = Path(tmp)
        link_view(k, models, view)
        subprocess.run(
            [
                sys.executable, "scripts/rank_xai_v2.py", "--split", "validation",
                "--reports-dir", str(view / "xai_v2"), "--predictions-roots", str(view),
                "--pair", *(f"{m}={r}" for m, r in CONTRASTS), "--output", str(out),
            ],
            check=True,
        )
        board = json.loads((out / "leaderboard_v2.json").read_text())
        if board["apks"] != 584 or {e["model"] for e in board["models"] if e["complete"]} != set(models):
            raise ValueError("Incomplete validation panel")
        compare({m: view for m in models}, out, CONTRASTS)
        paired(view, models, CONTRASTS, out)
    summary = pd.DataFrame(
        [dict(model=e["model"], pr_auc=e["pr_auc"], pr_auc_seed_sd=e["pr_auc_seed_sd"], **e["primary"])
         for e in board["models"]]
    ).set_index("model")
    rates = pd.read_csv(out / "validation-rates.csv")
    for group in ("all", "code"):
        part = rates[rates.group == group].groupby(["model", "budget"])[["tpr", "fpr"]].mean().unstack()
        part.columns = [f"{group}_{m}_{b}" for m, b in part.columns]
        summary = summary.join(part)
    summary.reset_index().to_csv(out / "summary.csv", index=False)
    print(f"HC18_PANEL {len(models)} {len(CONTRASTS)}")


if __name__ == "__main__":
    main()
