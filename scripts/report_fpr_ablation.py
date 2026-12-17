"""Validation only. Compare B2 sampling × views and the previous scale × sqrt ablation."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from android_models.training.residual_fixed import FPR_VARIANTS
from rank_detection import SEEDS, paired_pr_auc_bootstrap
from report_detection_rates import counts
from report_node_validation import BASE, CONTROL, NEW, compare
from report_tpr_budget import recall_threshold

B3 = "gcn_res64_s035"
SQ2, SQ3 = "gcn_s02_sqrt", "gcn_s035_sqrt"
VIEWS = ("single", "double", "consistent")
BASIC = (BASE, CONTROL, NEW)
GRID = (BASIC, *(tuple(f"gcn_fpr_{mode}_{v}" for v in VIEWS) for mode in ("random", "hard")))
SQRT = ((BASE, B3), (SQ2, SQ3))


def contrasts(grid):
    """Adjacent changes along each axis, plus joint treatment versus baseline."""
    pairs = []
    for axis in (grid, list(zip(*grid))):
        for line in axis:
            pairs.extend(zip(line[1:], line[:-1]))
    pairs.extend((name, grid[0][0]) for line in grid for name in line if name != grid[0][0])
    return list(dict.fromkeys(pairs))


def resolve(k, model):
    if model in FPR_VARIANTS:
        stage, prefix = "fpr-17", "fpr17"
    elif model in (CONTROL, NEW):
        stage, prefix = "node-17", "node17"
    elif model in (BASE, B3):
        stage, prefix = "bounded-16", "bounded"
    else:
        stage, prefix = "recall-16", "recall"
    exact = (k / stage / f"{model}.accepted").read_text().strip()
    folder = k / "xai-v2-collected" / f"{prefix}-{model}" / ("v" + exact.split("/")[-1])
    if json.loads((folder / ".collected.json").read_text())["ref"] != exact:
        raise ValueError(f"Wrong version for {model}")
    return folder / "apkdetect"


def logit_rates(k, roots, output):
    stats = pd.read_parquet("results/size-shortcut/graph-stats.parquet",
                            filters=[("split", "=", "validation")]).sort_values("apk_sha256")
    y = stats.label.to_numpy()
    rows, scores = [], {}
    for name, root in {**roots, "gcn": None}.items():
        scores[name] = []
        for seed in SEEDS:
            if name == "gcn":
                root = k / "xai-v2-collected" / f"fixed-gnn-s{seed}/v1/apkdetect"
            frame = pd.read_parquet(root / name / f"seed_{seed}/metrics/predictions.parquet",
                                    filters=[("split", "=", "validation")]).sort_values("apk_sha256")
            if frame.apk_sha256.tolist() != stats.apk_sha256.tolist() or not np.array_equal(y, frame.label):
                raise ValueError(f"Validation differs for {name}")
            scores[name].append(frame.probability.to_numpy(float))
            raw = frame.logit.to_numpy(float)
            if not np.isfinite(raw).all():
                raise ValueError(name)
            for cap in (1, 3, 5):
                threshold = recall_threshold(dict(score=raw, y=y), cap)
                for group, mask in (("all", np.ones(len(y), bool)), ("code", stats.packed_stub.eq(0).to_numpy()),
                                    ("packed_stub", stats.packed_stub.eq(1).to_numpy())):
                    rows.append(dict(model=name, seed=seed, group=group, cap=cap, threshold=threshold,
                                     **counts(y[mask], raw[mask] >= threshold)))
    pd.DataFrame(rows).to_csv(output / "validation-logit-rates.csv", index=False)
    pd.DataFrame([dict(model=m, reference="gcn", **paired_pr_auc_bootstrap(scores[m], scores["gcn"], y, 2000, 42))
                  for m in roots]).to_csv(output / "pr-auc-vs-gcn.csv", index=False)


def interactions(table, grid):
    effects = []
    for i in range(1, len(grid)):
        for j in range(1, len(grid[0])):
            a, b = grid[i-1][j-1:j+1]
            c, d = grid[i][j-1:j+1]
            delta = (table.loc[d] - table.loc[c]) - (table.loc[b] - table.loc[a])
            effects.append(dict(a=a, b=b, c=c, d=d, **delta.to_dict()))
    return pd.DataFrame(effects)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kaggle", type=Path)
    parser.add_argument("--sqrt-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    grids = [SQRT] if args.sqrt_only else [GRID, SQRT]
    roots = {m: resolve(args.kaggle, m) for grid in grids for line in grid for m in line}
    pairs = [p for grid in grids for p in contrasts(grid)]
    subprocess.run([sys.executable, "scripts/rank_xai_v2.py", "--split", "validation",
                    "--reports-dir", *(r / "xai_v2" for r in roots.values()), "--predictions-roots", *roots.values(),
                    "--pair", *(f"{m}={r}" for m, r in pairs), "--output", out], check=True)
    board = json.loads((out / "leaderboard_v2.json").read_text())
    if board["apks"] != 584 or {e["model"] for e in board["models"] if e["complete"]} != set(roots):
        raise ValueError("Incomplete validation panel")
    compare(roots, out, pairs)
    logit_rates(args.kaggle, roots, out)
    metrics = pd.DataFrame([dict(model=e["model"], pr_auc=e["pr_auc"], **e["primary"])
                            for e in board["models"]]).set_index("model")
    rates = pd.read_csv(out / "validation-rates.csv")
    for group in ("code", "all"):
        part = rates[rates.group == group].groupby(["model", "budget"])[["tpr", "fpr"]].mean().unstack()
        part.columns = [f"{group}_{m}_{b}" for m, b in part.columns]
        metrics = metrics.join(part)
    if metrics.isna().any().any():
        raise ValueError("Missing metrics")
    metrics.to_csv(out / "summary.csv")
    pd.concat([interactions(metrics, grid) for grid in grids]).to_csv(out / "interactions.csv", index=False)
    print("VALIDATION_PANEL", len(metrics), len(pairs), flush=True)


if __name__ == "__main__":
    main()
