"""Paired validation-only checks for the B2 node dropout ablation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rank_detection import SEEDS, paired_pr_auc_bootstrap
from rank_xai_v2 import summarize_tier2
from report_detection_rates import counts
from report_tpr_budget import recall_threshold

BASE = "gcn_res64_s02"
CONTROL = "gcn_node_control"
NEW = "gcn_node_consistency"


def concentration(scores):
    """Absolute share of the first ten among recorded nodes, not full graph mass."""
    a = np.abs(np.asarray(scores, dtype=float))
    if not np.isfinite(a).all() or len(a) < 10:
        raise ValueError("Invalid top node scores")
    return a[:10].sum() / a.sum() if a.sum() else 0.0


def compare(roots, out, pairs=((NEW, CONTROL), (NEW, BASE), (CONTROL, BASE))):
    stats = pd.read_parquet("results/size-shortcut/graph-stats.parquet",
                            filters=[("split", "=", "validation")]).sort_values("apk_sha256")
    if len(stats) != 584 or not stats.apk_sha256.is_unique or not stats.packed_stub.isin([0, 1]).all():
        raise ValueError("Invalid validation metadata")
    y = stats.label.to_numpy()
    scores, rates, diagnostics = {}, [], []
    for model, root in roots.items():
        scores[model] = []
        reports = []
        for seed in SEEDS:
            path = root / model / f"seed_{seed}" / "metrics/predictions.parquet"
            frame = pd.read_parquet(path, filters=[("split", "=", "validation")]).sort_values("apk_sha256")
            if frame.apk_sha256.tolist() != stats.apk_sha256.tolist() or not np.array_equal(y, frame.label):
                raise ValueError(path)
            p = frame.probability.to_numpy(dtype=float)
            if not np.isfinite(p).all():
                raise ValueError(path)
            scores[model].append(p)
            threshold, = frame.threshold.unique()
            for cap in (0, 1, 3, 5):
                cutoff = recall_threshold(dict(score=p, y=y), cap) if cap else threshold
                for name, mask in (("all", np.ones(len(y), bool)), ("code", stats.packed_stub.eq(0).to_numpy()),
                                   ("packed_stub", stats.packed_stub.eq(1).to_numpy())):
                    rates.append(dict(model=model, seed=seed, group=name, budget=cap or "max-F1",
                                      threshold=cutoff, **counts(y[mask], p[mask] >= cutoff)))
            rep = json.loads((root / "xai_v2" / f"{model}-{seed}-validation-v2.json").read_text())
            if [r["apk_sha256"] for r in rep["rows"]] != stats.apk_sha256.tolist():
                raise ValueError("Unaligned XAI rows")
            reports.append(rep)
        for key in ("tier2", "tier2_intrinsic"):
            if not all(key in r for rep in reports for r in rep["rows"]):
                continue  # common GNNs have no intrinsic node scores
            for group, minimum in (("all", 0), ("large", 10000)):
                subset = [dict(rows=[r for r in rep["rows"] if r["nodes"] > minimum]) for rep in reports]
                tier, _ = summarize_tier2(subset, key=key)
                recorded = [r[key]["top_unit_scores"] for rep in subset for r in rep["rows"]]
                diagnostics.append(dict(model=model, method=key, group=group, n=len(subset[0]["rows"]),
                                        delta_c=tier["delta_c"], kappa10=tier["kappa"][10],
                                        coverage=tier["coverage"], tie_rate=np.mean([s[9] == s[10] for s in recorded]),
                                        top10_recorded_share=np.mean([concentration(s) for s in recorded])))
    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rates).to_csv(out / "validation-rates.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(out / "node-diagnostics.csv", index=False)
    comparisons = []
    for model, ref in pairs:
        if model in scores and ref in scores:
            comparisons.append(dict(model=model, reference=ref,
                                    **paired_pr_auc_bootstrap(scores[model], scores[ref], y, 2000, 42)))
    if comparisons:
        pd.DataFrame(comparisons).to_csv(out / "paired-pr-auc.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("consistency", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    compare({BASE: args.baseline, CONTROL: args.control, NEW: args.consistency}, args.out)
