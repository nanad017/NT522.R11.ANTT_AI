"""Audit probability saturation at validation-selected FPR caps on frozen GNN scores."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rank_detection import SEEDS
from report_detection_rates import counts
from report_tpr_budget import model_dirs, recall_threshold


def replay(frame, cap):
    val = frame[frame.split.eq("validation")]
    test = frame[frame.split.eq("test")]
    scores = val.logit.to_numpy(float)
    y = val.label.to_numpy()
    cutoff = recall_threshold(dict(score=scores, y=y), cap)
    prob_cut = recall_threshold(dict(score=val.probability.to_numpy(float), y=y), cap)
    if not np.isfinite(frame.logit).all() or not np.isfinite(frame.probability).all():
        raise ValueError("Invalid scores")
    return dict(logit_cut=cutoff, probability_cut=prob_cut,
                saturated_benign=int(((y == 0) & (val.probability.to_numpy() == 1)).sum()),
                val_fp=int(((scores >= cutoff) & (y == 0)).sum()),
                changed=int(((test.logit >= cutoff) != (test.probability >= prob_cut)).sum()),
                **counts(test.label.to_numpy(), test.logit.to_numpy() >= cutoff))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("research_kaggle", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.model_dir = None
    stats = pd.read_parquet("results/size-shortcut/graph-stats.parquet")
    keys = ["apk_sha256", "split", "label"]
    expected = stats.loc[stats.split.isin(["validation", "test"]), keys].sort_values(keys).reset_index(drop=True)
    rows = []
    for seed in SEEDS:
        for model in model_dirs(args, seed):
            frame = pd.read_parquet(model / f"seed_{seed}/metrics/predictions.parquet",
                                    filters=[("split", "in", ["validation", "test"])])
            pd.testing.assert_frame_equal(frame[keys].sort_values(keys).reset_index(drop=True), expected,
                                          check_dtype=False)
            for cap in (1, 3, 5):
                rows.append(dict(model=model.name, seed=seed, cap=cap, **replay(frame, cap)))
    pd.DataFrame(rows).to_csv(args.output, index=False)
