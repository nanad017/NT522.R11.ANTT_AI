"""Pair recall variants with the matching bounded control on identical APKs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rank_detection import SEEDS, discover, load_run
from android_models.training.residual_fixed import RECALL_VARIANTS


def changes(y, control, candidate):
    gained = candidate & ~control
    lost = control & ~candidate
    malware = y == 1
    return dict(new_tp=int(sum(gained & malware)), lost_tp=int(sum(lost & malware)),
                new_fp=int(sum(gained & ~malware)), removed_fp=int(sum(lost & ~malware)))


def compare(roots, stats):
    paths = discover(roots)
    rows = []
    for model in RECALL_VARIANTS:
        control = "gcn_res64_" + model.split("_")[1]
        for name in (control, model):
            if set(paths.get(name, {})) != set(SEEDS):
                raise ValueError(f"Incomplete seeds for {name}")
        for seed in SEEDS:
            runs = [load_run(paths[name][seed]) for name in (control, model)]
            for split, size in (("validation", 584), ("test", 903)):
                cohort = stats[stats.split == split].sort_values("apk_sha256")
                if (len(cohort) != size or not cohort.apk_sha256.is_unique
                        or not cohort.packed_stub.isin([0, 1]).all()):
                    raise ValueError(f"Invalid cohort for {split}")
                y = cohort.label.to_numpy()
                decisions = []
                for run in runs:
                    data = run["splits"][split]
                    if (not run["threshold_reproduced"] or data["sha"] != cohort.apk_sha256.tolist()
                            or not np.array_equal(data["y"], y) or not np.isfinite(data["score"]).all()):
                        raise ValueError(run["path"])
                    decisions.append(data["score"] >= run["threshold"])
                for flag, group in enumerate(("code", "packed_stub")):
                    mask = cohort.packed_stub.eq(flag).to_numpy()
                    rows.append(dict(model=model, control=control, seed=seed, split=split,
                                     group=group, malware=int(sum(y[mask])), benign=int(sum(y[mask] == 0)),
                                     **changes(y[mask], *(d[mask] for d in decisions))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.roots, pd.read_parquet("results/size-shortcut/graph-stats.parquet")).to_csv(
        args.output, index=False)
