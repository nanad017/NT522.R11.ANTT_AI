"""Report empirical TPR under fixed FPR caps. Test-only diagnostic, never export thresholds."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from rank_detection import SEEDS, discover, load_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    graph = pd.read_parquet("results/size-shortcut/graph-stats.parquet").set_index("apk_sha256")
    runs = discover(args.roots)
    ref = load_run(runs["gcn"][13])["splits"]["test"]
    strata = graph.loc[ref["sha"]]
    if not np.array_equal(strata.label, ref["y"]) or not strata.packed_stub.isin([0, 1]).all():
        raise ValueError("Graph cohort mismatch")
    packed = strata.packed_stub.to_numpy(dtype=bool)
    groups = {"all": np.ones(len(packed), dtype=bool), "code": ~packed, "packed_stub": packed}
    rows = []
    for model, paths in sorted(runs.items()):
        if tuple(sorted(paths)) != SEEDS:
            raise ValueError(f"Incomplete seeds for {model}")
        for seed in SEEDS:
            data = load_run(paths[seed])["splits"]["test"]
            if data["sha"] != ref["sha"] or not np.array_equal(data["y"], ref["y"]):
                raise ValueError(f"Test cohort mismatch for {model} seed {seed}")
            for group, mask in groups.items():
                fpr, tpr, _ = roc_curve(data["y"][mask], data["score"][mask], drop_intermediate=False)
                rows.append(dict(model=model, seed=seed, group=group, **{
                    f"tpr_at_{cap}pct": tpr[fpr <= cap / 100].max() for cap in (1, 3, 5)
                }))
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
