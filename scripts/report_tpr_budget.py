"""Replay validation-only false-positive budgets on saved predictions without changing the detector."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rank_detection import SEEDS, load_run
from report_detection_rates import counts


def recall_threshold(validation, percent):
    # Exclude the first disallowed benign score, including all ties at its value.
    # This is the lowest float64 cutoff satisfying the empirical validation cap.
    benign = np.sort(validation["score"][validation["y"] == 0])[::-1]
    return np.nextafter(benign[len(benign) * percent // 100], np.inf)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    graph = pd.read_parquet("results/size-shortcut/graph-stats.parquet").sort_values("apk_sha256")
    rows = []
    for seed in SEEDS:
        run = load_run(args.model_dir / f"seed_{seed}/metrics/predictions.parquet")
        if not run["threshold_reproduced"]:
            raise ValueError(f"Frozen threshold mismatch for seed {seed}")
        val = run["splits"]["validation"]
        rules = {"max_f1": run["threshold"]}
        for cap in (1, 3, 5, 10):
            rules[f"val_{cap}pct"] = recall_threshold(val, cap)
        for split, size in (("validation", 584), ("test", 903)):
            data = run["splits"][split]
            stats = graph[graph.split == split]
            if (len(stats) != size or stats.apk_sha256.tolist() != data["sha"]
                    or not np.array_equal(stats.label, data["y"]) or not np.isfinite(data["score"]).all()
                    or not stats.packed_stub.isin([0, 1]).all()):
                raise ValueError(f"Invalid cohort for {seed} {split}")
            packed = stats.packed_stub.to_numpy(dtype=bool)
            for rule, threshold in rules.items():
                positive = data["score"] >= threshold
                for group, mask in (("all", np.ones(size, bool)), ("code", ~packed), ("packed_stub", packed)):
                    rows.append(dict(model=args.model_dir.name, seed=seed, rule=rule, threshold=threshold,
                                     split=split, group=group, **counts(data["y"][mask], positive[mask])))
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
