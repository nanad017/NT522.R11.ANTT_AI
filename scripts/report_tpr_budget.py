"""Replay validation-only false-positive budgets on saved predictions without changing the detector."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from android_models.metrics import choose_threshold
from rank_detection import SEEDS, load_run
from report_detection_rates import counts


def recall_threshold(validation, percent):
    # Exclude the first disallowed benign score, including all ties at its value.
    # This is the lowest float64 cutoff satisfying the empirical validation cap.
    benign = np.sort(validation["score"][validation["y"] == 0])[::-1]
    return np.nextafter(benign[len(benign) * percent // 100], np.inf)


def model_dirs(args, seed):
    if args.model_dir:
        yield args.model_dir
        return
    if args.research_kaggle:
        import json
        from android_models.training.residual_fixed import BOUNDED_VARIANTS, RECALL_VARIANTS

        k = args.research_kaggle
        for family, variants in (("bounded", BOUNDED_VARIANTS), ("recall", RECALL_VARIANTS)):
            for model in variants:
                ref = (k / f"{family}-16" / f"{model}.accepted").read_text().strip()
                folder = k / "xai-v2-collected" / f"{family}-{model}" / ("v" + ref.split("/")[-1])
                if json.loads((folder / ".collected.json").read_text())["ref"] != ref:
                    raise ValueError(f"Wrong version for {model}")
                yield folder / "apkdetect" / model
        return
    k = args.baseline_kaggle
    collected = k / "xai-v2-collected"
    for model in ("linear_svm", "random_forest"):
        yield k.parent / "experiments" / model
    yield collected / f"xgb-fixed-s{seed}/v1/apkdetect/xgboost"
    for model in ("gcn", "gat", "gin", "gine"):
        yield collected / f"fixed-gnn-s{seed}/v1/apkdetect" / model
    for name, model in (("graphsage-fixed", "graphsage"), ("gsat-sc-fixed", "gsat_gine_sc"),
                        ("dual-fixed", "dual_channel_gine")):
        yield collected / name / "v1/apkdetect" / model


def alternative_rules(val, packed):
    scores = val["score"]
    labels = val["y"]
    thresholds = np.unique(np.r_[0., scores, 1.])
    positive = scores[:, None] >= thresholds
    tp = positive[labels == 1].sum(axis=0)
    f2 = 5 * tp / (4 * labels.sum() + positive.sum(axis=0))
    best = thresholds[f2.argmax()]
    split_f1 = tuple(choose_threshold(labels[m], scores[m])["threshold"] for m in (~packed, packed))
    return {"max_f2": (best, best), "group_max_f1": split_f1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("model_dir", type=Path, nargs="?")
    source.add_argument("--baseline-kaggle", type=Path, help="ORICO Kaggle root for the 10 locked baselines")
    source.add_argument("--research-kaggle", type=Path, help="ORICO root for six bounded + ten recall GNNs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alternatives", action="store_true", help="Compare max-F2 and stratum-specific max-F1")
    args = parser.parse_args()
    graph = pd.read_parquet("results/size-shortcut/graph-stats.parquet").sort_values("apk_sha256")
    rows = []
    for seed in SEEDS:
        for model_dir in model_dirs(args, seed):
            run = load_run(model_dir / f"seed_{seed}/metrics/predictions.parquet")
            if not run["threshold_reproduced"]:
                raise ValueError(f"Frozen threshold mismatch for seed {seed}")
            val = run["splits"]["validation"]
            if args.alternatives:
                val_packed = graph.loc[graph.split == "validation", "packed_stub"].to_numpy(dtype=bool)
                rules = alternative_rules(val, val_packed)
            else:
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
                    if args.alternatives:
                        code_cut, packed_cut = threshold
                        fields = dict(threshold_code=code_cut, threshold_packed=packed_cut)
                        cutoff = np.where(packed, packed_cut, code_cut)
                    else:
                        fields = dict(threshold=threshold)
                        cutoff = threshold
                    positive = data["score"] >= cutoff
                    for group, mask in (("all", np.ones(size, bool)), ("code", ~packed), ("packed_stub", packed)):
                        rows.append(dict(model=model_dir.name, seed=seed, rule=rule, **fields,
                                         split=split, group=group, **counts(data["y"][mask], positive[mask])))
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
