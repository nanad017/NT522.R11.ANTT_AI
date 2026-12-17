"""Compare detection, explanations and recall against B2 without opening test."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from android_models.xai.metrics import stratified_paired_bootstrap_ci
from rank_detection import SEEDS
from rank_xai_v2 import PRIMARY, summarize_tier1, summarize_tier2
from report_fpr_ablation import BASE, resolve


def matched_rates(logits, ids, y, code, cap):
    """Recompute the global cap within each draw and seed, including benign ties."""
    negatives = ids[:, y == 0]
    limit = negatives.shape[1] * cap // 100
    all_rates = []
    for score in logits:
        cutoff = -np.partition(-score[negatives], limit, axis=1)[:, limit]
        # Strictly above the first forbidden score, equivalent to nextafter.
        positive = score[ids] > cutoff[:, None]
        all_rates.append(np.stack([positive[:, mask].mean(axis=1) for mask in
                                   (y == 1, y == 0, (y == 1) & code, (y == 0) & code)], axis=1))
    return np.mean(all_rates, axis=0)


def resample(y, code, draws=2000):
    rng = np.random.default_rng(42)
    ids = np.tile(np.arange(len(y)), (draws + 1, 1))
    for label in (0, 1):
        for flag in (False, True):
            mask = (y == label) & (code == flag)
            ids[1:, mask] = rng.choice(np.flatnonzero(mask), (draws, mask.sum()))
    return ids


def xai_result(new, ref, labels):
    delta = new - ref
    low, high = stratified_paired_bootstrap_ci(delta, labels)
    return dict(value=new.mean(), reference=ref.mean(), delta=delta.mean(), low=low, high=high,
                evidence="loss" if high < 0 else "gain" if low > 0 else "uncertain")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kaggle", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    stats = pd.read_parquet("results/size-shortcut/graph-stats.parquet",
                            filters=[("split", "=", "validation")]).sort_values("apk_sha256")
    y = stats.label.to_numpy()
    code = stats.packed_stub.eq(0).to_numpy()
    if len(y) != 584 or sum(y[code]) != 21 or not stats.apk_sha256.is_unique:
        raise ValueError("Wrong validation cohort")
    ids = resample(y, code)
    panel = pd.read_csv(args.out / "summary.csv").set_index("model")
    xai, rates = [], []
    reference = {}
    for model in [BASE, *panel.index.drop(BASE)]:
        root = resolve(args.kaggle, model)
        scores, reports = [], []
        for seed in SEEDS:
            file = root / model / f"seed_{seed}/metrics/predictions.parquet"
            frame = pd.read_parquet(file, filters=[("split", "=", "validation")]).sort_values("apk_sha256")
            rep = json.loads((root / "xai_v2" / f"{model}-{seed}-validation-v2.json").read_text())
            if (frame.apk_sha256.tolist() != stats.apk_sha256.tolist() or
                    [r["apk_sha256"] for r in rep["rows"]] != stats.apk_sha256.tolist() or
                    not np.array_equal(frame.label, y) or not np.isfinite(frame.logit).all()):
                raise ValueError(file)
            scores.append(frame.logit.to_numpy(float))
            reports.append(rep)
        _, first = summarize_tier1(reports)
        _, second = summarize_tier2(reports)
        _, intrinsic = summarize_tier2(reports, key="tier2_intrinsic")
        values = {**first, **second, **{"intrinsic_" + k: v for k, v in intrinsic.items()}}
        for metric in PRIMARY:
            np.testing.assert_allclose(values[metric].mean(), panel.loc[model, metric], atol=1e-10)
        if model == BASE:
            reference = values
        else:
            for group, mask in (("all", np.ones(len(y), bool)), ("code", code)):
                for metric, vec in values.items():
                    xai.append(dict(model=model, group=group, metric=metric,
                                    **xai_result(vec[mask], reference[metric][mask], y[mask])))
        for cap in (1, 3, 5):
            observed = matched_rates(scores, ids, y, code, cap)
            if model == BASE:
                reference[cap] = observed
                continue
            for col, metric in enumerate(("tpr", "fpr", "code_tpr", "code_fpr")):
                delta = observed[:, col] - reference[cap][:, col]
                lo, hi = np.quantile(delta[1:], [.025, .975])
                rates.append(dict(model=model, cap=cap, metric=metric, value=observed[0, col],
                                  reference=reference[cap][0, col], delta=delta[0], low=lo, high=hi))
    pd.DataFrame(xai).to_csv(args.out / "paired-xai-vs-b2.csv", index=False)
    pd.DataFrame(rates).to_csv(args.out / "paired-rates-vs-b2.csv", index=False)


if __name__ == "__main__":
    main()
