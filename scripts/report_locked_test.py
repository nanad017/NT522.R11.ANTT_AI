"""Verify the one locked candidate and report held-out effects using frozen validation thresholds."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from audit_bounded_rescore import audit, digest
from rank_detection import SEEDS
from rank_xai_v2 import PRIMARY, summarize_tier1, summarize_tier2
from report_balanced_validation import xai_result
from report_detection_rates import counts
from report_fpr_ablation import BASE, resolve
from report_tpr_budget import recall_threshold
from stage_locked_test import MODEL


def evaluate(k, candidate, out):
    lock = json.loads((out / "lock.json").read_text())
    provenance = json.loads((candidate / "provenance.json").read_text())
    original = resolve(k, MODEL)
    assert all(provenance[key] == value for key, value in lock.items())
    assert (
        provenance["code_overlay_sha256"]
        == json.loads((original / "provenance.json").read_text())["code_overlay_sha256"]
    )
    for key, sha in lock["saved_hashes"].items():
        assert digest(original / key) == sha
        if "checkpoints" in key:
            assert digest(candidate / key) == sha
    stats = pd.read_parquet(
        "results/size-shortcut/graph-stats.parquet", filters=[("split", "=", "test")]
    ).sort_values("apk_sha256")
    y = stats.label.to_numpy()
    code = stats.packed_stub.eq(0).to_numpy()
    assert len(y) == 903 and y.sum() == 416 and y[code].sum() == 209
    groups = {"all": np.ones(len(y), bool), "code": code, "packed_stub": ~code}
    checks, rates, effects = [], [], []
    values = {}
    for model, root in [(BASE, resolve(k, BASE)), (MODEL, candidate)]:
        reports = []
        decisions = {}
        for seed in SEEDS:
            rel = Path(model) / f"seed_{seed}" / "metrics/predictions.parquet"
            frame = pd.read_parquet(root / rel)
            val = frame.query("split == 'validation'")
            test = frame.query("split == 'test'").sort_values("apk_sha256")
            assert test.apk_sha256.tolist() == stats.apk_sha256.tolist() and np.array_equal(
                y, test.label
            )
            (threshold,) = frame.threshold.unique()
            caps = {
                str(cap): float(
                    recall_threshold(
                        {"score": val.logit.to_numpy(), "y": val.label.to_numpy()}, cap
                    )
                )
                for cap in (1, 3, 5)
            }
            if model == MODEL:
                pd.testing.assert_frame_equal(
                    frame[frame.split != "test"].reset_index(drop=True),
                    pd.read_parquet(original / rel).reset_index(drop=True),
                    check_exact=True,
                )
                assert lock["thresholds"][str(seed)] == {
                    "max_f1_probability": threshold,
                    "logit_caps": caps,
                }
                checks.append(audit(root, root, seed, 16, model, final_test=True))
            report = json.loads((root / "xai_v2" / f"{model}-{seed}-test-v2.json").read_text())
            assert [r["apk_sha256"] for r in report["rows"]] == stats.apk_sha256.tolist()
            reports.append(report)
            for rule, cutoff in {"max-F1": threshold, **caps}.items():
                positive = (
                    test.probability if rule == "max-F1" else test.logit
                ).to_numpy() >= cutoff
                decisions.setdefault(rule, []).append(positive)
                for group, mask in groups.items():
                    rates.append(
                        dict(
                            model=model,
                            seed=seed,
                            rule=rule,
                            threshold=cutoff,
                            group=group,
                            **counts(y[mask], positive[mask]),
                        )
                    )
        _, one = summarize_tier1(reports)
        _, two = summarize_tier2(reports)
        values[model] = {
            **one,
            **two,
            **{rule: np.mean(vec, axis=0) for rule, vec in decisions.items()},
        }
    for group, mask in groups.items():
        for key in [*PRIMARY, *decisions]:
            for metric, sub in (
                [(key, mask)]
                if key in PRIMARY
                else [(key + "_tpr", mask & (y == 1)), (key + "_fpr", mask & (y == 0))]
            ):
                effects.append(
                    dict(
                        group=group,
                        metric=metric,
                        n=sub.sum(),
                        **xai_result(values[MODEL][key][sub], values[BASE][key][sub], y[sub]),
                    )
                )
    pd.DataFrame(checks).to_csv(out / "audit.csv", index=False)
    pd.DataFrame(rates).to_csv(out / "frozen-rates.csv", index=False)
    pd.DataFrame(effects).drop(columns="evidence").to_csv(out / "paired-vs-b2.csv", index=False)


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
