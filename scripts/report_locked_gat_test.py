"""Verify locked GAT Hard Consistent test run and compare paired against GAT, B2, and GCN."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from audit_bounded_rescore import audit, digest
from audit_transfer import baseline, collected
from sklearn.metrics import average_precision_score
from rank_detection import SEEDS, paired_pr_auc_bootstrap
from rank_xai_v2 import PRIMARY, summarize_tier1, summarize_tier2
from report_balanced_validation import xai_result
from report_detection_rates import counts
from report_fpr_ablation import BASE, resolve
from report_tpr_budget import recall_threshold
from stage_locked_gat_test import MODEL


def evaluate(k: Path, candidate: Path, out: Path) -> None:
    lock = json.loads((out / "lock.json").read_text())
    provenance = json.loads((candidate / "provenance.json").read_text())
    assert all(provenance[key] == value for key, value in lock.items())
    for seed in SEEDS:
        orig = collected(k, MODEL, seed)
        assert (
            provenance["code_overlay_sha256"]
            == json.loads((orig / "provenance.json").read_text())["code_overlay_sha256"]
        )
        for key in (
            f"{MODEL}/seed_{seed}/metrics/predictions.parquet",
            f"{MODEL}/seed_{seed}/checkpoints/checkpoint.json",
            f"{MODEL}/seed_{seed}/checkpoints/checkpoint.safetensors",
        ):
            assert digest(orig / key) == lock["saved_hashes"][key]
            if "checkpoints" in key:
                assert digest(candidate / key) == lock["saved_hashes"][key]

    stats = pd.read_parquet(
        "results/size-shortcut/graph-stats.parquet", filters=[("split", "=", "test")]
    ).sort_values("apk_sha256")
    y = stats.label.to_numpy()
    code = stats.packed_stub.eq(0).to_numpy()
    assert len(y) == 903 and y.sum() == 416 and y[code].sum() == 209
    groups = {"all": np.ones(len(y), bool), "code": code, "packed_stub": ~code}

    checks, rates, effects = [], [], []
    values, scores = {}, {}
    refs = [
        ("gat", lambda s: baseline(k, "gat", s)),
        (BASE, lambda s: resolve(k, BASE)),
        ("gcn", lambda s: baseline(k, "gcn", s)),
        (MODEL, lambda s: candidate),
    ]
    for model, root_fn in refs:
        scores[model] = []
        reports = []
        decisions = {}
        for seed in SEEDS:
            root = root_fn(seed)
            rel = Path(model) / f"seed_{seed}" / "metrics/predictions.parquet"
            frame = pd.read_parquet(root / rel)
            val = frame.query("split == 'validation'")
            test = frame.query("split == 'test'").sort_values("apk_sha256")
            assert test.apk_sha256.tolist() == stats.apk_sha256.tolist() and np.array_equal(y, test.label)
            scores[model].append(test.probability.to_numpy(dtype=float))
            (threshold,) = frame.threshold.unique()
            caps = {
                str(cap): float(
                    recall_threshold({"score": val.logit.to_numpy(), "y": val.label.to_numpy()}, cap)
                )
                for cap in (1, 3, 5)
            }
            if model == MODEL:
                orig = collected(k, MODEL, seed)
                pd.testing.assert_frame_equal(
                    frame[frame.split != "test"].reset_index(drop=True),
                    pd.read_parquet(orig / rel).reset_index(drop=True),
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
                positive = (test.probability if rule == "max-F1" else test.logit).to_numpy() >= cutoff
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

    comparisons = []
    mean_ap = {m: np.mean([average_precision_score(y, p) for p in runs])
               for m, runs in scores.items()}
    for ref_model in ("gat", BASE, "gcn"):
        result = paired_pr_auc_bootstrap(scores[MODEL], scores[ref_model], y, 2000, 42)
        comparisons.append(dict(model=MODEL, reference=ref_model, pr_auc=mean_ap[MODEL],
                                reference_pr_auc=mean_ap[ref_model], **result,
                                non_inferior=result["ci95_low"] > -0.01))
        for group, mask in groups.items():
            for key in [*PRIMARY, *decisions]:
                for metric, sub in (
                    [(key, mask)]
                    if key in PRIMARY
                    else [(key + "_tpr", mask & (y == 1)), (key + "_fpr", mask & (y == 0))]
                ):
                    effects.append(
                        dict(
                            compared_to=ref_model,
                            group=group,
                            metric=metric,
                            n=int(sub.sum()),
                            **xai_result(values[MODEL][key][sub], values[ref_model][key][sub], y[sub]),
                        )
                    )
    pd.DataFrame(comparisons).to_csv(out / "paired-pr-auc.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "audit.csv", index=False)
    pd.DataFrame(rates).to_csv(out / "frozen-rates.csv", index=False)
    pd.DataFrame(effects).drop(columns="evidence").to_csv(out / "paired-effects.csv", index=False)
    print("LOCKED_GAT_REPORT_DONE", out)


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
