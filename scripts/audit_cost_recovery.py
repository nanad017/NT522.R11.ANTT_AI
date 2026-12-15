"""Audit the 11 evidence-cost v3 reports separately from v2."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collected", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    c = args.collected
    root = c / "evidence-cost-recovery/v3/apkdetect"
    expected = {(m, s) for m in ("random_forest", "linear_svm", "xgboost") for s in (13, 42, 2026)}
    expected.update({("gcn_concept10", 42), ("gcn_concept10", 2026)})
    rows = []
    baseline = json.loads((c / "evidence-cost/v2/apkdetect/gcn-13-cost.json").read_text())
    for path in sorted(root.glob("*-cost.json")):
        report = json.loads(path.read_text())
        model, seed = report["model"], report["seed"]
        expected.remove((model, seed))
        if model == "gcn_concept10":
            source = c / "evidence-gcn_concept10/v1/apkdetect"
        elif model == "xgboost":
            source = c / f"xgb-fixed-s{seed}/v1/apkdetect"
        else:
            source = c.parent.parent / "experiments"
        file = source / model / f"seed_{seed}/metrics/predictions.parquet"
        saved = pd.read_parquet(file).query("split == 'test'").set_index("apk_sha256")
        measured = pd.DataFrame(report["rows"]).set_index("apk_sha256")
        if (
            len(measured) != 903
            or not measured.index.is_unique
            or set(saved.index) != set(measured.index)
        ):
            raise ValueError(path)
        saved = saved.loc[measured.index]
        for key in ("year", "label"):
            if not saved[key].eq(measured[key]).all():
                raise ValueError(f"{path}: {key}")
        if not saved.prediction.eq(measured.reference_verdict).all():
            raise ValueError(f"{path}: reference mismatch")
        values = measured[["score_error", "peak_rss_mib", "latency_ms"]]
        if not np.isfinite(values).all().all() or (values < 0).any().any():
            raise ValueError(f"{path}: invalid measurements")
        if not (
            np.isclose(measured.latency_ms.quantile(0.95), report["latency_ms_p95"])
            and np.isclose(measured.peak_rss_mib.max(), report["peak_rss_mib"])
        ):
            raise ValueError(f"{path}: summary mismatch")
        changed = measured.verdict.ne(saved.prediction)
        score = saved.get("score", saved.probability)
        rows.append(
            {
                "model": model,
                "seed": seed,
                "n": len(saved),
                "same_environment_fields": all(
                    report[k] == baseline[k] for k in ("cpu_model", "platform", "threads", "scope")
                ),
                "max_score_error": measured.score_error.max(),
                "over_1e_minus_4": (measured.score_error > 1e-4).sum(),
                "verdict_changes": changed.sum(),
                "max_changed_margin": (score - saved.threshold).abs().where(changed, 0).max(),
            }
        )
    if expected:
        raise ValueError(expected)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
