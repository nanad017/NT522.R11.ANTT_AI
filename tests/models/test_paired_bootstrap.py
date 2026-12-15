import numpy as np
from sklearn.metrics import average_precision_score


def test_paired_ap_with_ties_matches_sklearn(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from rank_detection import paired_pr_auc_bootstrap

    y = np.array([0, 0, 1, 0, 1, 1, 0])
    a = np.array([0, .7, .7, .2, .2, .1, .6])
    b = np.array([0, 0, .4, .8, .1, .1, .3])
    rng = np.random.default_rng(42)
    strata = [np.flatnonzero(y == c) for c in (0, 1)]
    deltas = []
    for _ in range(137):
        idx = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata])
        deltas.append(average_precision_score(y[idx], a[idx]) - average_precision_score(y[idx], b[idx]))
    result = paired_pr_auc_bootstrap([a], [b], y, 137, 42)
    np.testing.assert_allclose([result["ci95_low"], result["ci95_high"]], np.percentile(deltas, [2.5, 97.5]))
