from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from report_balanced_validation import matched_rates, resample, xai_result
from report_fpr_ablation import GRID, SQRT, contrasts, interactions


def test_ablation_grid_and_interaction():
    assert len({m for grid in (GRID, SQRT) for line in grid for m in line}) == 12
    assert len(contrasts(SQRT)) == 5
    assert len(contrasts(GRID)) == 18
    table = pd.DataFrame({"metric": {model: i * j for i, line in enumerate(GRID) for j, model in enumerate(line)}})
    assert interactions(table, GRID).metric.tolist() == [1] * 4


def test_resample_preserves_strata_and_caps_with_ties():
    y = np.repeat([0, 1], 100)
    code = np.arange(len(y)) % 2 == 1
    ids = resample(y, code, 100)
    assert np.array_equal(ids[0], np.arange(len(y)))
    assert np.all(code[ids] == code) and np.all(y[ids] == y)
    scores = np.r_[np.ones(5), np.zeros(95), np.full(100, 2)]
    rates = matched_rates([scores] * 3, ids, y, code, 3)
    assert np.all(rates[:, 1] <= .03)
    np.testing.assert_array_equal(rates[0], [1, 0, 1, 0])
    assert xai_result(scores, scores, y)["evidence"] == "uncertain"
    assert xai_result(scores - .01, scores, y)["evidence"] == "loss"
