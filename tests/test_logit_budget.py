from pathlib import Path

import numpy as np
import pandas as pd


def test_saturation_hides_ranking(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_logit_budget import replay
    frame = pd.DataFrame(dict(split=["validation"] * 100 + ["test"] * 2,
                              logit=[40., 41.] + [0.] * 98 + [42., 39.],
                              probability=[1., 1.] + [.5] * 98 + [1., 1.],
                              label=[0] * 100 + [1, 0]))
    result = replay(frame, 1)
    assert result["probability_cut"] > 1 and result["saturated_benign"] == 2
    assert result["logit_cut"] == np.nextafter(40., np.inf)
    assert result["changed"] == result["tp"] == result["val_fp"] == 1
    assert result["fp"] == 0
