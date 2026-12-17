from pathlib import Path

import numpy as np


def test_paired_changes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from report_recall_pairs import changes

    y = np.array([1, 1, 1, 0, 0, 0, 0])
    control = np.array([0, 0, 1, 1, 1, 1, 1], dtype=bool)
    candidate = np.array([1, 1, 0, 0, 0, 0, 1], dtype=bool)
    assert changes(y, control, candidate) == dict(new_tp=2, lost_tp=1, new_fp=0, removed_fp=3)
