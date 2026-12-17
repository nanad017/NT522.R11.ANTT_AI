import numpy as np
import pytest

from android_models.training.fpr_fixed import select_pairs


def test_matched_hard_negatives():
    g = np.repeat([0, 1, 2, 3], 100)
    scores = np.arange(200, dtype=float)
    def draw(mode):
        return select_pairs(g, scores, mode, .05, 8, 13, 2, 500)
    hard, random = draw("hard"), draw("random")
    assert len(hard) == 8 and hard == draw("hard")
    assert {k: p for k, (p, n) in hard.items()} == {k: p for k, (p, n) in random.items()}
    assert all(g[p] == 2 and 190 <= n < 200 for p, n in hard.values())
    assert len({n for p, n in hard.values()}) == 8
    assert any(n < 190 for p, n in random.values())
    scores[0] = np.nan
    with pytest.raises(ValueError):
        draw("hard")
