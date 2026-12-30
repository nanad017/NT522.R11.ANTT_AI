from pathlib import Path

import pandas as pd
import pytest


@pytest.mark.parametrize("lower,gain,loss,passes", [
    (-0.009, True, False, True),
    (-0.010, True, False, False),
    (0, True, True, False),
    (0, False, False, False),
])
def test_screen(tmp_path, monkeypatch, lower, gain, loss, passes):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from screen_hardcons import PRIMARY, screen

    pd.DataFrame([dict(model="new", reference="base", delta=0.01, ci95_low=lower)]).to_csv(
        tmp_path / "paired-pr-auc.csv", index=False)
    pair = dict(model="new", compared_to="base")
    metrics = pd.DataFrame([
        dict(**pair, group="all", metric=m, low=0.01 if gain and i == 0 else -0.02,
             high=-0.01 if loss and i == 1 else 0.02)
        for i, m in enumerate(sorted(PRIMARY))
    ])
    metrics = pd.concat([metrics, metrics.assign(group="code", low=-0.02, high=-0.01)])
    metrics.to_csv(tmp_path / "paired-xai.csv", index=False)
    pd.DataFrame([dict(**pair, cap=c, metric=m, delta=-0.1)
                  for c in (1, 3, 5) for m in ("tpr", "fpr", "code_tpr", "code_fpr")]).to_csv(
        tmp_path / "paired-rates.csv", index=False)
    row = screen(tmp_path).iloc[0]
    assert bool(row.passes_ap_xai) == passes
    assert row.code_losses == 4
    assert row.delta_code_tpr_3 == -0.1
    metrics.iloc[:-1].to_csv(tmp_path / "paired-xai.csv", index=False)
    with pytest.raises(ValueError, match="Incomplete"):
        screen(tmp_path)
