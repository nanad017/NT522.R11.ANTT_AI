import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from pathlib import Path

from android_models.training import recall_fixed
from android_models.training.residual_fixed import RECALL_VARIANTS, residual_hooks


@pytest.mark.parametrize("kind", RECALL_VARIANTS)
def test_group_loss_and_ranking(kind, tmp_path, monkeypatch):
    method = yaml.safe_load(Path("configs/models/fixed_epoch.yaml").read_text())["methods"][kind]
    table = pd.DataFrame(dict(apk_sha256=list("abcde"), label=[0, 0, 1, 1, 0], nodes=[12, 1, 10, 1, 8]))
    monkeypatch.setattr(recall_fixed, "__file__", str(tmp_path / "recall_fixed.py"))
    (tmp_path / "recall_groups.json").write_text(json.dumps(dict(zip("abcde", [0, 1, 2, 3, 0]))))
    hooks = residual_hooks(kind, {}, method)
    loss = hooks["extra_loss"]
    cache = SimpleNamespace(table=table)
    loss.prepare(cache)
    loss.start_epoch([], "cpu")
    for ids in ([0], [2], [1, 3, 4]):
        t = dict(index=np.array(ids), y=torch.tensor(table.label.iloc[ids].tolist(), dtype=torch.float))
        logits = torch.ones(len(ids), requires_grad=True)
        main = hooks["main_loss"](None, t, logits)
        rank = loss(None, t, logits, 0)
        (main + rank).backward()
        assert torch.isfinite(logits.grad).all()
        if ids == [2] and method["rank_weight"]:
            assert rank.item() > 0 and logits.grad.item() < 0
    stats = loss.epoch_stats()
    assert stats["rank_pairs"] == (3 if method["rank_weight"] else 0)
    restored = recall_fixed.RecallLoss(method)
    restored.prepare(cache)
    restored.start_epoch([stats], "cpu")
    assert torch.equal(restored.log_q, loss.log_q)
    assert not restored.memory
