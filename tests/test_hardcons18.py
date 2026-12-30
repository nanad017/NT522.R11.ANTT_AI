"""Tests for Round-18 message-normalized GIN, lighter node consistency, and B2 variants."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from android_models.contracts import ContractError
from android_models.features.graph_cache import build_cache
from android_models.models.common_gnn import CommonGNN
from android_models.training import recall_fixed
from android_models.training.fast_gnn import train_fixed_epoch_gnn
from android_models.training.gnn import load_trained_gnn
from android_models.training.hardcons_fixed import SPECS, hardcons_hooks, method_config
from android_models.xai.tier1_concepts import ACTIVE_SECURITY_CONCEPTS


def _rows(tmp_path: Path) -> list[dict]:
    names = (
        ["node_type.internal"]
        + [f"security.{c}" for c in ACTIVE_SECURITY_CONCEPTS]
        + ["structure.log1p_in_calls", "opcode.00.count_log1p", "opcode.01.count_log1p"]
    )
    rng = np.random.default_rng(0)
    rows = []
    for k, (split, year) in enumerate([("train", 2019)] * 6 + [("validation", 2022)] * 4 + [("test", 2023)] * 4):
        sha = f"{k + 1:064x}"
        label = k % 2
        n, e = int(rng.integers(4, 9)), int(rng.integers(3, 12))
        x = np.zeros((n, len(names)), dtype=np.float32)
        x[:, 0] = rng.integers(0, 2, n)
        x[:, 1 : 1 + len(ACTIVE_SECURITY_CONCEPTS)] = label * rng.integers(0, 2, (n, len(ACTIVE_SECURITY_CONCEPTS)))
        x[:, -3] = np.log1p(rng.integers(0, 50, n)).astype(np.float32)
        x[:, -2:] = np.log1p(rng.integers(0, 20, (n, 2))).astype(np.float32)
        gdir = tmp_path / split / sha / "views" / "fcg" / sha
        gdir.mkdir(parents=True)
        np.savez_compressed(
            gdir / "graph.npz",
            x=x,
            edge_index=rng.integers(0, n, (2, e)).astype(np.int64),
            edge_attr=rng.integers(0, 2, (e, 3)).astype(np.float32),
            y=np.asarray([label]),
        )
        (gdir / "mapping.json").write_text(
            json.dumps(
                {
                    "mapping_mode": "model_only",
                    "node_count": n,
                    "edge_count": e,
                    "feature_names": names,
                    "edge_feature_names": ["a", "b", "c"],
                }
            )
        )
        rows.append(
            {
                "apk_sha256": sha,
                "label": label,
                "split": split,
                "year": year,
                "fcg_path": str(gdir / "graph.npz"),
                "fcg_mapping_path": str(gdir / "mapping.json"),
                "fcg_status": "ok",
            }
        )
    return rows


def test_gin_mean_aggregation_differs_from_sum():
    gin_sum = CommonGNN(input_dim=4, kind="gin", hidden_dim=8, layers=2, dropout=0.0)
    gin_mean = CommonGNN(input_dim=4, kind="gin_mean", hidden_dim=8, layers=2, dropout=0.0)
    assert all(c.aggr == "add" for c in gin_sum.convs)
    assert all(c.aggr == "mean" for c in gin_mean.convs)
    gin_mean.load_state_dict(gin_sum.state_dict())
    gin_sum.eval()
    gin_mean.eval()
    x = torch.arange(20, dtype=torch.float32).reshape(5, 4) + 1.0
    # Non-regular graph: node 0 has in-degree 3, others have in-degree 1
    edges = torch.tensor([[1, 2, 3, 0, 4], [0, 0, 0, 1, 2]], dtype=torch.long)
    out_sum = gin_sum(x, edges)
    out_mean = gin_mean(x, edges)
    assert torch.isfinite(out_mean).all()
    assert not torch.allclose(out_sum, out_mean, atol=1e-4)
    with pytest.raises(ContractError):
        gin_mean(x, edges, edge_attr=torch.ones((5, 2)))


def test_hardcons18_variants(tmp_path, monkeypatch):
    rows = _rows(tmp_path / "data")
    build_cache(rows, tmp_path / "cache", workers=1)
    monkeypatch.setattr(recall_fixed, "__file__", str(tmp_path / "recall_fixed.py"))
    (tmp_path / "recall_groups.json").write_text(
        json.dumps({r["apk_sha256"]: 2 * r["label"] for r in rows if r["split"] == "train"})
    )
    assert len(SPECS) == 11
    torch.set_num_threads(2)
    for kind, (backbone, residual, _, _, _) in SPECS.items():
        cfg = {"epochs": 2, "device": "cpu", "hidden_dim": 8}
        out = tmp_path / kind
        hooks = hardcons_hooks(kind, cfg)
        train_fixed_epoch_gnn(tmp_path / "cache", kind, out, cfg, 13, **hooks)
        hist = json.loads((out / "history.json").read_text())
        method = method_config(kind)
        if method["rank_weight"]:
            assert hist[0]["rank_pairs"] == 0 and hist[1]["rank_pairs"] == 1
        if method["node_weight"]:
            assert hist[0]["train_extra_loss"] > 0
        frame = pd.read_parquet(out / "metrics/predictions.parquet")
        assert set(frame.split) == {"train", "validation"}
        for folder in ("epochs/epoch_00", "epochs/epoch_01", ""):
            net, meta = load_trained_gnn(out / "checkpoints" / folder)
            assert net.kind == backbone and meta["method"] == method
            assert meta["edge_use"] is False
            assert hasattr(net, "residual_nodes") == residual


def test_late_b2_schedule(tmp_path):
    from android_models.training.late_b2 import WEIGHTS, late_hooks
    from android_models.training.residual_fixed import residual_hooks

    torch.set_num_threads(2)
    build_cache(_rows(tmp_path / "data"), tmp_path / "cache", workers=1)
    base = dict(hidden_dim=8, residual=True, rank_weight=0.0, residual_scale=0.2)
    states = []
    for kind in ("gcn_res64_s02", *WEIGHTS):
        cfg = {"epochs": 16, "device": "cpu", "save_every_epoch": True}
        out = tmp_path / kind
        hooks = (late_hooks(kind, cfg, base) if kind in WEIGHTS
                 else residual_hooks(kind, cfg, base))
        train_fixed_epoch_gnn(tmp_path / "cache", kind, out, cfg, 13, **hooks)
        net, _ = load_trained_gnn(out / "checkpoints/epochs/epoch_11")
        states.append(net.state_dict())
        if kind in WEIGHTS:
            hist = json.loads((out / "history.json").read_text())
            assert [r["dropout_views"] for r in hist] == [1] * 12 + [2] * 4
            assert [r["node_weight"] for r in hist] == [0] * 12 + [WEIGHTS[kind]] * 4
            assert all(r["train_extra_loss"] == 0 for r in hist[:12])
            assert all((r["train_extra_loss"] > 0) == bool(WEIGHTS[kind]) for r in hist[12:])
            frame = pd.read_parquet(out / "metrics/predictions.parquet")
            assert set(frame.split) == {"train", "validation"}
            _, meta = load_trained_gnn(out / "checkpoints")
            assert meta["method"]["paired_start_epoch_index"] == 12
    for state in states[1:]:
        torch.testing.assert_close(states[0], state, rtol=0, atol=0)

    for kind in WEIGHTS:
        cfg = {"epochs": 16, "device": "cpu", "save_every_epoch": True,
               "resume_from": str(tmp_path / "gcn_res64_s02/checkpoints/epochs/epoch_11")}
        hooks = late_hooks(kind, cfg, base)
        out = tmp_path / "resumed" / kind
        train_fixed_epoch_gnn(tmp_path / "cache", kind, out, cfg, 13, **hooks)
        hist = json.loads((out / "history.json").read_text())
        assert len(hist) == 16 and all(r["dropout_views"] == 2 for r in hist[12:])
        assert len(list((out / "checkpoints/epochs").iterdir())) == 4
        resumed, _ = load_trained_gnn(out / "checkpoints")
        original, _ = load_trained_gnn(tmp_path / kind / "checkpoints")
        torch.testing.assert_close(resumed.state_dict(), original.state_dict(), rtol=0, atol=0)
