from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from android_models.features.graph import load_graph
from android_models.features.graph_cache import GraphCache, build_cache, verify_cache
from android_models.training.fast_gnn import train_fixed_epoch_gnn
from android_models.training.gnn import load_trained_gnn

NAMES = ["node_type.internal", "security.network", "structure.log1p_in_calls"] + [f"opcode.{i:02x}.count_log1p" for i in range(6)]


def _rows(tmp_path: Path) -> list[dict]:
    rng = np.random.default_rng(0)
    rows = []
    for k, (split, year) in enumerate([("train", 2019)] * 6 + [("validation", 2022)] * 4 + [("test", 2023)] * 4):
        sha = f"{k + 1:064x}"
        label = k % 2
        n, e = int(rng.integers(3, 9)), int(rng.integers(2, 12))
        x = np.zeros((n, len(NAMES)), dtype=np.float32)
        x[:, 0] = rng.integers(0, 2, n)
        x[:, 1] = label * rng.integers(0, 2, n)
        x[:, 2] = np.log1p(rng.integers(0, 300, n)).astype(np.float32)
        x[0, 2] = np.float32(np.log1p(87_870))  # beyond uint16: stored through the value code table
        ops = rng.integers(0, 40, (n, 6)) * (rng.random((n, 6)) < 0.4)
        x[:, 3:9] = np.log1p(ops).astype(np.float32)
        gdir = tmp_path / split / sha / "views" / "fcg" / sha
        gdir.mkdir(parents=True)
        np.savez_compressed(
            gdir / "graph.npz",
            x=x,
            edge_index=rng.integers(0, n, (2, e)).astype(np.int64),
            edge_attr=rng.integers(0, 2, (e, 3)).astype(np.float32),
            y=np.asarray([label]),
        )
        (gdir / "mapping.json").write_text(json.dumps(
            {"mapping_mode": "model_only", "node_count": n, "edge_count": e, "feature_names": NAMES,
             "edge_feature_names": ["a", "b", "c"]}
        ))
        rows.append({"apk_sha256": sha, "label": label, "split": split, "year": year,
                     "analysis_status": "usable", "fcg_path": str(gdir / "graph.npz")})
    return rows


def test_cache_is_bit_exact_and_trains(tmp_path: Path) -> None:
    rows = _rows(tmp_path / "data")
    meta = build_cache(rows, tmp_path / "cache", workers=2)
    assert meta["splits"]["train"]["graphs"] == 6
    assert verify_cache(tmp_path / "cache", rows, per_split=10) == {"train": 6, "validation": 4, "test": 4}

    cache = GraphCache(tmp_path / "cache", "test")
    assert cache.table.apk_sha256.tolist() == sorted(r["apk_sha256"] for r in rows if r["split"] == "test")

    out = tmp_path / "runs" / "gine" / "seed_13"
    fit = train_fixed_epoch_gnn(tmp_path / "cache", "gine", out, {"epochs": 2, "device": "cpu"}, 13)
    assert fit["best_epoch"] == 1 and len(json.loads((out / "history.json").read_text())) == 2
    epoch_dirs = sorted(p.name for p in (out / "checkpoints/epochs").iterdir())
    assert epoch_dirs == ["epoch_00", "epoch_01"]
    final = load_trained_gnn(out / "checkpoints")[0].state_dict()
    snap, snap_meta = load_trained_gnn(out / "checkpoints/epochs/epoch_01")
    assert snap_meta["best_epoch"] == 1 and all(torch.equal(final[k], snap.state_dict()[k]) for k in final)

    # Resuming from epoch 0 reproduces the uninterrupted run bit for bit.
    resumed = tmp_path / "runs" / "gine" / "seed_13-resumed"
    train_fixed_epoch_gnn(tmp_path / "cache", "gine", resumed,
                          {"epochs": 2, "device": "cpu", "resume_from": str(out / "checkpoints/epochs/epoch_00")}, 13)
    again = load_trained_gnn(resumed / "checkpoints")[0].state_dict()
    assert all(torch.equal(final[k], again[k]) for k in final)
    pred = pd.read_parquet(out / "metrics/predictions.parquet")
    assert len(pred) == len(rows) and pred.threshold.nunique() == 1

    model, _ = load_trained_gnn(out / "checkpoints")
    by_sha = {r["apk_sha256"]: r for r in rows}
    for row in pred.itertuples():
        g = load_graph(by_sha[row.apk_sha256], "fcg")
        with torch.no_grad():
            logit = model(g.x, g.edge_index, torch.zeros(g.num_nodes, dtype=torch.long), edge_attr=g.edge_attr)
        assert abs(float(logit) - row.logit) < 1e-5


def test_concept_gine_variants_on_fixed_recipe(tmp_path: Path) -> None:
    from android_models.models.concept_gnn import load_trained_concept_gnn
    from android_models.training.concept_fixed import ConceptHooks

    rows = _rows(tmp_path / "data")
    build_cache(rows, tmp_path / "cache", workers=2)
    by_sha = {r["apk_sha256"]: r for r in rows}
    pg = {"pack_concept": True, "rho_mode": "presence", "group_dro": True, "lambda_consistency": 0.1,
          "packed_node_cut": 6}
    for kind, method in (("concept_gine", {}), ("concept_gine_pg", pg)):
        out = tmp_path / "runs" / kind / "seed_13"
        fit = train_fixed_epoch_gnn(tmp_path / "cache", kind, out, {"epochs": 2, "device": "cpu"}, 13,
                                    **ConceptHooks(method).hooks())
        assert fit["architecture"] == "concept_gine" and fit["method"]["group_dro"] is bool(method)
        assert all(np.isfinite(h["train_extra_loss"]) for h in json.loads((out / "history.json").read_text()))
        model, meta = load_trained_concept_gnn(out / "checkpoints")
        assert model.pack_concept is bool(method) and meta["edge_use"] is True
        if method:
            assert abs(float(model.dro_logq.exp().sum()) - 1.0) < 1e-5
            snap, _ = load_trained_concept_gnn(out / "checkpoints/epochs/epoch_01")
            assert all(torch.equal(v, snap.state_dict()[k]) for k, v in model.state_dict().items())
        # explain_v2 scores single graphs without a batch vector; it must reproduce the stored logits.
        for row in pd.read_parquet(out / "metrics/predictions.parquet").itertuples():
            g = load_graph(by_sha[row.apk_sha256], "fcg")
            with torch.no_grad():
                logit = model(g.x, g.edge_index, edge_attr=g.edge_attr)
            assert abs(float(logit) - row.logit) < 1e-5


def test_group_dro_survives_collapsed_weights() -> None:
    """Regression (Kaggle 11/12/2026): q of easy groups underflowed to 0 and a batch without the heavy group gave NaN."""
    from android_models.training.concept_fixed import ConceptHooks

    hooks = ConceptHooks({"group_dro": True, "packed_node_cut": 3})
    model = torch.nn.Module()
    model.register_buffer("dro_logq", torch.tensor([-1000.0, -1000.0, 0.0, -1000.0]))
    t = {"y": torch.tensor([0.0, 0.0]), "batch": torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])}  # only group 0 present
    loss = hooks.main_loss(model, t, torch.tensor([0.3, -0.2], requires_grad=True))
    assert torch.isfinite(loss) and float(loss) > 0
    assert torch.isfinite(model.dro_logq).all() and abs(float(model.dro_logq.exp().sum()) - 1.0) < 1e-5


def test_evidence_recipe(tmp_path, monkeypatch):
    import yaml
    from android_models.training.evidence_fixed import VARIANTS, evidence_hooks
    from android_models.xai.tier1_concepts import ACTIVE_SECURITY_CONCEPTS
    import sys

    names = NAMES + ["security." + c for c in ACTIVE_SECURITY_CONCEPTS if c != "network"]
    monkeypatch.setattr(sys.modules[__name__], "NAMES", names)
    rows = _rows(tmp_path / "data")
    build_cache(rows, tmp_path / "cache", workers=1)
    methods = yaml.safe_load(Path("configs/models/fixed_epoch.yaml").read_text())["methods"]
    for kind in VARIANTS:
        cfg = {"device": "cpu", "epochs": 1}
        hooks = evidence_hooks(kind, cfg, methods[kind])
        out = tmp_path / kind
        train_fixed_epoch_gnn(tmp_path / "cache", kind, out, cfg, 13, **hooks)
        model, meta = load_trained_gnn(out / "checkpoints")
        snap, _ = load_trained_gnn(out / "checkpoints/epochs/epoch_00")
        assert meta["training"]["hidden_dim"] == methods[kind]["hidden_dim"]
        x = torch.randn(35, len(names), requires_grad=True)
        edges = torch.empty((2, 0), dtype=torch.long)
        batch = torch.arange(len(x)) % 2
        logits = model(x, edges, batch)
        for i in range(2):
            single = x[batch == i]
            logit = snap(single, edges)[0]
            torch.testing.assert_close(logits[i], logit)
            if kind not in ("gcn48", "gcn32"):
                torch.testing.assert_close(model.node_importance(single, edges).sum() + model.bias, logit)
                torch.testing.assert_close(model.node_importance(single, edges, predicted_class=0).sum(), model.bias - logit)
        logits.sum().backward()
        assert torch.isfinite(x.grad).all()
        if kind.startswith("gcn_concept"):
            assert model.concept.weight.grad.abs().sum() > 0
        if kind == "gcn_top":
            tied = torch.tensor([2., -2., 1., 0.])
            torch.testing.assert_close(model._contributions(tied), torch.tensor([.75, -.75, .125, 0.]))


def test_size_ranking():
    from android_models.training.residual_fixed import SizeRanking
    rank = SizeRanking(.5)
    logits = torch.tensor([0., 1., 2.], requires_grad=True)
    t = {"batch": torch.repeat_interleave(torch.arange(3), torch.tensor([2, 3, 4])), "y": torch.tensor([1, 0, 1])}
    value = rank(None, t, logits, 0)
    torch.testing.assert_close(value, .5 * torch.nn.functional.softplus(torch.tensor(1.)))
    value.backward()
    assert logits.grad[0] < 0 < logits.grad[1] and logits.grad[2] == 0
    assert rank.epoch_stats()["rank_pairs"] == 1
    t["y"].zero_()
    assert rank(None, t, logits, 1) == 0 and rank.epoch_stats()["rank_pairs"] == 0


def test_residual_recipe(tmp_path, monkeypatch):
    import sys
    import yaml
    from android_models.training.residual_fixed import VARIANTS, residual_hooks
    from android_models.training import recall_fixed
    from android_models.xai.tier1_concepts import ACTIVE_SECURITY_CONCEPTS

    names = NAMES + ["security." + c for c in ACTIVE_SECURITY_CONCEPTS if c != "network"]
    monkeypatch.setattr(sys.modules[__name__], "NAMES", names)
    build_cache(_rows(tmp_path / "data"), tmp_path / "cache", workers=1)
    methods = yaml.safe_load(Path("configs/models/fixed_epoch.yaml").read_text())["methods"]
    monkeypatch.setattr(recall_fixed, "__file__", str(tmp_path / "recall_fixed.py"))
    groups = {f"{i + 1:064x}": 2 * (i % 2) + (i // 2) % 2 for i in range(6)}
    (tmp_path / "recall_groups.json").write_text(json.dumps(groups))
    for kind in VARIANTS:
        cfg = {"device": "cpu", "epochs": 2 if kind.startswith("gcn_fpr_") else 1}
        hooks = residual_hooks(kind, cfg, methods[kind])
        out = tmp_path / kind
        train_fixed_epoch_gnn(tmp_path / "cache", kind, out, cfg, 13, **hooks)
        if kind.startswith("gcn_fpr_"):
            history = json.loads((out / "history.json").read_text())
            assert history[0]["rank_pairs"] == 0 < history[1]["rank_pairs"]
            assert history[1]["rank_mean"] > 0
        model, meta = load_trained_gnn(out / "checkpoints")
        snap, _ = load_trained_gnn(out / "checkpoints/epochs" / f"epoch_{cfg['epochs']-1:02d}")
        assert meta["training"]["hidden_dim"] == methods[kind]["hidden_dim"]
        x = torch.randint(2, (12, len(names))).float()
        x[1] = x[0]
        edges = torch.empty((2, 0), dtype=torch.long)
        batch = torch.arange(12) // 6
        logits = model(x, edges, batch)
        for i in range(2):
            single = x[batch == i]
            logit = snap(single, edges)[0]
            torch.testing.assert_close(logits[i], logit)
            if methods[kind]["residual"]:
                base, branch, bias = model.decompose(single, edges)
                torch.testing.assert_close(base.sum() + branch.sum() + bias, logit)
                torch.testing.assert_close(model.node_importance(single, edges, predicted_class=0), -base - branch)
        logits.sum().backward()
        if methods[kind]["residual"]:
            assert model.weights.grad.abs().sum() > 0


def test_bounded_residual_cap():
    from android_models.models.residual_gcn import ResidualGCN

    model = ResidualGCN(
        input_dim=16, hidden_dim=8, layers=2, dropout=0.0, add_self_loops=True,
        kind="gcn", concept_indices=[0, 1, 2], residual_scale=1.0, residual_bound=1.5,
    )
    with torch.no_grad():
        model.weights.fill_(5.0)
    model.eval()
    x = torch.ones((10, 16))
    edges = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    base, residual = model.components(x, edges)
    assert float(residual.abs().max()) <= 1.5 + 1e-6
    b_nodes, r_nodes, bias = model.decompose(x, edges)
    torch.testing.assert_close(b_nodes.sum() + r_nodes.sum() + bias, (base + residual)[0])
    torch.testing.assert_close(r_nodes.sum(), residual[0])


def test_transfer_matrix(tmp_path, monkeypatch):
    from android_models.training import recall_fixed
    from android_models.training.transfer_fixed import VARIANTS, method_config, transfer_hooks

    rows = _rows(tmp_path / "data")
    build_cache(rows, tmp_path / "cache", workers=1)
    monkeypatch.setattr(recall_fixed, "__file__", str(tmp_path / "recall_fixed.py"))
    (tmp_path / "recall_groups.json").write_text(json.dumps(
        {r["apk_sha256"]: 2 * r["label"] for r in rows if r["split"] == "train"}
    ))
    assert len(VARIANTS) == 25
    torch.set_num_threads(2)
    for kind, (backbone, _) in VARIANTS.items():
        cfg = {"epochs": 2, "device": "cpu", "hidden_dim": 8}
        out = tmp_path / kind
        hooks = transfer_hooks(kind, cfg)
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
            assert meta["edge_use"] == (backbone == "gine")
            assert not hasattr(net, "residual_nodes")
