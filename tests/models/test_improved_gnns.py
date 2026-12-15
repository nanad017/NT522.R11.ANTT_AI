from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from android_models.models.concept_gnn import ConceptGINE, load_trained_concept_gnn
from android_models.training.concept_gnn import train_concept_gine
from android_models.training.gnn import load_trained_gnn
from android_models.training.mbft import train_mbft_gnn
from android_models.xai import evaluate_tier2_gnn, fit_platt_calibrator


def _make_synthetic_catalog(tmp_path: Path) -> list[dict]:
    rng = np.random.default_rng(13)
    feature_names = (
        ["node_type.internal", "structure.log1p_in_calls"]
        + [f"security.c{i}" for i in range(4)]
        + [f"opcode.{i:02x}.count_log1p" for i in range(8)]
    )
    edge_names = ["log1p_callsite_multiplicity"] + [f"invoke.k{i}" for i in range(8)]
    rows = []
    splits = [("train", 2020, 12), ("validation", 2022, 6), ("test", 2024, 6)]
    idx = 0
    for split, year, count in splits:
        for i in range(count):
            label = i % 2
            sha = f"{idx:064x}"
            idx += 1
            gdir = tmp_path / split / sha
            gdir.mkdir(parents=True, exist_ok=True)
            n = 10
            x = np.zeros((n, len(feature_names)), dtype=np.float32)
            x[:, 0] = 1.0
            x[:, 6:] = rng.uniform(0, 1, size=(n, 8)).astype(np.float32)
            # Make security.c0 + security.c1 informative for label == 1
            if label == 1:
                x[:3, 2] = 1.0
                x[2:5, 3] = 1.0
            else:
                x[:2, 4] = 1.0
            edges = np.array([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6]], dtype=np.int64)
            edge_attr = rng.uniform(0, 1, size=(edges.shape[1], 9)).astype(np.float32)
            gpath = gdir / "graph.npz"
            np.savez_compressed(gpath, x=x, edge_index=edges, edge_attr=edge_attr, y=np.array([label], dtype=np.int64))
            (gdir / "mapping.json").write_text(
                json.dumps(
                    {
                        "mapping_mode": "model_only",
                        "node_count": n,
                        "edge_count": int(edges.shape[1]),
                        "feature_names": feature_names,
                        "edge_feature_names": edge_names,
                    }
                )
            )
            rows.append(
                {
                    "apk_sha256": sha,
                    "split": split,
                    "year": year,
                    "label": label,
                    "fcg_path": str(gpath),
                }
            )
    return rows


def test_concept_gine_invariants_batch_equivalence_and_zero_masking():
    torch.manual_seed(42)
    model = ConceptGINE(input_dim=14, sec_indices=[2, 3, 4, 5], edge_dim=9, hidden_dim=16, heads=2)
    model.eval()
    x = torch.rand(10, 14)
    x[:, 2:6] = 0.0
    x[:3, 2] = 1.0
    x[4:6, 3] = 1.0
    e = torch.tensor([[0, 1, 2, 4, 5], [1, 2, 3, 5, 6]], dtype=torch.long)
    ea = torch.rand(5, 9)

    # 1. Exact zeroing property: masking concept 0 zeroes its additive concept_logit!
    out = model.forward_detailed(x, e, edge_attr=ea)
    x_masked = x.clone()
    x_masked[:, 2] = 0.0
    out_masked = model.forward_detailed(x_masked, e, edge_attr=ea)
    assert float(out_masked["concept_logits"][0, 0].abs().item()) == 0.0

    # 2. Batch=2 exact equivalence with single-graph forward
    x2 = torch.cat([x, x_masked], dim=0)
    e2 = torch.cat([e, e + 10], dim=1)
    ea2 = torch.cat([ea, ea], dim=0)
    b2 = torch.tensor([0] * 10 + [1] * 10, dtype=torch.long)
    batched = model(x2, e2, batch=b2, edge_attr=ea2)
    assert torch.allclose(batched[0], out["logits"][0], atol=1e-5)
    assert torch.allclose(batched[1], out_masked["logits"][0], atol=1e-5)

    # 3. 0-edge subgraph safety
    e0 = torch.empty((2, 0), dtype=torch.long)
    ea0 = torch.empty((0, 9), dtype=torch.float32)
    out0 = model(x, e0, edge_attr=ea0)
    assert torch.isfinite(out0).all()

    # 4. Tier 2 both grad_x_input and intrinsic modes work cleanly
    cal = fit_platt_calibrator(
        np.array([-2.0, -1.0, 1.0, 2.0]), np.array([0, 0, 1, 1]), score_kind="logit", raw_threshold=0.0
    )
    g = Data(x=x, edge_index=e, edge_attr=ea)
    orig = float(out["logits"][0].item())
    for mode in ("grad_x_input", "intrinsic"):
        res = evaluate_tier2_gnn(
            model, g, [2, 3, 4, 5], cal, orig, "cpu", np.random.default_rng(7),
            use_edge_attr=True, attribution_mode=mode, ratios=(0.2, 0.5), random_trials=2
        )
        assert res["method"] == mode and len(res["curves"]) == 2


def test_mbft_and_concept_gine_full_train_and_checkpoint_reload(tmp_path: Path):
    rows = _make_synthetic_catalog(tmp_path / "data")
    base_cfg = {
        "device": "cpu",
        "hidden_dim": 16,
        "layers": 2,
        "dropout": 0.1,
        "heads": 2,
        "epochs": 3,
        "patience": 3,
        "max_nodes_per_batch": 100,
        "max_edges_per_batch": 200,
    }
    # Phương án 1: MBFT on GCN and GINE
    for kind in ("gcn", "gine"):
        out_dir = tmp_path / f"mbft_{kind}" / "seed_13"
        fit = train_mbft_gnn(rows, "fcg", kind, out_dir, base_cfg, seed=13)
        assert fit["status"] == "complete"
        assert (out_dir / "checkpoints/checkpoint.safetensors").exists()
        assert (out_dir / "metrics/predictions.parquet").exists()
        reloaded, meta = load_trained_gnn(out_dir / "checkpoints", "cpu")
        assert reloaded.kind == kind and meta["training_method"] == "mbft"

    # Phương án 2: ConceptGINE
    cg_dir = tmp_path / "concept_gine" / "seed_13"
    fit_cg = train_concept_gine(rows, "fcg", cg_dir, base_cfg, seed=13)
    assert fit_cg["status"] == "complete"
    assert (cg_dir / "checkpoints/checkpoint.safetensors").exists()
    assert (cg_dir / "metrics/predictions.parquet").exists()
    reloaded_cg, meta_cg = load_trained_concept_gnn(cg_dir / "checkpoints", "cpu")
    assert reloaded_cg.kind == "concept_gine" and meta_cg["architecture"] == "concept_gine"
