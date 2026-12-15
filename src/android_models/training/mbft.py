"""Phương án 1: Modality-Balanced Faithfulness Training (MBFT) for CommonGNN (GCN/GAT/GIN/GINE).

Keeps CommonGNN architecture 100% identical to baselines while modifying only the training
pipeline to counter opcode shortcut dominance, cross-seed concept collapse, and temporal overfit.

References:
- Miao, S., Liu, M., & Li, P. (2022). Interpretable and Generalizable Graph Learning via
  Stochastic Attention Mechanism (GSAT). ICML 2022.
- Wu, Y.-X. et al. (2022). Discovering Invariant Rationales for Graph Neural Networks (DIR). ICLR 2022.
- Azzolin, S. et al. (2025). Reconsidering Faithfulness in Regular, Self-Explainable and
  Domain Invariant GNNs. ICLR 2025.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from sklearn.metrics import average_precision_score

from ..contracts import ContractError, canonical_hash
from ..evaluation import evaluate_predictions
from ..features.graph import CatalogGraphDataset
from ..metrics import binary_metrics, choose_threshold
from ..models.common_gnn import CommonGNN
from ..registry import write_json_atomic
from ..reproducibility import seed_everything
from .gnn import _predict
from ..features.graph import DynamicGraphBatchSampler
from torch_geometric.loader import DataLoader
import json


def _fast_sizes(dataset: CatalogGraphDataset) -> list[tuple[int, int]]:
    result = []
    for row in dataset.rows:
        gpath = Path(row[f"{dataset.view}_path"])
        mpath = gpath.parent / "mapping.json"
        if mpath.exists():
            mp = json.loads(mpath.read_text())
            if "node_count" in mp and "edge_count" in mp:
                result.append((int(mp["node_count"]), int(mp["edge_count"])))
                continue
        with np.load(gpath, allow_pickle=False) as raw:
            result.append((int(raw["x"].shape[0]), int(raw["edge_index"].shape[1])))
    return result


def _fast_loader(
    dataset: CatalogGraphDataset,
    max_nodes: int,
    max_edges: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
    pin_memory: bool = False,
) -> DataLoader:
    sampler = DynamicGraphBatchSampler(
        _fast_sizes(dataset), max_nodes=max_nodes, max_edges=max_edges, shuffle=shuffle, seed=seed
    )
    return DataLoader(dataset, batch_sampler=sampler, num_workers=num_workers, pin_memory=pin_memory)


def _bce_with_smoothing(logits: torch.Tensor, targets: torch.Tensor, smoothing: float) -> torch.Tensor:
    if smoothing > 0.0:
        targets = targets * (1.0 - smoothing) + 0.5 * smoothing
    return F.binary_cross_entropy_with_logits(logits, targets)


def _symmetric_bernoulli_kl(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """Symmetric KL divergence between two Bernoulli distributions given logits."""
    p = torch.sigmoid(logits_p).clamp(1e-6, 1.0 - 1e-6)
    q = torch.sigmoid(logits_q).clamp(1e-6, 1.0 - 1e-6)
    kl_pq = p * torch.log(p / q) + (1.0 - p) * torch.log((1.0 - p) / (1.0 - q))
    kl_qp = q * torch.log(q / p) + (1.0 - q) * torch.log((1.0 - q) / (1.0 - p))
    return 0.5 * (kl_pq + kl_qp).mean()


def _make_mbft_views(
    x: torch.Tensor,
    sec_idx: torch.Tensor,
    op_idx: torch.Tensor,
    opcode_drop_prob: float,
    opcode_full_drop_prob: float,
    bg_keep_prob: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build (augmented_x, no_opcode_x, bg_perturbed_x) views on GPU/CPU efficiently."""
    # 1. Augmented view: structured feature-group dropout on opcode channels only.
    x_aug = x.clone()
    if op_idx.numel() > 0 and opcode_drop_prob > 0.0:
        if torch.rand(1, device=x.device).item() < opcode_full_drop_prob:
            x_aug[:, op_idx] = 0.0
        else:
            col_keep = (torch.rand(op_idx.numel(), device=x.device) >= opcode_drop_prob).to(x.dtype)
            x_aug[:, op_idx] = x_aug[:, op_idx] * col_keep

    # 2. Security + structure view (opcodes removed): teaches security/topology sufficiency.
    x_no_op = x.clone()
    if op_idx.numel() > 0:
        x_no_op[:, op_idx] = 0.0

    # 3. Background-perturbed view: stochastically mask non-security nodes' features.
    x_bg = x.clone()
    if sec_idx.numel() > 0 and bg_keep_prob < 1.0:
        is_sec_node = (x[:, sec_idx].sum(dim=-1) > 0.0)
        bg_mask = (~is_sec_node).unsqueeze(-1)
        keep_noise = (torch.rand((x.shape[0], 1), device=x.device) < bg_keep_prob).to(x.dtype)
        x_bg = torch.where(bg_mask, x_bg * keep_noise, x_bg)

    return x_aug, x_no_op, x_bg


def train_mbft_gnn(
    catalog_rows: list[dict[str, Any]],
    view: str,
    kind: str,
    output: str | Path,
    config: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Train CommonGNN with Modality-Balanced Faithfulness Training (MBFT)."""
    seed_metadata = seed_everything(seed)
    torch.set_num_threads(int(config.get("torch_num_threads", torch.get_num_threads())))
    device = torch.device(config.get("device", "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ContractError("CUDA requested but unavailable")

    datasets = {
        split: CatalogGraphDataset(catalog_rows, view, split)
        for split in ("train", "validation", "test")
    }
    if len(datasets["train"]) == 0 or len(datasets["validation"]) == 0:
        raise ContractError("MBFT training requires nonempty train and validation graph sets")

    first = datasets["train"][0]
    feature_names = list(first.feature_names)
    sec_cols = [i for i, n in enumerate(feature_names) if n.startswith("security.")]
    op_cols = [i for i, n in enumerate(feature_names) if n.startswith("opcode.")]
    sec_idx = torch.tensor(sec_cols, dtype=torch.long, device=device)
    op_idx = torch.tensor(op_cols, dtype=torch.long, device=device)

    model_config = {
        "input_dim": int(first.x.shape[1]),
        "kind": kind,
        "hidden_dim": int(config.get("hidden_dim", 64)),
        "layers": int(config.get("layers", 2)),
        "dropout": float(config.get("dropout", 0.2)),
        "heads": int(config.get("heads", 2)),
        "train_eps": bool(config.get("train_eps", True)),
        "edge_dim": int(first.edge_attr.shape[1]) if kind == "gine" else None,
        "add_self_loops": bool(config.get("add_self_loops", True)),
    }
    mbft_config = {
        "opcode_drop_prob": float(config.get("opcode_drop_prob", 0.5)),
        "opcode_full_drop_prob": float(config.get("opcode_full_drop_prob", 0.2)),
        "bg_keep_prob": float(config.get("bg_keep_prob", 0.7)),
        "lambda_sec_aux": float(config.get("lambda_sec_aux", 0.4)),
        "lambda_bg_inv": float(config.get("lambda_bg_inv", 0.3)),
        "label_smoothing": float(config.get("label_smoothing", 0.05)),
        "cosine_lr": bool(config.get("cosine_lr", True)),
    }

    model = CommonGNN(**model_config).to(device)
    epochs = int(config.get("epochs", 50))
    patience = int(config.get("patience", 8))
    clip = float(config.get("gradient_clip", 2.0))
    lr = float(config.get("learning_rate", 1e-3))
    weight_decay = float(config.get("weight_decay", 1e-3))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
        if mbft_config["cosine_lr"]
        else None
    )

    max_nodes = int(config.get("max_nodes_per_batch", 50_000))
    max_edges = int(config.get("max_edges_per_batch", 200_000))
    workers = int(config.get("num_workers", 0))
    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output_path / "progress.json", {"status": "preparing_batches"})

    pin_mem = device.type == "cuda"
    loaders = {
        split: _fast_loader(
            datasets[split],
            max_nodes,
            max_edges,
            shuffle=(split == "train"),
            seed=seed,
            num_workers=workers,
            pin_memory=pin_mem,
        )
        for split in ("train", "validation")
    }

    best_ap = -np.inf
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    stale = 0
    started = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_main = 0.0
        total_sec = 0.0
        total_inv = 0.0
        total_graphs = 0

        for batch in loaders["train"]:
            batch = batch.to(device)
            ea = getattr(batch, "edge_attr", None) if kind == "gine" else None
            targets = batch.y.reshape(-1).to(device)

            x_aug, x_no_op, x_bg = _make_mbft_views(
                batch.x,
                sec_idx,
                op_idx,
                mbft_config["opcode_drop_prob"],
                mbft_config["opcode_full_drop_prob"],
                mbft_config["bg_keep_prob"],
            )

            optimizer.zero_grad(set_to_none=True)
            logits_aug = model(x_aug, batch.edge_index, batch.batch, edge_attr=ea)
            loss_main = _bce_with_smoothing(logits_aug, targets, mbft_config["label_smoothing"])
            if not torch.isfinite(loss_main):
                raise ContractError("non-finite MBFT main training loss")
            logits_aug_det = logits_aug.detach()
            loss_main.backward()
            loss_total_val = float(loss_main.detach())

            loss_sec_val = 0.0
            if mbft_config["lambda_sec_aux"] > 0.0:
                logits_no_op = model(x_no_op, batch.edge_index, batch.batch, edge_attr=ea)
                l_sec = _bce_with_smoothing(logits_no_op, targets, mbft_config["label_smoothing"])
                if not torch.isfinite(l_sec):
                    raise ContractError("non-finite MBFT security-aux training loss")
                (mbft_config["lambda_sec_aux"] * l_sec).backward()
                loss_sec_val = float(l_sec.detach())
                loss_total_val += mbft_config["lambda_sec_aux"] * loss_sec_val

            loss_inv_val = 0.0
            if mbft_config["lambda_bg_inv"] > 0.0:
                logits_bg = model(x_bg, batch.edge_index, batch.batch, edge_attr=ea)
                l_inv = _symmetric_bernoulli_kl(logits_bg, logits_aug_det)
                if not torch.isfinite(l_inv):
                    raise ContractError("non-finite MBFT invariance training loss")
                (mbft_config["lambda_bg_inv"] * l_inv).backward()
                loss_inv_val = float(l_inv.detach())
                loss_total_val += mbft_config["lambda_bg_inv"] * loss_inv_val

            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()

            n_g = targets.numel()
            total_loss += loss_total_val * n_g
            total_main += float(loss_main.detach()) * n_g
            total_sec += loss_sec_val * n_g
            total_inv += loss_inv_val * n_g
            total_graphs += n_g

        if scheduler is not None:
            scheduler.step()

        _, val_logits, val_y = _predict(model, loaders["validation"], device)
        val_prob = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -500.0, 500.0)))
        ap = float(average_precision_score(val_y, val_prob))
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / total_graphs,
                "train_loss_main": total_main / total_graphs,
                "train_loss_sec_aux": total_sec / total_graphs,
                "train_loss_bg_inv": total_inv / total_graphs,
                "validation_pr_auc": ap,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )
        if ap > best_ap:
            best_ap, best_epoch, stale = ap, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
        write_json_atomic(output_path / "history.json", history)

    if best_state is None:
        raise ContractError("MBFT GNN produced no checkpoint")

    # Save full weights and metadata under checkpoints/ + root parity for explain_v2.
    ckpt_dir = output_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_file = ckpt_dir / "checkpoint.safetensors"
    save_file(best_state, checkpoint_file)
    checkpoint_metadata = {
        "architecture": "common_gnn",
        "training_method": "mbft",
        "mbft": mbft_config,
        "format": "safetensors-state-dict",
        "model": model_config,
        "view": view,
        "seed": seed,
        "best_epoch": best_epoch,
        "primary_metric": "validation_pr_auc",
        "best_validation_pr_auc": best_ap,
        "train_sha_hash": canonical_hash([row["apk_sha256"] for row in datasets["train"].rows]),
        "batch_policy": {
            "max_nodes": max_nodes,
            "max_edges": max_edges,
            "oversized": "single_graph_fallback",
        },
        "directedness": "preserved",
        "self_loop_policy": "layer_internal" if model_config["add_self_loops"] else "none",
        "edge_use": kind == "gine",
        "readout": "global_mean_plus_global_max",
        "node_feature_names": feature_names,
        "edge_feature_names": list(first.edge_feature_names),
        "seed_metadata": seed_metadata,
        "torch_num_threads": torch.get_num_threads(),
    }
    write_json_atomic(ckpt_dir / "checkpoint.json", checkpoint_metadata)
    write_json_atomic(output_path / "history.json", history)

    # Reload from saved checkpoint to verify integrity before predicting all splits.
    reloaded = CommonGNN(**model_config).to(device)
    reloaded.load_state_dict(load_file(checkpoint_file, device=str(device)))
    reloaded.eval()

    view_hash = canonical_hash(
        {
            "view": view,
            "features": feature_names,
            "edges": checkpoint_metadata["edge_feature_names"],
            "directedness": "preserved",
        }
    )
    split_values: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    split_meta: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "validation"):
        meta, logits, y = _predict(reloaded, loaders[split], device)
        split_values[split] = (logits, y)
        split_meta[split] = meta

    val_logits, val_y = split_values["validation"]
    val_prob = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -500.0, 500.0)))
    threshold = choose_threshold(val_y, val_prob)
    write_json_atomic(output_path / "threshold.json", threshold)

    test_loader = _fast_loader(datasets["test"], max_nodes, max_edges, False, seed, workers, pin_memory=pin_mem)
    test_meta, test_logits, test_y = _predict(reloaded, test_loader, device)
    split_values["test"] = (test_logits, test_y)
    split_meta["test"] = test_meta

    metrics_dir = output_path / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prediction_rows: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    for split in ("train", "validation", "test"):
        logits, y = split_values[split]
        prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -500.0, 500.0)))
        if y.size:
            metrics[split] = binary_metrics(y, prob, threshold["threshold"])
        for i, meta in enumerate(split_meta[split]):
            prediction_rows.append(
                {
                    **meta,
                    "split": split,
                    "label": int(y[i]),
                    "logit": float(logits[i]),
                    "probability": float(prob[i]),
                    "prediction": int(prob[i] >= threshold["threshold"]),
                    "threshold": float(threshold["threshold"]),
                    "view": view,
                    "model_run_id": output_path.name,
                    "view_hash": view_hash,
                    "coverage_status": "included",
                }
            )
    pred_path = metrics_dir / "predictions.parquet"
    pq.write_table(pa.Table.from_pylist(prediction_rows), pred_path)
    write_json_atomic(metrics_dir / "metrics-all-splits.json", metrics)
    if any(r["split"] == "test" for r in prediction_rows):
        evaluate_predictions(pred_path, metrics_dir, "test")

    fit = {
        "status": "complete",
        "runtime_seconds": time.perf_counter() - started,
        **checkpoint_metadata,
        "metrics": metrics,
    }
    write_json_atomic(output_path / "fit.json", fit)
    write_json_atomic(
        output_path / "progress.json",
        {
            "status": "complete",
            "best_epoch": best_epoch,
            "epochs_ran": len(history),
            "best_validation_pr_auc": best_ap,
            "runtime_seconds": fit["runtime_seconds"],
        },
    )
    return fit
