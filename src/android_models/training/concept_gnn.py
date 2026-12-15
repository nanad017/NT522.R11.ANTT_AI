"""Training pipeline for Phương án 2: ConceptGINE (Ante-Hoc Interpretable Dual-Stream GNN).

Uses the exact same temporal split, seeds (13, 42, 2026), dynamic graph batching
(50k nodes / 200k edges), validation PR-AUC checkpoint selection, validation max-F1
threshold selection, and full safetensors checkpointing as baseline GNNs.

Loss combines:
1. Main classification loss (smoothed BCE on full dual-stream logit).
2. GSAT Graph Information Bottleneck KL sparsity loss D_KL(Bern(p_v) || Bern(r)) [Miao et al., ICML 2022].
3. Concept-only auxiliary supervision BCE(b + sum s_c, y) [CBM, Koh et al., ICML 2020].
4. Context bottleneck L2 penalty E[s_ctx^2] so security concepts carry primary signal when present.
5. Structured opcode dropout during training to eliminate opcode shortcut dominance.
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
from ..models.concept_gnn import ConceptGINE
from ..registry import write_json_atomic
from ..reproducibility import seed_everything
from .mbft import _fast_loader


def _gsat_kl_loss(gate_probs: torch.Tensor, prior_r: float) -> torch.Tensor:
    p = gate_probs.clamp(1e-6, 1.0 - 1e-6)
    r = float(np.clip(prior_r, 1e-4, 1.0 - 1e-4))
    return (p * torch.log(p / r) + (1.0 - p) * torch.log((1.0 - p) / (1.0 - r))).mean()


def _bce_smooth(logits: torch.Tensor, targets: torch.Tensor, smoothing: float) -> torch.Tensor:
    if smoothing > 0.0:
        targets = targets * (1.0 - smoothing) + 0.5 * smoothing
    return F.binary_cross_entropy_with_logits(logits, targets)


@torch.no_grad()
def _predict_concept_gnn(model: ConceptGINE, loader, device: torch.device):
    model.eval()
    rows: list[dict[str, Any]] = []
    logits: list[float] = []
    labels: list[int] = []
    for batch in loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index, batch.batch, edge_attr=getattr(batch, "edge_attr", None))
        b_labels = batch.y.reshape(-1).cpu().numpy().astype(int)
        b_logits = out.cpu().numpy()
        shas = list(batch.apk_sha256)
        years = batch.year.cpu().numpy().tolist() if torch.is_tensor(batch.year) else list(batch.year)
        for i, sha in enumerate(shas):
            rows.append({"apk_sha256": sha, "year": int(years[i])})
            logits.append(float(b_logits[i]))
            labels.append(int(b_labels[i]))
    return rows, np.asarray(logits), np.asarray(labels)


def train_concept_gine(
    catalog_rows: list[dict[str, Any]],
    view: str,
    output: str | Path,
    config: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Train ConceptGINE with full checkpointing and uniform temporal evaluation."""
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
        raise ContractError("ConceptGINE training requires nonempty train and validation sets")

    first = datasets["train"][0]
    feature_names = list(first.feature_names)
    sec_indices = [i for i, n in enumerate(feature_names) if n.startswith("security.")]
    op_indices = [i for i, n in enumerate(feature_names) if n.startswith("opcode.")]
    op_idx_t = torch.tensor(op_indices, dtype=torch.long, device=device)

    model_config = {
        "input_dim": int(first.x.shape[1]),
        "sec_indices": sec_indices,
        "edge_dim": int(first.edge_attr.shape[1]),
        "hidden_dim": int(config.get("hidden_dim", 64)),
        "dropout": float(config.get("dropout", 0.2)),
        "heads": int(config.get("heads", 2)),
        "train_eps": bool(config.get("train_eps", True)),
        "gsat_temperature": float(config.get("gsat_temperature", 1.0)),
        "use_onehop_concept_pool": bool(config.get("use_onehop_concept_pool", True)),
        "add_self_loops": bool(config.get("add_self_loops", True)),
    }
    train_reg = {
        "gsat_prior_r": float(config.get("gsat_prior_r", 0.15)),
        "lambda_gsat": float(config.get("lambda_gsat", 0.15)),
        "lambda_concept_aux": float(config.get("lambda_concept_aux", 0.5)),
        "lambda_context_l2": float(config.get("lambda_context_l2", 0.05)),
        "opcode_drop_prob": float(config.get("opcode_drop_prob", 0.4)),
        "label_smoothing": float(config.get("label_smoothing", 0.05)),
        "cosine_lr": bool(config.get("cosine_lr", True)),
    }

    model = ConceptGINE(**model_config).to(device)
    epochs = int(config.get("epochs", 50))
    patience = int(config.get("patience", 8))
    clip = float(config.get("gradient_clip", 2.0))
    lr = float(config.get("learning_rate", 1e-3))
    weight_decay = float(config.get("weight_decay", 1e-3))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
        if train_reg["cosine_lr"]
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
        # Anneal GSAT sparsity prior gently from 0.5 -> gsat_prior_r over first 10 epochs (Miao et al., 2022).
        r_epoch = max(
            train_reg["gsat_prior_r"],
            0.5 - (0.5 - train_reg["gsat_prior_r"]) * min(1.0, epoch / 10.0),
        )
        tot_loss = tot_main = tot_caux = tot_kl = tot_ctx = 0.0
        tot_graphs = 0

        for batch in loaders["train"]:
            batch = batch.to(device)
            targets = batch.y.reshape(-1).to(device)
            x_in = batch.x
            if op_idx_t.numel() > 0 and train_reg["opcode_drop_prob"] > 0.0:
                x_in = x_in.clone()
                col_keep = (
                    torch.rand(op_idx_t.numel(), device=device) >= train_reg["opcode_drop_prob"]
                ).to(x_in.dtype)
                x_in[:, op_idx_t] = x_in[:, op_idx_t] * col_keep

            optimizer.zero_grad(set_to_none=True)
            out = model.forward_detailed(
                x_in, batch.edge_index, batch.batch, edge_attr=getattr(batch, "edge_attr", None)
            )
            l_main = _bce_smooth(out["logits"], targets, train_reg["label_smoothing"])
            l_caux = _bce_smooth(out["concept_only_logits"], targets, train_reg["label_smoothing"])
            l_kl = _gsat_kl_loss(out["gate_probs"], r_epoch)
            l_ctx = (out["context_logits"] ** 2).mean()

            loss = (
                l_main
                + train_reg["lambda_concept_aux"] * l_caux
                + train_reg["lambda_gsat"] * l_kl
                + train_reg["lambda_context_l2"] * l_ctx
            )
            if not torch.isfinite(loss):
                raise ContractError("non-finite ConceptGINE training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()

            n_g = targets.numel()
            tot_loss += float(loss.detach()) * n_g
            tot_main += float(l_main.detach()) * n_g
            tot_caux += float(l_caux.detach()) * n_g
            tot_kl += float(l_kl.detach()) * n_g
            tot_ctx += float(l_ctx.detach()) * n_g
            tot_graphs += n_g

        if scheduler is not None:
            scheduler.step()

        _, val_logits, val_y = _predict_concept_gnn(model, loaders["validation"], device)
        val_prob = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -500.0, 500.0)))
        ap = float(average_precision_score(val_y, val_prob))
        history.append(
            {
                "epoch": epoch,
                "train_loss": tot_loss / tot_graphs,
                "train_loss_main": tot_main / tot_graphs,
                "train_loss_concept_aux": tot_caux / tot_graphs,
                "train_loss_gsat_kl": tot_kl / tot_graphs,
                "train_loss_ctx_l2": tot_ctx / tot_graphs,
                "gsat_r_epoch": r_epoch,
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
        raise ContractError("ConceptGINE produced no checkpoint")

    ckpt_dir = output_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_file = ckpt_dir / "checkpoint.safetensors"
    save_file(best_state, checkpoint_file)
    checkpoint_metadata = {
        "architecture": "concept_gine",
        "training_method": "concept_gine_gsat_dual_stream",
        "regularization": train_reg,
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
        "edge_use": True,
        "readout": "concept_conditioned_gsat_dual_stream",
        "node_feature_names": feature_names,
        "edge_feature_names": list(first.edge_feature_names),
        "seed_metadata": seed_metadata,
        "torch_num_threads": torch.get_num_threads(),
    }
    write_json_atomic(ckpt_dir / "checkpoint.json", checkpoint_metadata)
    write_json_atomic(output_path / "history.json", history)

    reloaded = ConceptGINE(**model_config).to(device)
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
        meta, logits, y = _predict_concept_gnn(reloaded, loaders[split], device)
        split_values[split] = (logits, y)
        split_meta[split] = meta

    val_logits, val_y = split_values["validation"]
    val_prob = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -500.0, 500.0)))
    threshold = choose_threshold(val_y, val_prob)
    write_json_atomic(output_path / "threshold.json", threshold)

    test_loader = _fast_loader(datasets["test"], max_nodes, max_edges, False, seed, workers, pin_memory=pin_mem)
    test_meta, test_logits, test_y = _predict_concept_gnn(reloaded, test_loader, device)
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
