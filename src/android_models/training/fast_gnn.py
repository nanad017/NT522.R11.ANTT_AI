"""Uniform fixed-epoch GNN trainer over the compact FCG cache (owner decision 10/12/2026).

One recipe for every GNN in the comparison:

- a fixed number of epochs set before training (default 16, from the train-loss curves of the
  earlier runs; see docs/research/packing-shortcut.md) and the **final-epoch** checkpoint;
  validation is never read while training, only afterwards to lock the max-F1 threshold;
- AdamW + cosine decay to 0 over all steps, gradient clipping, the 50k-node / 200k-edge batch
  budget, and a fresh shuffle every epoch (``seed * 1000 + epoch``);
- data from ``GraphCache`` (memory-mapped, decoded on the GPU) with a background prefetch thread;
- a full checkpoint of every epoch in ``checkpoints/epochs/epoch_XX/`` (weights, the same ``checkpoint.json``
  as the final model, optimizer/scheduler/scaler/RNG state in ``training_state.pt``) so the model of any
  epoch can be rebuilt or training resumed (``resume_from``); analysis and recovery only, never selection;
- inference always in float32, so ``predictions.parquet`` matches what ``explain_v2.py`` recomputes.

The output layout matches the other trainers: ``checkpoints/``, ``metrics/predictions.parquet``,
``fit.json``, ``history.json``, ``threshold.json``.
"""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from ..contracts import ContractError, canonical_hash
from ..evaluation import evaluate_predictions
from ..features.graph_cache import GraphCache
from ..metrics import binary_metrics, choose_threshold
from ..models.common_gnn import CommonGNN
from ..registry import write_json_atomic
from ..reproducibility import seed_everything

DEFAULTS: dict[str, Any] = {
    "epochs": 16,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "lr_schedule": "cosine",
    "gradient_clip": 2.0,
    "max_nodes_per_batch": 50_000,
    "max_edges_per_batch": 200_000,
    "amp": False,
    "deterministic": False,
    "prefetch": 4,
    "predict_splits": ["train", "validation", "test"],
    "save_every_epoch": True,
    "hidden_dim": 64,
    "layers": 2,
    "dropout": 0.2,
    "heads": 2,
    "train_eps": True,
    "add_self_loops": True,
}


def _prefetch(cache: GraphCache, batches: list[list[int]], depth: int):
    """Yield gathered CPU batches, prepared by a background thread (memmap slicing releases the GIL)."""
    q: queue.Queue = queue.Queue(maxsize=max(depth, 1))
    stop = object()

    def work() -> None:
        try:
            for b in batches:
                q.put(cache.gather(b))
        except BaseException as exc:  # surfaced in the consumer
            q.put(exc)
        q.put(stop)

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    while True:
        item = q.get()
        if item is stop:
            break
        if isinstance(item, BaseException):
            raise item
        yield item
    thread.join()


def build_common_gnn(kind: str, cache: GraphCache, cfg: dict[str, Any]) -> tuple[torch.nn.Module, dict[str, Any]]:
    model_config = {
        "input_dim": len(cache.meta["feature_names"]),
        "kind": kind,
        "hidden_dim": int(cfg["hidden_dim"]),
        "layers": int(cfg["layers"]),
        "dropout": float(cfg["dropout"]),
        "heads": int(cfg["heads"]),
        "train_eps": bool(cfg["train_eps"]),
        "edge_dim": len(cache.meta["edge_feature_names"]) if kind == "gine" else None,
        "add_self_loops": bool(cfg["add_self_loops"]),
    }
    return CommonGNN(**model_config), model_config


def common_forward(model: torch.nn.Module, t: dict[str, Any]) -> torch.Tensor:
    edge_attr = t["edge_attr"] if getattr(model, "kind", None) == "gine" else None
    return model(t["x"], t["edge_index"], t["batch"], edge_attr=edge_attr)


@torch.no_grad()
def predict(model: torch.nn.Module, cache: GraphCache, device: torch.device, cfg: dict[str, Any],
            forward: Callable = common_forward) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits = np.empty(len(cache), dtype=np.float64)
    order = list(cache.batches(int(cfg["max_nodes_per_batch"]), int(cfg["max_edges_per_batch"]), False, 0))
    for raw in _prefetch(cache, order, int(cfg["prefetch"])):
        t = cache.to_tensors(raw, device)
        logits[t["index"]] = forward(model, t).float().cpu().numpy()
    return logits, cache.table.label.to_numpy().astype(int)


def _rng_state() -> dict[str, Any]:
    import random

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _save_epoch(directory: Path, model, optimizer, scheduler, scaler, history, metadata) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, directory / "checkpoint.safetensors")
    write_json_atomic(directory / "checkpoint.json", metadata)
    torch.save(
        {
            "epoch": metadata["best_epoch"],
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler.state_dict(),
            "rng": _rng_state(),
            "history": history,
        },
        directory / "training_state.pt",
    )


def _resume(directory: Path, model, optimizer, scheduler, scaler, device) -> tuple[int, list[dict[str, Any]]]:
    import random

    model.load_state_dict(load_file(directory / "checkpoint.safetensors", device=str(device)))
    state = torch.load(directory / "training_state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and state["scheduler"] is not None:
        scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    rng = state["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    return int(state["epoch"]) + 1, list(state["history"])


def train_fixed_epoch_gnn(
    cache_root: str | Path,
    kind: str,
    output: str | Path,
    config: dict[str, Any],
    seed: int,
    *,
    build: Callable = build_common_gnn,
    forward: Callable = common_forward,
    extra_loss: Callable | None = None,
    main_loss: Callable | None = None,
    architecture: str | None = None,
    method_config: dict[str, Any] | None = None,
    edge_use: bool | None = None,
) -> dict[str, Any]:
    """Train one (model, seed) run; ``build``/``forward``/``extra_loss``/``main_loss`` let new methods reuse
    the recipe. ``main_loss(model, t, logits)`` replaces the plain BCE (e.g. Group DRO); ``method_config``
    (method-specific hyperparameters) is stored in every checkpoint.json."""
    cfg = {**DEFAULTS, **config}
    seed_metadata = seed_everything(seed, deterministic=bool(cfg["deterministic"]))
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if "validation" not in cfg["predict_splits"]:
        raise ContractError("validation predictions are required to lock the threshold")
    caches = {split: GraphCache(cache_root, split) for split in ("train", "validation", "test")
              if split == "train" or split in cfg["predict_splits"]}
    train = caches["train"]
    if set(train.table.label.unique()) != {0, 1}:
        raise ContractError("training split needs both classes")
    model, model_config = build(kind, train, cfg)
    model.to(device)
    epochs = int(cfg["epochs"])
    max_nodes, max_edges = int(cfg["max_nodes_per_batch"]), int(cfg["max_edges_per_batch"])
    steps_per_epoch = sum(1 for _ in train.batches(max_nodes, max_edges, False, 0))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["learning_rate"]), weight_decay=float(cfg["weight_decay"]))
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps_per_epoch)
        if cfg["lr_schedule"] == "cosine"
        else None
    )
    use_amp = bool(cfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    clip = float(cfg["gradient_clip"])
    meta = train.meta
    base_metadata = {
        "format": "safetensors-state-dict",
        "architecture": architecture or "common_gnn",
        "model": model_config,
        "view": "fcg",
        "seed": seed,
        "training": {k: cfg[k] for k in sorted(DEFAULTS) if k in cfg} | {"steps_per_epoch": steps_per_epoch},
        "batch_policy": {"max_nodes": max_nodes, "max_edges": max_edges, "oversized": "single_graph_fallback"},
        "directedness": "preserved",
        "self_loop_policy": "layer_internal" if model_config.get("add_self_loops") else "none",
        "edge_use": (kind == "gine" or architecture not in (None, "common_gnn")) if edge_use is None else edge_use,
        "readout": "global_mean_plus_global_max" if architecture in (None, "common_gnn") else architecture,
        "node_feature_names": list(meta["feature_names"]),
        "edge_feature_names": list(meta["edge_feature_names"]),
        "train_sha_hash": canonical_hash(train.table.apk_sha256.tolist()),
        "graph_cache": {"format": meta["format"], "files_sha256": meta["files_sha256"], "provenance": meta.get("provenance")},
        "seed_metadata": seed_metadata,
        "method": method_config,
    }
    history: list[dict[str, Any]] = []
    start_epoch = 0
    if cfg.get("resume_from"):
        start_epoch, history = _resume(Path(cfg["resume_from"]), model, optimizer, scheduler, scaler, device)
        print(f"[{kind} s{seed}] resumed after epoch {start_epoch - 1} from {cfg['resume_from']}", flush=True)
    started = time.perf_counter()
    write_json_atomic(output / "progress.json", {"status": "training", "epoch": start_epoch, "epochs": epochs})
    for epoch in range(start_epoch, epochs):
        model.train()
        t0 = time.perf_counter()
        if hasattr(extra_loss, "start_epoch"):
            extra_loss.start_epoch(history, device)
        order = list(train.batches(max_nodes, max_edges, True, seed * 1000 + epoch))
        if hasattr(extra_loss, "prepare_pairs"):
            extra_loss.prepare_pairs(model, device, cfg, seed, epoch, len(order))
        tot_loss = tot_extra = 0.0
        graphs = nodes = 0
        wait = 0.0
        tw = time.perf_counter()
        for raw in _prefetch(train, order, int(cfg["prefetch"])):
            wait += time.perf_counter() - tw
            t = train.to_tensors(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = forward(model, t)
                loss = (main_loss(model, t, logits) if main_loss
                        else F.binary_cross_entropy_with_logits(logits.float(), t["y"]))
                extra = extra_loss(model, t, logits, epoch) if extra_loss else None
                total = loss + extra if extra is not None else loss
            if not torch.isfinite(total):
                raise ContractError(f"non-finite training loss at epoch {epoch}")
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()
            n_graphs = int(t["y"].numel())
            tot_loss += float(loss.detach()) * n_graphs
            tot_extra += float(extra.detach()) * n_graphs if extra is not None else 0.0
            graphs += n_graphs
            nodes += int(t["x"].shape[0])
            tw = time.perf_counter()
        seconds = time.perf_counter() - t0
        history.append(
            {
                "epoch": epoch,
                "train_loss": tot_loss / graphs,
                "train_extra_loss": tot_extra / graphs if extra_loss else None,
                "lr_end": optimizer.param_groups[0]["lr"],
                "seconds": seconds,
                "data_wait_seconds": wait,
                "nodes_per_second": nodes / seconds,
                "peak_gpu_mb": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
            }
        )
        if hasattr(extra_loss, "epoch_stats"):
            history[-1].update(extra_loss.epoch_stats())
        if cfg["save_every_epoch"] or epoch == epochs - 1:
            # Full checkpoint of every epoch: weights + the same checkpoint.json as the final model
            # (loadable by load_trained_gnn / explain_v2) + optimizer/scheduler/scaler/RNG state to
            # resume. Analysis and recovery only, never selection (official model = final epoch).
            _save_epoch(output / "checkpoints" / "epochs" / f"epoch_{epoch:02d}", model, optimizer, scheduler,
                        scaler, history, base_metadata | {"best_epoch": epoch, "selection": f"epoch {epoch} snapshot (analysis only)"})
        write_json_atomic(output / "history.json", history)
        write_json_atomic(
            output / "progress.json",
            {"status": "training", "epoch": epoch + 1, "epochs": epochs, "elapsed_seconds": time.perf_counter() - started},
        )
        print(f"[{kind} s{seed}] epoch {epoch + 1}/{epochs} loss={history[-1]['train_loss']:.4f} "
              f"{seconds / 60:.1f} min (data wait {wait:.0f}s)", flush=True)
    train_seconds = time.perf_counter() - started

    ckpt_dir = output / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, ckpt_dir / "checkpoint.safetensors")
    metadata = base_metadata | {
        "best_epoch": epochs - 1,
        "selection": "final_epoch (fixed epochs; validation not used during training)",
        "epoch_checkpoints": "checkpoints/epochs/epoch_XX/ (full checkpoint per epoch; analysis/resume only)"
        if cfg["save_every_epoch"] else None,
    }
    write_json_atomic(ckpt_dir / "checkpoint.json", metadata)

    # Reload from disk so predictions come from exactly the saved weights.
    model.load_state_dict(load_file(ckpt_dir / "checkpoint.safetensors", device=str(device)))
    results = {split: predict(model, caches[split], device, cfg, forward) for split in caches if split in cfg["predict_splits"]}
    val_logits, val_y = results["validation"]
    threshold = choose_threshold(val_y, 1.0 / (1.0 + np.exp(-val_logits)))
    write_json_atomic(output / "threshold.json", threshold)
    view_hash = canonical_hash(
        {"view": "fcg", "features": metadata["node_feature_names"], "edges": metadata["edge_feature_names"], "directedness": "preserved"}
    )
    rows: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    for split, (logits, labels) in results.items():
        prob = 1.0 / (1.0 + np.exp(-logits))
        metrics[split] = binary_metrics(labels, prob, threshold["threshold"])
        table = caches[split].table
        for i in range(len(table)):
            rows.append(
                {
                    "apk_sha256": table.apk_sha256.iat[i],
                    "year": int(table.year.iat[i]),
                    "split": split,
                    "label": int(labels[i]),
                    "logit": float(logits[i]),
                    "probability": float(prob[i]),
                    "prediction": int(prob[i] >= threshold["threshold"]),
                    "threshold": float(threshold["threshold"]),
                    "view": "fcg",
                    "model_run_id": output.name,
                    "view_hash": view_hash,
                    "coverage_status": "included",
                }
            )
    metrics_dir = output / "metrics"
    metrics_dir.mkdir(exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), metrics_dir / "predictions.parquet")
    write_json_atomic(metrics_dir / "metrics-all-splits.json", metrics)
    if "test" in results:
        evaluate_predictions(metrics_dir / "predictions.parquet", metrics_dir, "test")
    fit = {
        "status": "complete",
        "runtime_seconds": time.perf_counter() - started,
        "train_seconds": train_seconds,
        **metadata,
        "metrics": metrics,
    }
    write_json_atomic(output / "fit.json", fit)
    write_json_atomic(output / "history.json", history)
    write_json_atomic(output / "progress.json", {"status": "complete", "runtime_seconds": fit["runtime_seconds"]})
    return fit
