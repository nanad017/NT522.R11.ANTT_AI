"""Tier 2 XAI v2: node-level explainability for FCG GNNs (Grad*Input and intrinsic gates).

Node rankings are scored at matched sparsity ratios r in {5%, 10%, 20%} with node deletion
(Fid+), induced-subgraph retention (Fid-), characterisation score, decision flips and a
same-size random-node baseline. The classical-ML path is archived in archive/xai-ml-v2/.

References:
- Amara et al. (2022): GraphFramEx (LoG 2022) — Fidelity+, Fidelity-, Characterisation Score.
- Sundararajan et al. (2017) / Shrikumar et al. (2017): Gradient x Input attribution.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np
import torch

from .calibration import PlattCalibrator
from .metrics import characterisation_score, predicted_class_prob

NATIVE_SPARSITY_RATIOS: tuple[float, ...] = (0.05, 0.10, 0.20)
NATIVE_RANDOM_TRIALS = 5
TOP_RECORD_K = 100
PROBE_NODE_COUNT = 256


def _gnn_node_attributions_grad_x_input(
    model: torch.nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor | None,
    pred_class: int,
) -> np.ndarray:
    """Compute Input x Gradient node attribution aligned with predicted class y_hat."""
    model.eval()
    x_req = x.detach().clone().requires_grad_(True)
    logit = model(x_req, edge_index, edge_attr=edge_attr)
    target = logit.sum() if int(pred_class) == 1 else (-logit).sum()
    grad = torch.autograd.grad(target, x_req, retain_graph=False, create_graph=False)[0]
    scores = (grad * x_req).sum(dim=-1).detach().cpu().numpy().astype(np.float64)
    return scores


def _gnn_forward_deleted_nodes(
    model: torch.nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor | None,
    remove_mask: torch.Tensor,
) -> float:
    """Zero features of removed nodes and drop all edges incident to them."""
    x_del = x.clone()
    x_del[remove_mask] = 0.0
    if edge_index.numel() > 0:
        keep_edge = (~remove_mask[edge_index[0]]) & (~remove_mask[edge_index[1]])
        e_del = edge_index[:, keep_edge]
        ea_del = edge_attr[keep_edge] if edge_attr is not None else None
    else:
        e_del = edge_index
        ea_del = edge_attr
    with torch.inference_mode():
        return float(model(x_del, e_del, edge_attr=ea_del).item())


def _gnn_forward_induced_subgraph(
    model: torch.nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor | None,
    keep_indices: torch.Tensor,
    num_nodes: int,
) -> float:
    """Evaluate model on the induced subgraph G[S] containing only kept nodes and internal edges."""
    x_sub = x[keep_indices]
    if edge_index.numel() > 0:
        remap = torch.full((num_nodes,), -1, dtype=torch.long, device=x.device)
        remap[keep_indices] = torch.arange(keep_indices.numel(), dtype=torch.long, device=x.device)
        src = remap[edge_index[0]]
        dst = remap[edge_index[1]]
        valid = (src >= 0) & (dst >= 0)
        e_sub = torch.stack((src[valid], dst[valid]), dim=0)
        ea_sub = edge_attr[valid] if edge_attr is not None else None
    else:
        e_sub = edge_index
        ea_sub = edge_attr
    with torch.inference_mode():
        return float(model(x_sub, e_sub, edge_attr=ea_sub).item())


def _security_neighborhood_masks(
    x_cpu: np.ndarray, edge_index_cpu: np.ndarray, sec_cols: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks of (direct_security_nodes, onehop_security_nodes)."""
    n = x_cpu.shape[0]
    direct = np.any(x_cpu[:, sec_cols] > 0.0, axis=1) if sec_cols else np.zeros(n, dtype=bool)
    onehop = direct.copy()
    if edge_index_cpu.size > 0 and np.any(direct):
        src, dst = edge_index_cpu[0], edge_index_cpu[1]
        hit = direct[src] | direct[dst]
        onehop[src[hit]] = True
        onehop[dst[hit]] = True
    return direct, onehop


def _deterministic_probe_nodes(
    num_nodes: int, direct_sec: np.ndarray, rng: np.random.Generator, count: int = PROBE_NODE_COUNT
) -> np.ndarray:
    """Select an APK-deterministic stratified probe set of nodes for cross-seed Spearman."""
    if num_nodes <= count:
        return np.arange(num_nodes, dtype=np.int64)
    sec_idx = np.flatnonzero(direct_sec)
    non_idx = np.flatnonzero(~direct_sec)
    n_sec = min(count // 2, sec_idx.size)
    n_non = min(count - n_sec, non_idx.size)
    n_sec = min(count - n_non, sec_idx.size)
    chosen_sec = (
        rng.choice(sec_idx, size=n_sec, replace=False) if n_sec > 0 else np.empty(0, dtype=np.int64)
    )
    chosen_non = (
        rng.choice(non_idx, size=n_non, replace=False) if n_non > 0 else np.empty(0, dtype=np.int64)
    )
    return np.sort(np.concatenate([chosen_sec, chosen_non]))


def evaluate_tier2_gnn(
    model: torch.nn.Module,
    graph: Any,
    sec_cols: list[int],
    calibrator: PlattCalibrator,
    orig_raw_logit: float,
    device: str,
    rng: np.random.Generator,
    use_edge_attr: bool = False,
    attribution_mode: str = "grad_x_input",
    ratios: tuple[float, ...] = NATIVE_SPARSITY_RATIOS,
    random_trials: int = NATIVE_RANDOM_TRIALS,
) -> dict[str, Any]:
    """Run Tier 2 native node/subgraph faithfulness evaluation on a single FCG."""
    started = perf_counter()
    orig_cal = calibrator.transform_scalar(orig_raw_logit)
    pred_class = int(orig_raw_logit >= calibrator.raw_threshold)
    orig_py = predicted_class_prob(orig_cal, pred_class)

    x_cpu = graph.x.detach().cpu().numpy()
    e_cpu = graph.edge_index.detach().cpu().numpy()
    num_nodes = int(x_cpu.shape[0])

    x_dev = graph.x.to(device)
    e_dev = graph.edge_index.to(device)
    ea_dev = graph.edge_attr.to(device) if (use_edge_attr and getattr(graph, "edge_attr", None) is not None) else None

    if attribution_mode == "grad_x_input":
        node_scores = _gnn_node_attributions_grad_x_input(model, x_dev, e_dev, ea_dev, pred_class)
        forward_passes = 1
    elif attribution_mode == "intrinsic":
        if not hasattr(model, "node_importance"):
            raise ValueError("Model does not implement intrinsic node_importance()")
        with torch.inference_mode():
            imp = model.node_importance(x_dev, e_dev, edge_attr=ea_dev, predicted_class=pred_class)
        node_scores = imp.detach().cpu().numpy().astype(np.float64)
        forward_passes = 1
    else:
        raise ValueError(f"unsupported GNN attribution_mode: {attribution_mode}")

    if node_scores.shape != (num_nodes,) or not np.isfinite(node_scores).all():
        raise ValueError("invalid or non-finite GNN node attributions")

    direct_sec, onehop_sec = _security_neighborhood_masks(x_cpu, e_cpu, sec_cols)
    probe_nodes = _deterministic_probe_nodes(num_nodes, direct_sec, rng)
    # Deterministic tie-breaking by node index.
    node_ids = np.arange(num_nodes, dtype=np.int64)
    order = np.lexsort((node_ids, -node_scores))
    random_perms = [rng.permutation(num_nodes) for _ in range(random_trials)]

    curves: list[dict[str, Any]] = []
    for ratio in ratios:
        m = max(1, min(num_nodes, int(round(ratio * num_nodes))))
        top_nodes = order[:m]
        top_t = torch.from_numpy(top_nodes).to(device=device, dtype=torch.long)
        rm_mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
        rm_mask[top_t] = True

        del_logit = _gnn_forward_deleted_nodes(model, x_dev, e_dev, ea_dev, rm_mask)
        keep_logit = _gnn_forward_induced_subgraph(model, x_dev, e_dev, ea_dev, top_t, num_nodes)
        forward_passes += 2

        del_cal = calibrator.transform_scalar(del_logit)
        fid_pos = orig_py - predicted_class_prob(del_cal, pred_class)
        fid_neg_signed = orig_py - predicted_class_prob(calibrator.transform_scalar(keep_logit), pred_class)
        fid_neg = max(0.0, fid_neg_signed)
        c_score = float(characterisation_score(fid_pos, fid_neg))
        flipped = int((del_logit >= calibrator.raw_threshold) != (pred_class == 1))

        rand_fp, rand_fn, rand_fn_signed, rand_c, rand_flip, rand_del_cals = [], [], [], [], [], []
        for perm in random_perms:
            r_nodes = perm[:m]
            r_t = torch.from_numpy(r_nodes).to(device=device, dtype=torch.long)
            r_rm = torch.zeros(num_nodes, dtype=torch.bool, device=device)
            r_rm[r_t] = True
            r_del_logit = _gnn_forward_deleted_nodes(model, x_dev, e_dev, ea_dev, r_rm)
            r_keep_logit = _gnn_forward_induced_subgraph(model, x_dev, e_dev, ea_dev, r_t, num_nodes)
            forward_passes += 2
            r_del_cal = calibrator.transform_scalar(r_del_logit)
            fp = orig_py - predicted_class_prob(r_del_cal, pred_class)
            fns = orig_py - predicted_class_prob(calibrator.transform_scalar(r_keep_logit), pred_class)
            fn = max(0.0, fns)
            rand_fp.append(fp)
            rand_fn.append(fn)
            rand_fn_signed.append(fns)
            rand_c.append(float(characterisation_score(fp, fn)))
            rand_flip.append(int((r_del_logit >= calibrator.raw_threshold) != (pred_class == 1)))
            rand_del_cals.append(r_del_cal)

        curves.append(
            {
                "ratio": float(ratio),
                "k_units": int(m),
                "fid_pos": float(fid_pos),
                "fid_neg": float(fid_neg),
                "fid_neg_signed": float(fid_neg_signed),
                "c_score": c_score,
                "flipped": flipped,
                "cal_prob_after_top_deletion": float(del_cal),
                "cal_prob_after_random_deletion": float(np.mean(rand_del_cals)),
                "random_fid_pos": float(np.mean(rand_fp)),
                "random_fid_neg": float(np.mean(rand_fn)),
                "random_fid_neg_signed": float(np.mean(rand_fn_signed)),
                "random_c_score": float(np.mean(rand_c)),
                "random_flipped": float(np.mean(rand_flip)),
                "direct_security_ratio": float(direct_sec[top_nodes].mean()),
                "onehop_security_ratio": float(onehop_sec[top_nodes].mean()),
                "graph_direct_security_base_rate": float(direct_sec.mean()),
            }
        )

    top_k = min(TOP_RECORD_K, num_nodes)
    top_k_nodes = order[:top_k]
    return {
        "method": attribution_mode,
        "n_active_units": num_nodes,
        "curves": curves,
        "top_unit_ids": [int(i) for i in top_k_nodes],
        "top_unit_scores": [float(node_scores[i]) for i in top_k_nodes],
        "probe_node_ids": [int(i) for i in probe_nodes],
        "probe_node_scores": [float(node_scores[i]) for i in probe_nodes],
        "forward_passes": forward_passes,
        "seconds": perf_counter() - started,
    }
