"""Tier 2 XAI v2: Native full-input explainability for ML (SHAP/Linear) and GNN (Node/Subgraph).

Uses matched sparsity ratios r in {5%, 10%, 20%} so classical ML (active features) and
FCG GNNs (graph nodes / induced subgraphs) are evaluated with identical faithfulness,
sufficiency, characterisation, decision-flip, and cross-seed stability metrics.

References:
- Lundberg & Lee (2017), Lundberg et al. (2020): SHAP & Exact TreeSHAP.
- Amara et al. (2022): GraphFramEx (LoG 2022) — Fidelity+, Fidelity-, Characterisation Score.
- Sundararajan et al. (2017) / Shrikumar et al. (2017): Gradient x Input attribution.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np
import torch
from scipy import sparse

from .calibration import PlattCalibrator
from .metrics import characterisation_score, predicted_class_prob

NATIVE_SPARSITY_RATIOS: tuple[float, ...] = (0.05, 0.10, 0.20)
NATIVE_RANDOM_TRIALS = 5
TOP_RECORD_K = 100
PROBE_NODE_COUNT = 256


def prepare_ml_explainer(model: Any, kind: str) -> dict[str, Any]:
    """Precompute reusable structures for fast native ML attribution."""
    if kind == "linear_svm":
        scaler = model.named_steps["scale"]
        weights = np.asarray(model.named_steps["classifier"].coef_, dtype=np.float64).ravel()
        return {"kind": kind, "scaler": scaler, "weights": weights}
    if kind == "xgboost":
        return {"kind": kind, "booster": model.get_booster()}
    if kind == "random_forest":
        trees = []
        for est in model.estimators_:
            tree = est.tree_
            totals = tree.value[:, 0, :].sum(axis=1)
            probs = np.divide(
                tree.value[:, 0, 1], totals, out=np.zeros_like(totals), where=totals > 0
            )
            trees.append((tree.children_left, tree.children_right, tree.feature, tree.threshold, probs))
        return {"kind": kind, "trees": trees, "n_trees": len(trees)}
    raise ValueError(f"unsupported classical kind for Tier 2 native explainer: {kind}")


def _ml_native_attributions_on_active(
    explainer_ctx: dict[str, Any], row: sparse.csr_matrix, pred_class: int
) -> tuple[np.ndarray, np.ndarray, str]:
    """Return (active_feature_indices, predicted_class_aligned_attributions, method_name)."""
    kind = explainer_ctx["kind"]
    sign = 1.0 if int(pred_class) == 1 else -1.0
    active_idx = np.asarray(row.indices, dtype=np.int64)
    if active_idx.size == 0:
        return active_idx, np.empty(0, dtype=np.float64), f"{kind}_empty"

    if kind == "linear_svm":
        scaled = explainer_ctx["scaler"].transform(row)
        weights = explainer_ctx["weights"]
        # Match indices directly on scaled row (MaxAbsScaler preserves sparsity indices).
        contrib = sign * (scaled.data * weights[scaled.indices])
        return np.asarray(scaled.indices, dtype=np.int64), np.asarray(contrib, dtype=np.float64), "exact_linear_contrib"

    if kind == "xgboost":
        import xgboost as xgb

        full_shap = explainer_ctx["booster"].predict(xgb.DMatrix(row), pred_contribs=True)[0, :-1]
        contrib = sign * np.asarray(full_shap[active_idx], dtype=np.float64)
        return active_idx, contrib, "exact_treeshap"

    if kind == "random_forest":
        row_dict = dict(zip(active_idx.tolist(), row.data.tolist(), strict=True))
        contribs: dict[int, float] = {}
        inv_n = 1.0 / explainer_ctx["n_trees"]
        for left, right, feat_arr, thr_arr, probs in explainer_ctx["trees"]:
            node = 0
            while left[node] != -1:
                feat = int(feat_arr[node])
                nxt = int(left[node] if row_dict.get(feat, 0.0) <= float(thr_arr[node]) else right[node])
                contribs[feat] = contribs.get(feat, 0.0) + (float(probs[nxt]) - float(probs[node])) * inv_n
                node = nxt
        contrib = sign * np.asarray([contribs.get(int(idx), 0.0) for idx in active_idx], dtype=np.float64)
        return active_idx, contrib, "exact_tree_path_saabas"

    raise ValueError(f"unsupported classical kind: {kind}")


def _ml_score_masked_batch(
    model: Any, kind: str, row: sparse.csr_matrix, zero_masks: list[np.ndarray]
) -> list[float]:
    from ..models.classical import model_scores

    rows = []
    for zero_mask_bool in zero_masks:
        masked = row.copy()
        # Keep CSR indices intact for XGBoost (avoid triggering missing-value branch).
        masked.data[zero_mask_bool] = 0.0
        rows.append(masked)
    batch = sparse.vstack(rows, format="csr")
    return [float(v) for v in model_scores(model, kind, batch)[0]]


def _feature_family(name: str) -> str:
    if name.startswith("security.concept::"):
        return "security"
    if name.startswith("opcode"):
        return "opcode"
    if name.startswith("graph.fcg."):
        return "graph_structure"
    if name.startswith("manifest."):
        return "manifest"
    if name.startswith("api."):
        return "api"
    return "other"


def evaluate_tier2_ml(
    model: Any,
    kind: str,
    explainer_ctx: dict[str, Any],
    row: sparse.csr_matrix,
    feature_names: list[str],
    calibrator: PlattCalibrator,
    orig_raw: float,
    rng: np.random.Generator,
    ratios: tuple[float, ...] = NATIVE_SPARSITY_RATIOS,
    random_trials: int = NATIVE_RANDOM_TRIALS,
) -> dict[str, Any]:
    """Run Tier 2 native feature-level faithfulness on a single APK for classical ML."""
    started = perf_counter()
    orig_cal = calibrator.transform_scalar(orig_raw)
    pred_class = int(orig_raw >= calibrator.raw_threshold)
    orig_py = predicted_class_prob(orig_cal, pred_class)

    active_idx, attrs, method = _ml_native_attributions_on_active(explainer_ctx, row, pred_class)
    n_active = int(active_idx.size)
    if n_active == 0:
        return {
            "method": method,
            "n_active_units": 0,
            "curves": [],
            "top_unit_ids": [],
            "top_unit_scores": [],
            "forward_passes": 0,
            "seconds": perf_counter() - started,
        }

    # Deterministic tie-breaking by feature index.
    order = np.lexsort((active_idx, -attrs))
    random_perms = [rng.permutation(n_active) for _ in range(random_trials)]

    # Build all deletion/sufficiency masks across all ratios & random trials and score in ONE batch.
    all_masks: list[np.ndarray] = []
    layout: list[tuple[float, int, np.ndarray, int]] = []
    for ratio in ratios:
        m = max(1, min(n_active, int(round(ratio * n_active))))
        top_pos = order[:m]
        start_idx = len(all_masks)
        del_mask = np.zeros(n_active, dtype=bool)
        del_mask[top_pos] = True
        all_masks.append(del_mask)
        all_masks.append(~del_mask)
        for perm in random_perms:
            r_del = np.zeros(n_active, dtype=bool)
            r_del[perm[:m]] = True
            all_masks.append(r_del)
            all_masks.append(~r_del)
        layout.append((float(ratio), int(m), top_pos, start_idx))

    all_raw = _ml_score_masked_batch(model, kind, row, all_masks)
    forward_passes = 1
    curves: list[dict[str, Any]] = []
    for ratio, m, top_pos, start_idx in layout:
        del_raw = all_raw[start_idx]
        keep_raw = all_raw[start_idx + 1]
        del_cal = calibrator.transform_scalar(del_raw)
        fid_pos = orig_py - predicted_class_prob(del_cal, pred_class)
        fid_neg_signed = orig_py - predicted_class_prob(calibrator.transform_scalar(keep_raw), pred_class)
        fid_neg = max(0.0, fid_neg_signed)
        c_score = float(characterisation_score(fid_pos, fid_neg))
        flipped = int((del_raw >= calibrator.raw_threshold) != (pred_class == 1))

        rand_fp, rand_fn, rand_fn_signed, rand_c, rand_flip, rand_del_cals = [], [], [], [], [], []
        for t in range(len(random_perms)):
            r_del_raw = all_raw[start_idx + 2 + 2 * t]
            r_keep_raw = all_raw[start_idx + 3 + 2 * t]
            r_del_cal = calibrator.transform_scalar(r_del_raw)
            fp = orig_py - predicted_class_prob(r_del_cal, pred_class)
            fns = orig_py - predicted_class_prob(calibrator.transform_scalar(r_keep_raw), pred_class)
            fn = max(0.0, fns)
            rand_fp.append(fp)
            rand_fn.append(fn)
            rand_fn_signed.append(fns)
            rand_c.append(float(characterisation_score(fp, fn)))
            rand_flip.append(int((r_del_raw >= calibrator.raw_threshold) != (pred_class == 1)))
            rand_del_cals.append(r_del_cal)

        # Track semantic family breakdown of top-r% active features.
        top_feat_ids = active_idx[top_pos]
        fam_counts: dict[str, int] = {}
        for fid in top_feat_ids:
            fam = _feature_family(feature_names[int(fid)])
            fam_counts[fam] = fam_counts.get(fam, 0) + 1
        fam_ratios = {k: v / m for k, v in fam_counts.items()}

        curves.append(
            {
                "ratio": ratio,
                "k_units": m,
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
                "family_ratios": fam_ratios,
            }
        )

    top_k = min(TOP_RECORD_K, n_active)
    top_k_pos = order[:top_k]
    return {
        "method": method,
        "n_active_units": n_active,
        "curves": curves,
        "top_unit_ids": [int(active_idx[p]) for p in top_k_pos],
        "top_unit_scores": [float(attrs[p]) for p in top_k_pos],
        "forward_passes": forward_passes,
        "seconds": perf_counter() - started,
    }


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
