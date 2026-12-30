"""Round-18 validation experiments for message-normalized GIN, lighter node consistency, and B2."""
from __future__ import annotations

from ..models.residual_gcn import ResidualGCN
from ..xai.tier1_concepts import ACTIVE_SECURITY_CONCEPTS
from .fast_gnn import build_common_gnn
from .fpr_fixed import PairLoss
from .node_consistency import paired_hooks
from .transfer_fixed import double_forward

# (backbone, residual, two_views, rank_weight, node_weight)
SPECS: dict[str, tuple[str, bool, bool, float, float]] = {
    # Direction 2: message-normalization hypothesis (GIN with mean aggregation)
    "hc18_gin_mean": ("gin_mean", False, False, 0.0, 0.0),
    "hc18_gin_mean_double": ("gin_mean", False, True, 0.0, 0.0),
    "hc18_gin_mean_consistent": ("gin_mean", False, True, 0.0, 0.05),
    # Direction 3: lighter node consistency (no hard ranking) on GAT & GraphSAGE
    "hc18_gat_consistent_w001": ("gat", False, True, 0.0, 0.01),
    "hc18_gat_consistent_w002": ("gat", False, True, 0.0, 0.02),
    "hc18_graphsage_consistent_w001": ("graphsage", False, True, 0.0, 0.01),
    "hc18_graphsage_consistent_w002": ("graphsage", False, True, 0.0, 0.02),
    # Direction 4: lighter node consistency on B2 (CoRe-GCN, alpha=0.20), with & without hard ranking
    "hc18_b2_consistent_w001": ("gcn", True, True, 0.0, 0.01),
    "hc18_b2_consistent_w002": ("gcn", True, True, 0.0, 0.02),
    "hc18_b2_hard_consistent_w001": ("gcn", True, True, 0.1, 0.01),
    "hc18_b2_hard_consistent_w002": ("gcn", True, True, 0.1, 0.02),
}


def method_config(kind: str) -> dict:
    backbone, residual, two, rank_w, node_w = SPECS[kind]
    cfg = {
        "backbone": backbone,
        "residual": residual,
        "sampling": "hard" if rank_w else "none",
        "tail_fraction": 0.05 if rank_w else 0.0,
        "pairs_per_epoch": 128 if rank_w else 0,
        "two_views": two,
        "rank_weight": rank_w,
        "node_weight": node_w,
    }
    if residual:
        cfg["residual_scale"] = 0.20
        cfg["residual_bound"] = 0.0
    return cfg


def hardcons_hooks(kind: str, cfg: dict) -> dict:
    method = method_config(kind)
    backbone = method["backbone"]
    residual = method["residual"]
    cfg["predict_splits"] = ["train", "validation"]
    pairs = PairLoss(method) if method["rank_weight"] else None

    def build(name, cache, recipe):
        if pairs is not None:
            pairs.prepare(cache)
        if not residual:
            return build_common_gnn(backbone, cache, recipe)
        names = cache.meta["feature_names"]
        indices = [names.index("security." + c) for c in ACTIVE_SECURITY_CONCEPTS]
        config = {key: recipe[key] for key in ("hidden_dim", "layers", "dropout", "add_self_loops")}
        config.update(
            input_dim=len(names),
            kind="gcn",
            concept_indices=indices,
            residual_scale=float(method["residual_scale"]),
        )
        return ResidualGCN(**config), config

    if pairs is not None:
        hooks = pairs.hooks()
    elif method["two_views"] and method["node_weight"]:
        hooks = paired_hooks(method["node_weight"])
    elif method["two_views"]:
        hooks = {**paired_hooks(0.0), "forward": double_forward}
    else:
        hooks = {}

    return {
        "build": build,
        "method_config": method,
        "edge_use": backbone == "gine",
        "architecture": "residual_gcn" if residual else "common_gnn",
        **hooks,
    }
