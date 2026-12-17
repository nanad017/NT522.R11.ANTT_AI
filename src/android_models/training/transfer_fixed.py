"""Validation-only transfer of the FPR-17 loss to unmodified common GNNs."""

import torch

from .fast_gnn import build_common_gnn, common_forward
from .fpr_fixed import PairLoss
from .node_consistency import paired_hooks

BACKBONES = ("gcn", "gat", "gin", "gine", "graphsage")
# Extra BCE view, hard pair ranking, signed contribution consistency.
TREATMENTS = {
    "double": (True, False, False),
    "hard_single": (False, True, False),
    "consistent": (True, False, True),
    "hard_double": (True, True, False),
    "hard_consistent": (True, True, True),
}
VARIANTS = {f"transfer_{b}_{t}": (b, t) for b in BACKBONES for t in TREATMENTS}


def method_config(kind):
    backbone, treatment = VARIANTS[kind]
    two, rank, consistent = TREATMENTS[treatment]
    return {
        "backbone": backbone,
        "treatment": treatment,
        "sampling": "hard" if rank else "none",
        "tail_fraction": 0.05 if rank else 0.0,
        "pairs_per_epoch": 128 if rank else 0,
        "two_views": two,
        "rank_weight": 0.1 if rank else 0.0,
        "node_weight": 0.05 if consistent else 0.0,
    }


def double_forward(model, t):
    first = common_forward(model, t)
    if not model.training:
        return first
    return torch.stack((first, common_forward(model, t))), first.new_zeros(())


def transfer_hooks(kind, cfg):
    method = method_config(kind)
    backbone = method["backbone"]
    cfg["predict_splits"] = ["train", "validation"]
    pairs = PairLoss(method) if method["rank_weight"] else None

    def build(name, cache, recipe):
        if pairs is not None:
            pairs.prepare(cache)
        return build_common_gnn(backbone, cache, recipe)

    hooks = pairs.hooks() if pairs is not None else paired_hooks(method["node_weight"])
    if method["two_views"] and not method["node_weight"]:
        hooks["forward"] = double_forward
    return {"build": build, "method_config": method, "edge_use": backbone == "gine", **hooks}
