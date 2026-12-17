"""Factorial residual and within-batch size ranking experiments."""
import torch
from torch.nn.functional import softplus

from ..models.residual_gcn import ResidualGCN
from ..xai.tier1_concepts import ACTIVE_SECURITY_CONCEPTS
from .recall_fixed import RecallLoss
from .fast_gnn import build_common_gnn

FPR_VARIANTS = tuple(f"gcn_fpr_{mode}_{view}" for mode in ("hard", "random")
                     for view in ("single", "double", "consistent"))
NODE_VARIANTS = ("gcn_node_control", "gcn_node_consistency")
RECALL_VARIANTS = tuple(
    f"gcn_{scale}_{mode}" for scale in ("s02", "s035")
    for mode in ("sqrt", "dro", "memory", "sqrt_memory", "dro_memory")
)
BOUNDED_VARIANTS = (
    "gcn_res64_s01", "gcn_res64_s02", "gcn_res64_s035",
    "gcn_res64_b10", "gcn_res64_b20", "gcn_res48_b15",
)
VARIANTS = tuple(f"gcn_{mode}{width}" for width in (64, 48, 32) for mode in ("res", "rank", "both")) + BOUNDED_VARIANTS + RECALL_VARIANTS + NODE_VARIANTS + FPR_VARIANTS


class SizeRanking:
    def __init__(self, weight):
        self.weight = weight
        self.epoch = None

    def __call__(self, model, t, logits, epoch):
        if self.epoch != epoch:
            self.epoch = epoch
            self.pairs = self.batches = self.total = 0
        self.total += 1
        if logits.numel() < 2:
            return logits.new_zeros(())
        bins = torch.bincount(t["batch"]).double().log2().floor()
        y = t["y"].bool()
        pos, neg = ((bins[:, None] == bins) & y[:, None] & ~y).nonzero(as_tuple=True)
        if not pos.numel():
            return logits.new_zeros(())
        self.pairs += pos.numel()
        self.batches += 1
        return self.weight * softplus(logits[neg] - logits[pos]).mean()

    def epoch_stats(self):
        return dict(rank_pairs=self.pairs, rank_batches=self.batches, total_batches=self.total)


def residual_hooks(kind, cfg, method):
    cfg["hidden_dim"] = method["hidden_dim"]

    recall = RecallLoss(method) if kind in RECALL_VARIANTS else None

    if kind in FPR_VARIANTS:
        from .fpr_fixed import PairLoss
        pairs = PairLoss(method)
        cfg["predict_splits"] = ["train", "validation"]

    def build(name, cache, recipe):
        if kind in FPR_VARIANTS:
            pairs.prepare(cache)
        if recall:
            recall.prepare(cache)
        if not method["residual"]:
            return build_common_gnn("gcn", cache, recipe)
        names = cache.meta["feature_names"]
        indices = [names.index("security." + c) for c in ACTIVE_SECURITY_CONCEPTS]
        config = {key: recipe[key] for key in ("hidden_dim", "layers", "dropout", "add_self_loops")}
        config.update(input_dim=len(names), kind="gcn", concept_indices=indices)
        if method.get("residual_scale", 1.0) != 1.0:
            config["residual_scale"] = float(method["residual_scale"])
        if method.get("residual_bound", 0.0) > 0.0:
            config["residual_bound"] = float(method["residual_bound"])
        return ResidualGCN(**config), config

    if kind in FPR_VARIANTS:
        return dict(build=build, method_config=method, edge_use=False, architecture="residual_gcn",
                    **pairs.hooks())
    if kind in NODE_VARIANTS:
        from .node_consistency import paired_hooks

        cfg["predict_splits"] = ["train", "validation"]
        return dict(build=build, method_config=method, edge_use=False, architecture="residual_gcn",
                    **paired_hooks(method["node_weight"]))

    weight = method["rank_weight"]
    return dict(build=build, method_config=method, edge_use=False,
                main_loss=recall.main_loss if recall else None,
                extra_loss=recall or (SizeRanking(weight) if weight else None),
                architecture="residual_gcn" if method["residual"] else "common_gnn")
