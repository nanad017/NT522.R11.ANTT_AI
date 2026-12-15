"""Factorial residual and within-batch size ranking experiments."""
import torch
from torch.nn.functional import softplus

from ..models.residual_gcn import ResidualGCN
from ..xai.tier1_concepts import ACTIVE_SECURITY_CONCEPTS
from .fast_gnn import build_common_gnn

BOUNDED_VARIANTS = (
    "gcn_res64_s01", "gcn_res64_s02", "gcn_res64_s035",
    "gcn_res64_b10", "gcn_res64_b20", "gcn_res48_b15",
)
VARIANTS = tuple(f"gcn_{mode}{width}" for width in (64, 48, 32) for mode in ("res", "rank", "both")) + BOUNDED_VARIANTS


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

    def build(name, cache, recipe):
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

    weight = method["rank_weight"]
    return dict(build=build, method_config=method, edge_use=False,
                extra_loss=SizeRanking(weight) if weight else None,
                architecture="residual_gcn" if method["residual"] else "common_gnn")
