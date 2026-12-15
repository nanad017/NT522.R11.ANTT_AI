"""Fixed-recipe evidence readouts and width-matched control."""
from ..models.evidence_gcn import EvidenceGCN
from ..xai.tier1_concepts import ACTIVE_SECURITY_CONCEPTS
from .fast_gnn import build_common_gnn

VARIANTS = ("gcn_mean", "gcn_top", "gcn_concept", "gcn_concept48", "gcn48",
            "gcn_concept32", "gcn32", "gcn_concept_mean", "gcn_concept01", "gcn_concept10")


def evidence_hooks(kind, cfg, method):
    cfg["hidden_dim"] = method["hidden_dim"]

    def build(name, cache, recipe):
        if name in ("gcn48", "gcn32"):
            return build_common_gnn("gcn", cache, recipe)
        names = cache.meta["feature_names"]
        indices = [names.index("security." + c) for c in ACTIVE_SECURITY_CONCEPTS] if method["concepts"] else []
        config = {key: recipe[key] for key in ("hidden_dim", "layers", "dropout", "add_self_loops")}
        config.update(input_dim=len(names), kind="gcn", concept_indices=indices,
                      top_fraction=method["top_fraction"], mean_weight=method["mean_weight"])
        return EvidenceGCN(**config), config

    return dict(build=build, method_config=method, edge_use=False,
                architecture="common_gnn" if kind in ("gcn48", "gcn32") else "evidence_gcn")
