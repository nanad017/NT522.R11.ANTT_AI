"""Adapt G-NAMRFF to the common fixed-epoch baseline pipeline."""

from ..models.gnamrff import GNAMRFF
from .fast_gnn import common_forward


def gnam_hooks():
    def build(kind, cache, cfg):
        config = {"input_dim": len(cache.meta["feature_names"]), "rff_dim": 100, "filter_terms": 5}
        return GNAMRFF(**config), config

    return {"build": build, "forward": common_forward, "architecture": "gnamrff", "edge_use": False}
