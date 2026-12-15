"""Fixed-epoch GSAT-GINE training with the common detection objective and an information penalty."""

from __future__ import annotations

from ..models.gsat_gine import GSATGINE
from .concept_fixed import _gsat_kl
from .fast_gnn import build_common_gnn

METHOD = {"temperature": 1.0, "info_weight": 1.0, "prior_start": 0.9, "prior_end": 0.5}


def gsat_hooks(epochs: int, *, self_consistency: bool = False, dual_channel: bool = False):
    if self_consistency and dual_channel:
        raise ValueError("SC and Dual-Channel are separate comparisons")
    sc_epochs = min(4, epochs) if self_consistency else 0
    def build(kind, cache, cfg):
        _, config = build_common_gnn("gine", cache, cfg)
        config["temperature"] = METHOD["temperature"]
        if dual_channel:
            from ..models.dual_channel_gnn import DualChannelGINE

            return DualChannelGINE(**config), config
        return GSATGINE(**config), config

    def forward(model, batch):
        add_embeddings = model.training and self_consistency
        logits, attention, *embeddings = model.classify(
            batch["x"], batch["edge_index"], batch["batch"], batch["edge_attr"],
            return_embeddings=add_embeddings,
        )
        if model.training:
            model.training_attention = attention
            if add_embeddings:
                model.training_embeddings = embeddings[0]
        return logits

    def extra_loss(model, batch, logits, epoch):
        fraction = epoch / max(epochs - 1, 1)
        prior = METHOD["prior_start"] + fraction * (METHOD["prior_end"] - METHOD["prior_start"])
        loss = METHOD["info_weight"] * _gsat_kl(model.__dict__.pop("training_attention"), prior)
        if self_consistency:
            embeddings = model.__dict__.pop("training_embeddings")
            if epoch >= epochs - sc_epochs:
                loss = loss + model.consistency_loss(embeddings, batch["edge_index"])
        return loss

    return {"build": build, "forward": forward, "extra_loss": extra_loss,
            "architecture": "dual_channel_gine" if dual_channel else "gsat_gine",
            "method_config": {**METHOD, "sc_epochs": sc_epochs}}
