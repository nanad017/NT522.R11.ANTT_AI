"""Dual-Channel GSAT adaptation with a global FCG readout and concept-aware combiner."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import global_mean_pool

from .gsat_gine import GSATGINE


class DualChannelGINE(GSATGINE):
    def __init__(self, *, side_temperature: float = 0.5, combiner_temperature: float = 1.0, **backbone_config):
        super().__init__(**backbone_config)
        self.side_temperature = side_temperature
        self.combiner_temperature = combiner_temperature
        self.side_channel = nn.Linear(backbone_config["input_dim"], 2)
        self.concept_map = nn.Linear(4, 20, bias=False)
        self.combiner = nn.Sequential(nn.LeakyReLU(), nn.Linear(20, 20), nn.LeakyReLU(), nn.Linear(20, 1))

    def classify(self, x, edge_index, batch, edge_attr, *, return_embeddings=False):
        topology_logit, attention = super().classify(x, edge_index, batch, edge_attr)
        topology_scores = torch.stack((-topology_logit, topology_logit), dim=-1)
        global_scores = self.side_channel(global_mean_pool(x, batch))
        concepts = torch.cat((topology_scores, global_scores), dim=-1).div(self.side_temperature).sigmoid()
        relevance = (self.concept_map.weight.abs().sum(dim=0) / self.combiner_temperature).softmax(dim=0)
        logits = self.combiner(F.linear(concepts * relevance, self.concept_map.weight)).squeeze(-1)
        return logits, attention
