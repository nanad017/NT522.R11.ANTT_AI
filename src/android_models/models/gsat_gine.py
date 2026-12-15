"""Node-gated GSAT adapted to the project's directed GINE backbone (Miao et al., 2022)."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .common_gnn import CommonGNN


class GSATGINE(CommonGNN):
    def __init__(self, *, temperature: float = 1.0, **backbone_config) -> None:
        super().__init__(**backbone_config)
        if self.kind != "gine" or temperature <= 0:
            raise ValueError("GSAT-GINE requires a GINE backbone and positive temperature")
        self.temperature = temperature
        width = backbone_config["hidden_dim"]
        self.extractor = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.ReLU(),
            nn.Dropout(backbone_config["dropout"]),
            nn.Linear(2 * width, width),
            nn.ReLU(),
            nn.Linear(width, 1),
        )

    def _attention_logits(self, x, edge_index, edge_attr):
        return self.extractor(self.encode(x, edge_index, edge_attr)).squeeze(-1)

    def node_importance(self, x, edge_index, *, edge_attr, predicted_class=None):
        return self._attention_logits(x, edge_index, edge_attr).sigmoid()

    def classify(self, x, edge_index, batch, edge_attr, *, return_embeddings=False):
        original_embedding = self.encode(x, edge_index, edge_attr)
        attention_logits = self.extractor(original_embedding).squeeze(-1)
        if self.training:
            noise = torch.rand_like(attention_logits).clamp(1e-6, 1 - 1e-6)
            attention = ((attention_logits + torch.logit(noise)) / self.temperature).sigmoid()
        else:
            attention = attention_logits.sigmoid()
        src, dst = edge_index
        edge_gate = (attention[src] * attention[dst]).unsqueeze(-1)
        for conv, norm in zip(self.convs, self.norms, strict=True):
            # Same GINE update as the common backbone, with the GSAT mask on each directed message.
            messages = F.relu(x[src] + conv.lin(edge_attr)) * edge_gate
            aggregated = torch.zeros_like(x).index_add_(0, dst, messages)
            x = self.dropout(F.relu(norm(conv.nn(aggregated + (1 + conv.eps) * x))))
        logits = self.readout(x, batch)
        if return_embeddings:
            return logits, attention, (original_embedding.detach(), x.detach())
        return logits, attention

    def consistency_loss(self, embeddings, edge_index):
        src, dst = edge_index
        original, masked = (self.extractor(embedding).squeeze(-1).sigmoid() for embedding in embeddings)
        if src.numel() == 0:
            return original.sum() * 0
        return (original[src] * original[dst] - masked[src] * masked[dst]).abs().mean()

    def forward(self, x, edge_index, batch=None, edge_attr=None):
        if batch is None:
            batch = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        return self.classify(x, edge_index, batch, edge_attr)[0]
