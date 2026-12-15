"""GCN readouts for fixed-epoch FCG ablations. Evidence is in raw logit units."""
from __future__ import annotations

import math

import torch
from torch import nn

from .common_gnn import CommonGNN


class EvidenceGCN(CommonGNN):
    def __init__(self, *, concept_indices, top_fraction, mean_weight, **encoder):
        super().__init__(**encoder)
        if self.kind != "gcn" or not 0 <= top_fraction <= 1 or not 0 <= mean_weight <= 1:
            raise ValueError("Invalid evidence readout")
        if not top_fraction and mean_weight != 1:
            raise ValueError("Mean-only pooling requires unit weight")
        self.top_fraction = top_fraction
        self.mean_weight = mean_weight
        self.classifier = nn.Linear(encoder["hidden_dim"], 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(()))
        self.register_buffer("columns", torch.tensor(concept_indices, dtype=torch.long))
        self.concept = nn.Linear(len(concept_indices), 1, bias=False) if concept_indices else None
        if self.concept is not None:
            nn.init.zeros_(self.concept.weight)

    def _contributions(self, scores):
        n = scores.numel()
        if not n or not self.top_fraction:
            return scores / max(n, 1)
        k = math.ceil(n * self.top_fraction)
        magnitude = scores.detach().abs()
        cutoff = magnitude.topk(k, sorted=False).values.min()
        above = magnitude > cutoff
        tied = magnitude == cutoff
        # Split the remaining mass equally across boundary ties, independent of node order.
        selected = above.float() + tied.float() * ((k - above.sum()) / tied.sum().clamp_min(1))
        return scores * (self.mean_weight / n + (1 - self.mean_weight) * selected / k)

    def scores(self, x, edge_index):
        scores = self.classifier(self.encode(x, edge_index)).flatten()
        if self.concept is not None:
            scores = scores + self.concept(x.index_select(1, self.columns)).flatten()
        return scores

    def evidence(self, x, edge_index):
        return self._contributions(self.scores(x, edge_index))

    def forward(self, x, edge_index, batch=None, edge_attr=None):
        scores = self.scores(x, edge_index)
        if batch is None:
            return self._contributions(scores).sum().reshape(1) + self.bias
        if not torch.all(batch[1:] >= batch[:-1]):
            scores = scores[batch.argsort()]
        # Same reduction as single-APK inference even on very large FCGs.
        parts = scores.split(batch.bincount().tolist())
        return torch.stack([self._contributions(s).sum() for s in parts]) + self.bias

    def node_importance(self, x, edge_index, *, edge_attr=None, predicted_class=1):
        return self.evidence(x, edge_index) * (1 if predicted_class else -1)

    def architecture(self):
        return {**super().architecture(), "readout": "signed_node_evidence",
                "top_fraction": self.top_fraction, "mean_weight": self.mean_weight,
                "concept_indices": self.columns.tolist()}
