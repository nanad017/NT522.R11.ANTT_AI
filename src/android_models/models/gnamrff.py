"""Sparse FCG adaptation of the G-NAMRFF graph classifier."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import get_laplacian


class GNAMRFF(nn.Module):
    def __init__(self, input_dim: int, rff_dim: int = 100, filter_terms: int = 5) -> None:
        super().__init__()
        self.register_buffer("frequencies", torch.randn(rff_dim))
        self.register_buffer("phases", torch.rand(rff_dim) * (2 * math.pi))
        self.coefficients = nn.Parameter(torch.randn(filter_terms))
        self.weight = nn.Parameter(torch.randn(input_dim, rff_dim) / math.sqrt(input_dim))
        self.bias = nn.Parameter(torch.zeros(input_dim))

    def graph_filter(self, x, edge_index):
        n = x.shape[0]
        indices, values = get_laplacian(edge_index, normalization="sym", dtype=x.dtype, num_nodes=n)
        laplacian = torch.sparse_coo_tensor(indices, values, (n, n)).coalesce()
        power = x
        filtered = self.coefficients[0] * x
        for coefficient in self.coefficients[1:]:
            # The original dense adjacency uses the source as row index. Keep L @ X in that orientation.
            power = torch.sparse.mm(laplacian, power)
            filtered = filtered + coefficient * power
        return filtered

    def _block_score(self, x, weight, bias):
        basis = torch.cos(x.unsqueeze(-1) * self.frequencies + self.phases)
        return (basis * weight).sum(dim=(1, 2)) * math.sqrt(2.0 / self.frequencies.numel()) + bias.sum()

    def node_scores(self, x, edge_index):
        filtered = self.graph_filter(x, edge_index)
        chunk = max(1, min(16, 4_000_000 // (x.shape[0] * self.frequencies.numel())))
        scores = x.new_zeros(x.shape[0])
        for start in range(0, filtered.shape[1], chunk):
            group = slice(start, start + chunk)
            args = (filtered[:, group], self.weight[group], self.bias[group])
            if torch.is_grad_enabled():
                scores = scores + checkpoint(self._block_score, *args, use_reentrant=False)
            else:
                scores = scores + self._block_score(*args)
        return scores

    def forward(self, x, edge_index, batch=None, edge_attr=None):
        if batch is None:
            batch = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        return global_mean_pool(self.node_scores(x, edge_index), batch)

    def node_importance(self, x, edge_index, *, edge_attr=None, predicted_class=1):
        scores = self.node_scores(x, edge_index)
        return scores if predicted_class else -scores
