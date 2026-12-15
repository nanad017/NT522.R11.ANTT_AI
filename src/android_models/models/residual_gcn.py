"""GCN with a zero-initialized linear residual over contextual concept means."""
import torch
from torch import nn
from torch_geometric.nn import global_add_pool

from .common_gnn import CommonGNN


class ResidualGCN(CommonGNN):
    def __init__(self, *, concept_indices, residual_scale=1.0, residual_bound=0.0, **encoder):
        super().__init__(**encoder)
        self.register_buffer("columns", torch.tensor(concept_indices, dtype=torch.long))
        self.weights = nn.Parameter(torch.zeros(len(concept_indices), encoder["hidden_dim"]))
        self.residual_scale = float(residual_scale)
        self.residual_bound = float(residual_bound)

    def _shape_residual(self, raw_residual):
        scaled = self.residual_scale * raw_residual
        if self.residual_bound > 0.0:
            return self.residual_bound * torch.tanh(scaled / self.residual_bound)
        return scaled

    def residual_nodes(self, x, h, batch):
        present = x.index_select(1, self.columns)
        counts = global_add_pool(present, batch).clamp_min(1)
        return ((present / counts[batch]) * (h @ self.weights.T)).sum(1)

    def components(self, x, edge_index, batch=None):
        if batch is None:
            batch = x.new_zeros(len(x), dtype=torch.long)
        h = self.encode(x, edge_index)
        nodes = self.residual_nodes(x, h, batch)
        raw_res = global_add_pool(nodes[:, None], batch).flatten()
        return self.readout(h, batch), self._shape_residual(raw_res)

    def forward(self, x, edge_index, batch=None, edge_attr=None):
        base, residual = self.components(x, edge_index, batch)
        return base + residual

    def decompose(self, x, edge_index):
        """Exact eval logit decomposition on one graph, including MLP biases."""
        if self.training:
            raise ValueError("Decomposition requires eval mode")
        h = self.encode(x, edge_index)
        maximum = h.amax(0)
        first, _, _, last = self.classifier
        active = first(torch.cat((h.mean(0), maximum))) > 0
        scale = last.weight[0] * active
        mean_w, max_w = (scale @ first.weight).chunk(2)
        ties = h == maximum
        base = (h @ mean_w) / len(h) + ties.float() @ (maximum * max_w / ties.sum(0))
        raw_nodes = self.residual_nodes(x, h, x.new_zeros(len(x), dtype=torch.long))
        raw_sum = raw_nodes.sum()
        shaped_sum = self._shape_residual(raw_sum)
        if raw_sum.abs() > 1e-12:
            residual = raw_nodes * (shaped_sum / raw_sum)
        else:
            residual = raw_nodes * self.residual_scale
        return base, residual, last.bias[0] + scale @ first.bias

    def node_importance(self, x, edge_index, *, edge_attr=None, predicted_class=1):
        base, residual, _ = self.decompose(x, edge_index)
        return (base + residual) * (1 if predicted_class else -1)

    def architecture(self):
        out = {**super().architecture(), "readout": "mean_max_plus_concept_means",
               "concept_indices": self.columns.tolist()}
        if self.residual_scale != 1.0:
            out["residual_scale"] = self.residual_scale
        if self.residual_bound > 0.0:
            out["residual_bound"] = self.residual_bound
        return out
