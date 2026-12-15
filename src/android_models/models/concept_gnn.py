"""Phương án 2: ConceptGINE — Ante-Hoc Interpretable Concept-Guided Dual-Stream GNN.

Unifies:
1. Edge-aware residual message passing: GINEConv (Hu et al., ICLR 2020) + GATv2Conv
   (Brody et al., ICLR 2022) with disentangled security vs. structural/opcode input projection.
2. GSAT stochastic node-importance bottleneck (Miao et al., ICML 2022) with KL sparsity prior
   for faithful, compact native subgraph explanations (zero-overhead ante-hoc node_importance).
3. Concept-Conditioned Attention Pooling & Additive Concept Logit Head (inspired by Concept
   Bottleneck Models [Koh et al., ICML 2020] and GRED [2026]) over 1-hop security concept
   neighborhoods + L2-bottlenecked global context stream for obfuscated/packed malware.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn
from torch_geometric.nn import GATv2Conv, GINEConv
from torch_geometric.utils import scatter

from ..contracts import ContractError


def _concrete_gate(logits: torch.Tensor, temperature: float, training: bool) -> torch.Tensor:
    """GSAT Concrete (Gumbel-Sigmoid) stochastic gate during training; sigmoid at eval."""
    if not training:
        return torch.sigmoid(logits)
    u = torch.rand_like(logits).clamp(1e-6, 1.0 - 1e-6)
    g = torch.log(u) - torch.log(1.0 - u)
    return torch.sigmoid((logits + g) / max(temperature, 1e-3))


def _one_hop_concept_mask(
    sec_x: torch.Tensor, edge_index: torch.Tensor, num_nodes: int
) -> torch.Tensor:
    """Propagate binary security concept indicators 1 hop (undirected) cleanly on GPU/CPU."""
    mask = (sec_x > 0.0).to(sec_x.dtype)
    if edge_index.numel() == 0:
        return mask
    src, dst = edge_index[0], edge_index[1]
    # Include both callers of sensitive APIs (dst -> src) and callees (src -> dst).
    from_src = scatter(mask[src], dst, dim=0, dim_size=num_nodes, reduce="max")
    from_dst = scatter(mask[dst], src, dim=0, dim_size=num_nodes, reduce="max")
    return torch.maximum(mask, torch.maximum(from_src, from_dst))


class ConceptGINE(nn.Module):
    """Concept-Guided Dual-Stream GINE + GATv2 + GSAT Ante-Hoc Interpretable GNN."""

    def __init__(
        self,
        input_dim: int,
        sec_indices: list[int],
        edge_dim: int = 9,
        hidden_dim: int = 64,
        dropout: float = 0.2,
        heads: int = 2,
        train_eps: bool = True,
        gsat_temperature: float = 1.0,
        use_onehop_concept_pool: bool = True,
        add_self_loops: bool = True,
        rho_mode: str = "log_count",
        pack_concept: bool = False,
        pack_indices: list[int] | None = None,
        group_dro_groups: int = 0,
    ) -> None:
        super().__init__()
        if not sec_indices:
            raise ContractError("ConceptGINE requires non-empty security concept indices")
        if hidden_dim % heads != 0:
            raise ContractError("ConceptGINE hidden_dim must be divisible by heads")
        if rho_mode not in ("log_count", "presence"):
            raise ContractError(f"unknown ConceptGINE rho_mode: {rho_mode}")

        self.kind = "concept_gine"
        self.input_dim = int(input_dim)
        self.edge_dim = int(edge_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_concepts = len(sec_indices)
        self.gsat_temperature = float(gsat_temperature)
        self.use_onehop_concept_pool = bool(use_onehop_concept_pool)
        # ConceptGINE-PG options (docs/research/packing-shortcut.md): size-free concept presence,
        # an explicit graph-level "packed/stub" concept, and Group DRO weights kept with the model.
        self.rho_mode = rho_mode
        self.pack_concept = bool(pack_concept)
        pack_indices = list(pack_indices or [])
        self.register_buffer("pack_idx", torch.tensor(pack_indices, dtype=torch.long))
        if group_dro_groups:
            # Log-weights: q = softmax(dro_logq). Kept in log space because q of easy groups falls below
            # float32 range within a few epochs (LESSON_OP: Group DRO underflow).
            self.register_buffer("dro_logq", torch.zeros(int(group_dro_groups)))

        other_indices = [i for i in range(input_dim) if i not in set(sec_indices)]
        self.register_buffer("sec_idx", torch.tensor(sec_indices, dtype=torch.long))
        self.register_buffer("other_idx", torch.tensor(other_indices, dtype=torch.long))

        # 1. Disentangled input projection (bias=False on security branch for clean zero-masking).
        self.sec_proj = nn.Linear(len(sec_indices), hidden_dim, bias=False)
        self.other_proj = nn.Sequential(
            nn.Linear(len(other_indices), hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.in_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

        # 2. Edge-aware residual message-passing backbone (GINE + GATv2).
        gine_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.conv1 = GINEConv(gine_mlp, train_eps=train_eps, edge_dim=edge_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)

        self.conv2 = GATv2Conv(
            hidden_dim,
            hidden_dim // heads,
            heads=heads,
            concat=True,
            dropout=dropout,
            edge_dim=edge_dim,
            add_self_loops=add_self_loops,
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

        # 3. GSAT stochastic node-importance gate (ante-hoc subgraph explainer).
        self.node_gate = nn.Sequential(
            nn.Linear(hidden_dim + self.num_concepts, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # 4. Stream 1: Explicit additive per-concept heads (CBM + GRED-inspired).
        # Each concept c has its own projection weight vector w_c in R^d (no bias -> exact 0 when absent/masked).
        self.concept_weights = nn.Parameter(torch.empty(self.num_concepts, hidden_dim))
        nn.init.xavier_uniform_(self.concept_weights)
        self.bias = nn.Parameter(torch.zeros(1))

        # 5. Stream 2: Gated global structural/opcode context head (bottlenecked during training).
        self.context_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.context_scale = nn.Parameter(torch.tensor(0.5))

        # 6. Explicit packed/stub concept: additive logit from graph-level size and code-presence
        # descriptors (log node count + mean of the given binary columns, e.g. node_type.internal,
        # missing.code), so the packing shortcut is a reported contribution, not hidden in embeddings.
        if self.pack_concept:
            self.pack_head = nn.Linear(1 + len(pack_indices), 1)

    def forward_detailed(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor | None = None,
        edge_attr: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Full forward returning logits, additive concept logits, context logits, and GSAT gates."""
        num_nodes = x.shape[0]
        if batch is None:
            batch = torch.zeros(num_nodes, dtype=torch.long, device=x.device)
        num_graphs = int(batch.max().item()) + 1 if num_nodes > 0 else 0
        if edge_attr is None:
            edge_attr = torch.zeros(
                (edge_index.shape[1], self.edge_dim), dtype=x.dtype, device=x.device
            )

        x_sec = x.index_select(1, self.sec_idx)
        x_other = x.index_select(1, self.other_idx)

        h0 = self.in_norm(self.sec_proj(x_sec) + self.other_proj(x_other))
        h1 = self.dropout(F.relu(self.norm1(self.conv1(h0, edge_index, edge_attr)))) + h0
        h2 = self.dropout(F.relu(self.norm2(self.conv2(h1, edge_index, edge_attr)))) + h1

        # GSAT stochastic node gate z_v in (0, 1).
        gate_logits = self.node_gate(torch.cat((h2, x_sec), dim=-1)).squeeze(-1)
        z = _concrete_gate(gate_logits, self.gsat_temperature, self.training)
        gate_probs = torch.sigmoid(gate_logits)

        # Stream 1: Concept-conditioned gated attention pooling (exact 0 when concept masked/absent).
        if self.use_onehop_concept_pool:
            c_mask = _one_hop_concept_mask(x_sec, edge_index, num_nodes)  # [N, C]
        else:
            c_mask = (x_sec > 0.0).to(x.dtype)

        # Direct presence count per graph per concept -> smooth presence factor rho_c in [0, 1].
        direct_counts = scatter((x_sec > 0.0).to(x.dtype), batch, dim=0, dim_size=num_graphs, reduce="sum")
        if self.rho_mode == "presence":
            rho = (direct_counts > 0).to(x.dtype)  # [B, C], no dependence on absolute counts / graph size
        else:
            rho = torch.tanh(torch.log1p(direct_counts) / 3.0)  # [B, C], strictly 0 when direct_counts == 0

        # Compute concept-pooled embeddings and additive logits s_c(G) efficiently in O(N * C).
        # For each concept c: s_c(G) = rho_{g,c} * (sum_{v in g} m_{v,c} * z_v * (h2_v . w_c)) / (sum m_{v,c} * z_v + eps)
        # Mathematically identical to w_c . u_c(G), while avoiding [N, C, d] memory blowup on 244k-node FCGs!
        node_c_proj = h2 @ self.concept_weights.T  # [N, C]
        weighted_mask = c_mask * z.unsqueeze(-1)  # [N, C]
        num_c = scatter(weighted_mask * node_c_proj, batch, dim=0, dim_size=num_graphs, reduce="sum")
        den_c = scatter(weighted_mask, batch, dim=0, dim_size=num_graphs, reduce="sum").clamp_min(1e-6)
        concept_logits = rho * (num_c / den_c)  # [B, C]
        concept_sum = concept_logits.sum(dim=-1)  # [B]

        # Stream 2: GSAT-gated global context pooling.
        num_ctx = scatter(h2 * z.unsqueeze(-1), batch, dim=0, dim_size=num_graphs, reduce="sum")
        den_ctx = scatter(z, batch, dim=0, dim_size=num_graphs, reduce="sum").clamp_min(1e-6).unsqueeze(-1)
        u_ctx = num_ctx / den_ctx  # [B, d]
        context_logits = self.context_head(u_ctx).squeeze(-1)  # [B]
        ctx_gate = torch.sigmoid(self.context_scale)

        total_logits = self.bias + concept_sum + ctx_gate * context_logits
        pack_logits = torch.zeros_like(total_logits)
        if self.pack_concept:
            ones = torch.ones(num_nodes, 1, dtype=x.dtype, device=x.device)
            n_nodes = scatter(ones, batch, dim=0, dim_size=num_graphs, reduce="sum")
            parts = [torch.log1p(n_nodes) / 10.0]
            if self.pack_idx.numel():
                parts.append(scatter(x.index_select(1, self.pack_idx), batch, dim=0, dim_size=num_graphs, reduce="mean"))
            pack_logits = self.pack_head(torch.cat(parts, dim=-1)).squeeze(-1)
            total_logits = total_logits + pack_logits
        return {
            "logits": total_logits,
            "concept_only_logits": self.bias + concept_sum,
            "concept_logits": concept_logits,
            "context_logits": context_logits,
            "pack_logits": pack_logits,
            "gate_probs": gate_probs,
            "gate_z": z,
            "node_embeddings": h2,
            "c_mask": c_mask,
            "rho": rho,
        }

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor | None = None,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_detailed(x, edge_index, batch=batch, edge_attr=edge_attr)["logits"]

    @torch.inference_mode()
    def node_importance(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        predicted_class: int = 1,
    ) -> torch.Tensor:
        """Zero-overhead ante-hoc node importance score aligned with predicted class y_hat."""
        out = self.forward_detailed(x, edge_index, edge_attr=edge_attr)
        z = out["gate_z"]  # [N] in (0, 1)
        h2 = out["node_embeddings"]  # [N, d]
        c_mask = out["c_mask"]  # [N, C]
        rho = out["rho"][0]  # [C]
        # Exact node-level signed contribution from both streams weighted by GSAT gate z_v.
        node_c_proj = h2 @ self.concept_weights.T  # [N, C]
        c_contrib = (c_mask * rho.unsqueeze(0) * node_c_proj).sum(dim=-1)  # [N]
        ctx_contrib = self.context_head(h2).squeeze(-1) * torch.sigmoid(self.context_scale)
        sign = 1.0 if int(predicted_class) == 1 else -1.0
        # Combine GSAT selection probability z_v with directional evidence supporting y_hat.
        return z * (0.5 + torch.tanh(sign * (c_contrib + ctx_contrib)))


def load_trained_concept_gnn(
    directory: str | Path, device: str = "cpu"
) -> tuple[ConceptGINE, dict[str, Any]]:
    directory = Path(directory)
    metadata = json.loads((directory / "checkpoint.json").read_text())
    if metadata.get("architecture") != "concept_gine":
        raise ContractError(f"Expected concept_gine checkpoint in {directory}")
    model = ConceptGINE(**metadata["model"])
    model.load_state_dict(load_file(directory / "checkpoint.safetensors", device=device))
    model.to(device).eval()
    return model, metadata
