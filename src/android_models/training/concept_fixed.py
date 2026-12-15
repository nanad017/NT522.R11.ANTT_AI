"""ConceptGINE and ConceptGINE-PG on the uniform fixed-epoch recipe (training/fast_gnn.py).

Same optimizer, schedule, 16 epochs, batches, final-epoch checkpoint and per-epoch full checkpoints
as every baseline. Only the method itself differs:

ConceptGINE (models/concept_gnn.py) keeps its own regularizers:
  GSAT KL sparsity on the node gate (Miao et al., ICML 2022; prior annealed 0.5 -> r over the first
  ``gsat_anneal_epochs``), concept-only auxiliary BCE (CBM, Koh et al., ICML 2020), L2 on the context
  logit, and opcode-column dropout while training. Label smoothing and the method's own weight decay
  were dropped so that the optimizer matches the baselines.

ConceptGINE-PG (docs/research/packing-shortcut.md) adds, each behind its own switch for ablation:
  ``pack_concept``      explicit graph-level packed/stub concept with its own additive logit;
  ``rho_mode=presence`` concept presence 0/1 instead of tanh(log1p(count)/3), removing absolute size;
  ``group_dro``         online Group DRO (Sagawa et al., ICLR 2020) over label x packed stratum, log-space weights,
                        stratum = graph below ``packed_node_cut`` nodes (matches the agreed
                        ``packed_stub`` rule for 99.5 % of APKs); log-weights kept as model buffer ``dro_logq``;
  ``lambda_consistency`` squared difference of ``concept_logits`` between two stochastic forwards
                        (Self-Consistency idea), aimed at concept-ranking stability.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..contracts import ContractError
from ..models.concept_gnn import ConceptGINE

METHOD_DEFAULTS: dict[str, Any] = {
    "gsat_temperature": 1.0,
    "use_onehop_concept_pool": True,
    "gsat_prior_r": 0.15,
    "gsat_anneal_epochs": 10,
    "lambda_gsat": 0.15,
    "lambda_concept_aux": 0.5,
    "lambda_context_l2": 0.05,
    "opcode_drop_prob": 0.4,
    # ConceptGINE-PG switches (all off = ConceptGINE)
    "pack_concept": False,
    "pack_columns": ["node_type.internal", "missing.code"],
    "rho_mode": "log_count",
    "group_dro": False,
    "dro_step": 0.01,
    "packed_node_cut": 1000,
    "lambda_consistency": 0.0,
}


def _gsat_kl(gate_probs: torch.Tensor, prior_r: float) -> torch.Tensor:
    p = gate_probs.clamp(1e-6, 1.0 - 1e-6)
    r = float(np.clip(prior_r, 1e-4, 1.0 - 1e-4))
    return (p * torch.log(p / r) + (1.0 - p) * torch.log((1.0 - p) / (1.0 - r))).mean()


class ConceptHooks:
    """``build`` / ``forward`` / ``extra_loss`` / ``main_loss`` for ``train_fixed_epoch_gnn``."""

    def __init__(self, method: dict[str, Any]) -> None:
        unknown = set(method) - set(METHOD_DEFAULTS)
        if unknown:
            raise ContractError(f"unknown ConceptGINE options: {sorted(unknown)}")
        self.m = {**METHOD_DEFAULTS, **method}
        self.op_idx: torch.Tensor | None = None

    def build(self, kind: str, cache, cfg: dict[str, Any]):
        names = list(cache.meta["feature_names"])
        sec = [i for i, n in enumerate(names) if n.startswith("security.")]
        self.op_idx = torch.tensor([i for i, n in enumerate(names) if n.startswith("opcode.")], dtype=torch.long)
        model_config = {
            "input_dim": len(names),
            "sec_indices": sec,
            "edge_dim": len(cache.meta["edge_feature_names"]),
            "hidden_dim": int(cfg["hidden_dim"]),
            "dropout": float(cfg["dropout"]),
            "heads": int(cfg["heads"]),
            "train_eps": bool(cfg["train_eps"]),
            "gsat_temperature": float(self.m["gsat_temperature"]),
            "use_onehop_concept_pool": bool(self.m["use_onehop_concept_pool"]),
            "add_self_loops": bool(cfg["add_self_loops"]),
            "rho_mode": str(self.m["rho_mode"]),
            "pack_concept": bool(self.m["pack_concept"]),
            "pack_indices": [names.index(c) for c in self.m["pack_columns"] if c in names] if self.m["pack_concept"] else [],
            "group_dro_groups": 4 if self.m["group_dro"] else 0,
        }
        return ConceptGINE(**model_config), model_config

    def _detailed(self, model: ConceptGINE, t: dict[str, Any]) -> dict[str, torch.Tensor]:
        x = t["x"]
        p = float(self.m["opcode_drop_prob"])
        if model.training and p > 0.0 and self.op_idx is not None and self.op_idx.numel():
            idx = self.op_idx.to(x.device)
            keep = (torch.rand(idx.numel(), device=x.device) >= p).to(x.dtype)
            x = x.clone()
            x[:, idx] = x[:, idx] * keep
        return model.forward_detailed(x, t["edge_index"], t["batch"], edge_attr=t["edge_attr"])

    def forward(self, model: ConceptGINE, t: dict[str, Any]) -> torch.Tensor:
        out = self._detailed(model, t)
        if model.training:
            model._last_out = out  # read by extra_loss in the same step
        return out["logits"]

    def extra_loss(self, model: ConceptGINE, t: dict[str, Any], logits: torch.Tensor, epoch: int) -> torch.Tensor:
        out = model.__dict__.pop("_last_out")
        y = t["y"]
        anneal = max(int(self.m["gsat_anneal_epochs"]), 1)
        r = max(self.m["gsat_prior_r"], 0.5 - (0.5 - self.m["gsat_prior_r"]) * min(1.0, epoch / anneal))
        loss = (
            self.m["lambda_concept_aux"] * F.binary_cross_entropy_with_logits(out["concept_only_logits"].float(), y)
            + self.m["lambda_gsat"] * _gsat_kl(out["gate_probs"], r)
            + self.m["lambda_context_l2"] * (out["context_logits"] ** 2).mean()
        )
        if self.m["lambda_consistency"] > 0.0:
            second = self._detailed(model, t)  # fresh Gumbel gate, dropout and opcode-drop noise
            loss = loss + self.m["lambda_consistency"] * (out["concept_logits"] - second["concept_logits"]).pow(2).sum(-1).mean()
        return loss

    def main_loss(self, model: ConceptGINE, t: dict[str, Any], logits: torch.Tensor) -> torch.Tensor:
        y = t["y"]
        per_graph = F.binary_cross_entropy_with_logits(logits.float(), y, reduction="none")
        if not self.m["group_dro"]:
            return per_graph.mean()
        nodes = torch.bincount(t["batch"], minlength=y.numel())
        packed = (nodes < int(self.m["packed_node_cut"])).long()
        group = y.long() * 2 + packed  # 0 benign-code, 1 benign-packed, 2 malware-code, 3 malware-packed
        losses = torch.zeros(4, device=y.device).scatter_add(0, group, per_graph)
        counts = torch.bincount(group, minlength=4).to(per_graph.dtype)
        present = counts > 0
        mean = losses / counts.clamp_min(1.0)
        with torch.no_grad():
            # Exponentiated-gradient step of Sagawa et al. in log space: logq += eta * L_g for groups seen.
            logq = model.dro_logq + float(self.m["dro_step"]) * mean.detach() * present
            model.dro_logq.copy_(logq - torch.logsumexp(logq, 0))
        # Weights renormalised over the groups present in this batch, so a batch without the currently
        # heaviest group still gets a finite, properly weighted loss.
        w = torch.softmax(model.dro_logq.masked_fill(~present, float("-inf")), 0)
        return (w * mean).sum()

    def hooks(self) -> dict[str, Any]:
        return {"build": self.build, "forward": self.forward, "extra_loss": self.extra_loss,
                "main_loss": self.main_loss, "architecture": "concept_gine", "method_config": self.m}
