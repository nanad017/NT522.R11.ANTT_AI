"""Validation-only B2 ablation. Switch to paired dropout for the final four epochs."""
from torch.nn.functional import binary_cross_entropy_with_logits

from .fast_gnn import common_forward
from .node_consistency import paired_bce, paired_forward
from .residual_fixed import residual_hooks

WEIGHTS = {"late_b2_control": 0.0, "late_b2_consistent": 0.01}


class LateConsistency:
    def __init__(self, weight, start):
        self.weight = weight
        self.start = start
        self.active = False

    def start_epoch(self, history, device):
        self.active = len(history) >= self.start

    def forward(self, model, t):
        if self.active and model.training:
            return paired_forward(model, t)
        return common_forward(model, t)

    def loss(self, model, t, outputs):
        if self.active:
            return paired_bce(model, t, outputs)
        return binary_cross_entropy_with_logits(outputs.float(), t["y"])

    def __call__(self, model, t, outputs, epoch):
        if self.active and self.weight:
            return self.weight * outputs[1]
        return None

    def epoch_stats(self):
        return {"dropout_views": 2 if self.active else 1,
                "node_weight": self.weight if self.active else 0.0}


def late_hooks(kind, cfg, base):
    if cfg["epochs"] != 16:
        raise ValueError("Late B2 requires 16 epochs")
    cfg["predict_splits"] = ["train", "validation"]
    method = dict(base, node_weight=WEIGHTS[kind], paired_start_epoch_index=12)
    hooks = residual_hooks("gcn_res64_s02", cfg, method)
    schedule = LateConsistency(method["node_weight"], method["paired_start_epoch_index"])
    hooks.update(forward=schedule.forward, main_loss=schedule.loss, extra_loss=schedule)
    return hooks
