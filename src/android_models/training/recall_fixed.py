"""Train-only group weighting and size-matched ranking on the fixed batch stream."""
import json
from collections import deque
from pathlib import Path

import torch
from torch.nn.functional import binary_cross_entropy_with_logits, softplus


class RecallLoss:
    def __init__(self, method):
        self.method = method

    def prepare(self, cache):
        groups = json.loads((Path(__file__).with_name("recall_groups.json")).read_text())
        table = cache.table
        if set(groups) != set(table.apk_sha256) or len(groups) != len(table):
            raise ValueError("Recall groups differ from training cohort")
        self.groups = torch.tensor([groups[key] for key in table.apk_sha256])
        if (self.groups // 2).tolist() != table.label.tolist():
            raise ValueError("Recall group label mismatch")
        self.bins = [int(n).bit_length() - 1 for n in table.nodes]
        self.frequency = self.groups.bincount(minlength=4).float() / len(table)
        self.log_q = torch.zeros(4)
        if self.method["balance"] == "sqrt":
            self.log_q = 0.5 * self.frequency.log()
        elif self.method["balance"] == "plain":
            self.log_q = self.frequency.log()

    def start_epoch(self, history, device):
        if history:
            self.log_q = torch.tensor(history[-1]["next_log_q"])
        self.memory = deque(maxlen=self.method["memory_batches"])
        self.pairs = self.batches = self.total = 0
        self.sums = torch.zeros(4, device=device)
        self.weights = (self.log_q.softmax(0) / self.frequency).to(device)

    def main_loss(self, model, t, logits):
        losses = binary_cross_entropy_with_logits(logits.float(), t["y"], reduction="none")
        groups = self.groups[t["index"].tolist()].to(logits.device)
        self.sums.scatter_add_(0, groups, losses.detach())
        return (self.weights[groups] * losses).mean()

    def __call__(self, model, t, logits, epoch):
        self.total += 1
        if not self.method["rank_weight"]:
            return logits.new_zeros(())
        indices = t["index"].tolist()
        bins = torch.tensor([self.bins[i] for i in indices], device=logits.device)
        labels = t["y"].bool()
        current = (bins, labels, logits.detach())
        ref_bins, ref_labels, scores = (torch.cat(items) for items in zip(*self.memory, current))
        # Current-current pairs use both gradients once. Historical scores are detached.
        past = len(scores) - len(logits)
        scores = torch.cat((scores[:past], logits))
        mask = (bins[:, None] == ref_bins) & (labels[:, None] != ref_labels)
        mask[:, past:] &= labels[:, None]
        row, col = mask.nonzero(as_tuple=True)
        self.memory.append(current)
        if not row.numel():
            return logits.new_zeros(())
        self.batches += 1
        self.pairs += row.numel()
        diff = (scores[col] - logits[row]) * (2 * t["y"][row] - 1)
        return self.method["rank_weight"] * softplus(diff).mean()

    def epoch_stats(self):
        means = self.sums.cpu() / self.groups.bincount(minlength=4)
        if self.method["balance"] == "dro":
            self.log_q += self.method["dro_step"] * means
            self.log_q -= self.log_q.logsumexp(0)
        return dict(group_losses=means.tolist(), group_weights=self.weights.tolist(),
                    next_log_q=self.log_q.tolist(), rank_pairs=self.pairs,
                    rank_batches=self.batches, total_batches=self.total)
