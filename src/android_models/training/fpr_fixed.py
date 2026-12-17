"""B2 with train-only random or upper-tail negative pairs, crossed with dropout views."""
import hashlib
import math

import numpy as np
import torch
from torch.nn.functional import softplus

from .fast_gnn import common_forward
from .node_consistency import paired_bce, paired_forward
from .recall_fixed import RecallLoss


def select_pairs(groups, negative_scores, mode, fraction, count, seed, epoch, steps):
    """Share steps and positives across treatments, sampling negatives without replacement."""
    positive = np.flatnonzero(groups == 2)
    negative = np.flatnonzero(groups < 2)
    if len(negative_scores) != len(negative) or not np.isfinite(negative_scores).all():
        raise ValueError("Invalid train negative scores")
    rng = np.random.default_rng([seed, epoch])
    size = math.ceil(len(negative) * fraction)
    if mode not in ("random", "hard") or not 0 < fraction <= 1:
        raise ValueError("Invalid sampling policy")
    limit = min(count, len(positive), size, steps)
    if not limit:
        raise ValueError("Empty pair pool")
    slots = rng.choice(steps, limit, replace=False)
    positives = rng.choice(positive, limit, replace=False)
    # Break equal scores with a seeded permutation, never by APK order.
    order = rng.permutation(len(negative))
    if mode == "hard":
        order = order[np.argsort(-negative_scores[order], kind="stable")[:size]]
    negatives = negative[rng.choice(order, limit, replace=False)]
    return dict(zip(slots.tolist(), zip(positives.tolist(), negatives.tolist(), strict=True), strict=True))


class PairLoss:
    def __init__(self, method):
        self.cfg = method

    def prepare(self, cache):
        groups = RecallLoss({"balance": "plain"})
        groups.prepare(cache)
        self.cache = cache
        self.groups = groups.groups.numpy()

    @torch.no_grad()
    def prepare_pairs(self, model, device, cfg, seed, epoch, steps):
        self.slot = 0
        self.pairs = {}
        self.values = []
        self.pool = 0
        if epoch == 0:
            return
        # At the epoch boundary weights are exactly the previous checkpoint.
        scores = np.full(len(self.groups), np.nan)
        model.eval()
        try:
            for indices in self.cache.batches(cfg["max_nodes_per_batch"], cfg["max_edges_per_batch"], False, 0):
                indices = [i for i in indices if self.groups[i] < 2]
                if indices:
                    t = self.cache.to_tensors(self.cache.gather(indices), device)
                    scores[indices] = common_forward(model, t).cpu().numpy()
        finally:
            model.train()
        self.pool = int((self.groups < 2).sum())
        self.pairs = select_pairs(self.groups, scores[self.groups < 2], self.cfg["sampling"],
                                  self.cfg["tail_fraction"], self.cfg["pairs_per_epoch"], seed, epoch, steps)

    def __call__(self, model, t, outputs, epoch):
        pair = self.pairs.get(self.slot)
        self.slot += 1
        penalty = (self.cfg["node_weight"] * outputs[1] if self.cfg["two_views"]
                   else t["x"].new_zeros(()))
        if pair is None:
            return penalty
        # Disable dropout only on the auxiliary pair. Both logits keep their gradients.
        model.eval()
        try:
            pos, neg = [common_forward(model, self.cache.to_tensors(
                self.cache.gather([idx]), t["x"].device))[0] for idx in pair]
        finally:
            model.train()
        loss = softplus(neg - pos)
        self.values.append(loss.detach())
        return penalty + self.cfg["rank_weight"] * loss

    def epoch_stats(self):
        if len(self.values) != len(self.pairs):
            raise ValueError("Missing pair updates")
        pairs = sorted(self.pairs.items())
        return dict(rank_pairs=len(self.values), rank_batches=len(self.values), total_batches=self.slot,
                    negative_pool=self.pool, rank_mean=float(torch.stack(self.values).mean()) if self.values else 0.,
                    pair_digest=hashlib.sha256(repr(pairs).encode()).hexdigest())

    def hooks(self):
        return dict(extra_loss=self, forward=paired_forward if self.cfg["two_views"] else common_forward,
                    main_loss=paired_bce if self.cfg["two_views"] else None)
