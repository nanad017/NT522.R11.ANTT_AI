"""Standardized XAI v2 metrics across Faithfulness, Stability, and Concentration.

References:
- Amara et al. (2022). GraphFramEx: Towards Systematic Evaluation of Explainability Methods for GNNs (LoG 2022).
- DeYoung et al. (2020). ERASER: A Benchmark to Evaluate Rationalized NLP Models (ACL 2020).
- Samek et al. (2017). Evaluating the Visualization of What a Deep Neural Network Has Learned (IEEE TNNLS).
- Bhatt et al. (2020). Evaluating and Aggregating Feature-based Model Explanations (IJCAI 2020).
- Hedström et al. (2023). Quantus: An Explainable AI Toolkit for Responsible Evaluation (JMLR 2023).
"""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations
from typing import Any

import numpy as np
from scipy.stats import hypergeom, kendalltau


def predicted_class_prob(p_malware: float, predicted_class: int) -> float:
    """Return calibrated probability assigned to the model's predicted class."""
    return float(p_malware) if int(predicted_class) == 1 else float(1.0 - p_malware)


def characterisation_score(
    fid_pos: np.ndarray | float,
    fid_neg: np.ndarray | float,
    w_pos: float = 0.5,
    w_neg: float = 0.5,
) -> np.ndarray:
    """GraphFramEx Characterisation Score combining necessity (Fid+) and sufficiency (1 - Fid-)."""
    fp = np.clip(np.asarray(fid_pos, dtype=np.float64), 0.0, 1.0)
    fn_suff = np.clip(1.0 - np.clip(np.asarray(fid_neg, dtype=np.float64), 0.0, 1.0), 0.0, 1.0)
    denom = w_pos * fn_suff + w_neg * fp
    num = (w_pos + w_neg) * fp * fn_suff
    return np.divide(num, denom, out=np.zeros_like(num, dtype=np.float64), where=denom > 1e-12)


def effective_concepts_and_entropy(
    effects: np.ndarray, active_tol: float = 1e-5
) -> dict[str, float | None]:
    """Compute coverage, normalized Shannon entropy, and effective concept count."""
    arr = np.asarray(effects, dtype=np.float64)
    active = np.any(np.abs(arr) > active_tol, axis=-1)
    active_1pct = np.any(np.abs(arr) > 0.01, axis=-1)
    if not np.any(active):
        return {
            "coverage_1e5": 0.0,
            "coverage_001": 0.0,
            "normalized_entropy": None,
            "effective_count": None,
        }
    weights = np.abs(arr[active])
    props = weights / weights.sum(axis=-1, keepdims=True)
    safe = np.where(props > 0, props, 1.0)
    entropy = -(props * np.log(safe)).sum(axis=-1)
    k_dim = arr.shape[-1]
    norm_entropy = float(entropy.mean() / np.log(k_dim)) if k_dim > 1 else 0.0
    return {
        "coverage_1e5": float(active.mean()),
        "coverage_001": float(active_1pct.mean()),
        "normalized_entropy": norm_entropy,
        "effective_count": float(np.exp(entropy).mean()),
    }


def _is_informative(scores: np.ndarray) -> bool:
    """An explanation ranks units only when its recorded scores are not all equal."""
    return scores.size > 0 and bool(np.ptp(scores) > 0.0)


def _tau_b_pair(
    ids_a: np.ndarray, scores_a: np.ndarray, ids_b: np.ndarray, scores_b: np.ndarray
) -> float:
    """Kendall tau-b over the union of recorded units; a unit missing from one list ties last there."""
    if not (_is_informative(scores_a) and _is_informative(scores_b)):
        return 0.0
    union = np.union1d(ids_a, ids_b)
    floor_a = float(scores_a.min()) - 1.0
    floor_b = float(scores_b.min()) - 1.0
    map_a = dict(zip(ids_a.tolist(), scores_a.tolist(), strict=True))
    map_b = dict(zip(ids_b.tolist(), scores_b.tolist(), strict=True))
    va = np.array([map_a.get(u, floor_a) for u in union.tolist()], dtype=np.float64)
    vb = np.array([map_b.get(u, floor_b) for u in union.tolist()], dtype=np.float64)
    value = kendalltau(va, vb, variant="b").statistic
    return float(value) if np.isfinite(value) else 0.0


@lru_cache(maxsize=8192)
def chance_jaccard(num_units: int, k: int) -> float:
    """Expected Jaccard of two independent uniformly random k-subsets of num_units units."""
    if k >= num_units:
        return 1.0
    overlap = np.arange(0, k + 1)
    probs = hypergeom.pmf(overlap, num_units, k, k)
    return float(np.sum(probs * overlap / (2 * k - overlap)))


def _topk_samples(
    ids: np.ndarray, scores: np.ndarray, k: int, trials: int, rng: np.random.Generator
) -> tuple[list[frozenset], bool]:
    """Top-k sets with boundary ties broken uniformly at random; returns (samples, truncated_tie)."""
    order = np.argsort(-scores, kind="stable")
    ids, scores = ids[order], scores[order]
    if ids.size <= k:
        return [frozenset(ids.tolist())], False
    boundary = scores[k - 1]
    above = ids[scores > boundary]
    tied = ids[scores == boundary]
    truncated = bool(scores[-1] == boundary)
    need = k - above.size
    if tied.size == need:
        return [frozenset(above.tolist()) | frozenset(tied.tolist())], truncated
    fixed = frozenset(above.tolist())
    samples = [fixed | frozenset(rng.choice(tied, size=need, replace=False).tolist()) for _ in range(trials)]
    return samples, truncated


def _kappa_pair(
    ids_a: np.ndarray,
    scores_a: np.ndarray,
    ids_b: np.ndarray,
    scores_b: np.ndarray,
    num_units: int,
    k: int,
    trials: int,
    rng: np.random.Generator,
) -> tuple[float, bool]:
    """Chance-corrected top-k agreement; 0 when either explanation is uninformative or k >= num_units."""
    if k >= num_units or not (_is_informative(scores_a) and _is_informative(scores_b)):
        return 0.0, False
    sa, trunc_a = _topk_samples(ids_a, scores_a, k, trials, rng)
    sb, trunc_b = _topk_samples(ids_b, scores_b, k, trials, rng)
    n = max(len(sa), len(sb))
    jac = np.mean(
        [len(sa[i % len(sa)] & sb[i % len(sb)]) / len(sa[i % len(sa)] | sb[i % len(sb)]) for i in range(n)]
    )
    chance = chance_jaccard(num_units, k)
    return float((jac - chance) / (1.0 - chance)), trunc_a or trunc_b


def cross_seed_stability(
    ids_by_seed: list[list[np.ndarray]],
    scores_by_seed: list[list[np.ndarray]],
    num_units: list[int],
    ks: tuple[int, ...],
    trials: int = 200,
    rng_seed: int = 0,
) -> dict[str, Any]:
    """Cross-seed stability on the full cohort, identical for concepts, ML features and GNN nodes.

    Every APK of every seed pair is scored. An explanation whose recorded scores are all equal ranks
    nothing, so its pairs score 0, the chance level of both metrics, and ``coverage`` reports how
    many explanations were informative.

    Args:
        ids_by_seed: [S][N] unit ids recorded for each APK (all concepts, or the top-K native units).
        scores_by_seed: [S][N] attribution scores aligned with ``ids_by_seed``.
        num_units: [N] total units per APK (concept count, active ML features or FCG nodes).
        ks: top-k sizes for the chance-corrected agreement.
    Returns:
        tau_b, kappa {k: value}, coverage, truncated_tie_fraction {k: value}, per_apk arrays. ``tau_b`` is chance-level 0
        only for complete score vectors (Tier 1 concepts); over truncated top-K lists it turns strongly
        negative when the lists differ, so report ``kappa`` alone for native units.
    """
    num_seeds = len(ids_by_seed)
    if num_seeds < 2:
        return {
            "tau_b": None,
            "kappa": {k: None for k in ks},
            "coverage": None,
            "truncated_tie_fraction": {},
            "per_apk": None,
        }
    rng = np.random.default_rng(rng_seed)
    informative = [_is_informative(np.asarray(s, dtype=np.float64)) for seed in scores_by_seed for s in seed]
    pairs = list(combinations(range(num_seeds), 2))
    num_apks = len(num_units)
    taus = np.zeros((len(pairs), num_apks))
    kappas = {k: np.zeros((len(pairs), num_apks)) for k in ks}
    truncated = {k: np.zeros((len(pairs), num_apks), dtype=bool) for k in ks}
    for p, (a, b) in enumerate(pairs):
        for apk, units in enumerate(num_units):
            ia = np.asarray(ids_by_seed[a][apk], dtype=np.int64)
            ib = np.asarray(ids_by_seed[b][apk], dtype=np.int64)
            sa = np.asarray(scores_by_seed[a][apk], dtype=np.float64)
            sb = np.asarray(scores_by_seed[b][apk], dtype=np.float64)
            taus[p, apk] = _tau_b_pair(ia, sa, ib, sb)
            for k in ks:
                kappas[k][p, apk], truncated[k][p, apk] = _kappa_pair(
                    ia, sa, ib, sb, int(units), k, trials, rng
                )
    return {
        "tau_b": float(taus.mean()),
        "kappa": {k: float(v.mean()) for k, v in kappas.items()},
        "coverage": float(np.mean(informative)),
        "truncated_tie_fraction": {k: float(v.mean()) for k, v in truncated.items()},
        # Mean over seed pairs for each APK, for paired bootstrap CIs between models.
        "per_apk": {"tau_b": taus.mean(axis=0), "kappa": {k: v.mean(axis=0) for k, v in kappas.items()}},
    }


def stratified_paired_bootstrap_ci(
    delta_per_apk: np.ndarray,
    labels: np.ndarray,
    n_draws: int = 2000,
    seed: int = 42,
) -> list[float]:
    """Paired class-stratified bootstrap 95% CI over APK-level metric differences."""
    delta = np.asarray(delta_per_apk, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(y == cls) for cls in sorted(set(y.tolist()))]
    draws = np.concatenate([rng.choice(s, (n_draws, len(s))) for s in strata], axis=1)
    return np.quantile(delta[draws].mean(axis=1), [0.025, 0.975]).tolist()
