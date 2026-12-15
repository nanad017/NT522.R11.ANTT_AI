"""Tier 1 XAI v2: Cross-family Shared Semantic Concept & Modality Reliance benchmark.

Evaluates ML and GNN on identical active Android security concepts using:
- Validation-calibrated malware probabilities (Platt scaling)
- Predicted-class aligned attribution ranking (fixing the benign/negative-sign mismatch)
- GraphFramEx Fid+, Fid-, Characterisation Score, excess over random baseline, and Decision Flip Rate
- Coarse Modality Reliance (security vs. opcodes vs. structure vs. edges) to diagnose shortcut dominance.
"""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter
from typing import Any

import numpy as np

from .calibration import PlattCalibrator
from .metrics import characterisation_score, predicted_class_prob

# 11 active security concepts with non-zero prevalence on AndroZoo 10k temporal test.
# `contacts` has 0.0% prevalence on test and is excluded from the active concept benchmark.
ACTIVE_SECURITY_CONCEPTS: tuple[str, ...] = (
    "accessibility",
    "crypto",
    "device_identifiers",
    "dynamic_loading",
    "file_io",
    "location",
    "network",
    "package_management",
    "process_execution",
    "reflection",
    "sms",
)

CONCEPT_BUDGETS: tuple[int, ...] = (1, 3, 5)
CONCEPT_RANDOM_TRIALS = 10

RawScoreFn = Callable[[frozenset[str]], float]
RawScoreBatchFn = Callable[[list[frozenset[str]]], list[float]]


def _score_matches(raw: float, saved: float, calibrator: PlattCalibrator) -> bool:
    if not (np.isfinite(raw) and np.isfinite(saved)):
        return False
    if np.isclose(raw, saved, rtol=1e-4, atol=1e-4):
        return True
    # Near zero, GPU scatter rounding can exceed the absolute tolerance.
    return (
        calibrator.score_kind == "logit"
        and abs(raw - saved) <= 2e-4
        and (raw >= calibrator.raw_threshold) == (saved >= calibrator.raw_threshold)
        and abs(calibrator.transform_scalar(raw) - calibrator.transform_scalar(saved)) <= 1e-4
    )


def evaluate_tier1_concepts(
    score_raw: RawScoreFn,
    calibrator: PlattCalibrator,
    concepts: tuple[str, ...],
    rng: np.random.Generator,
    expected_raw_score: float,
    score_raw_batch: RawScoreBatchFn | None = None,
    mask_batch_size: int = 1,
    modality_scorers: dict[str, Callable[[], float]] | None = None,
    budgets: tuple[int, ...] = CONCEPT_BUDGETS,
    random_trials: int = CONCEPT_RANDOM_TRIALS,
) -> dict[str, Any]:
    """Run Tier 1 concept faithfulness & modality-reliance evaluation on a single APK."""
    started = perf_counter()
    universe = frozenset(concepts)
    raw_cache: dict[frozenset[str], float] = {}
    forward_passes = 0

    def fill(masks: list[frozenset[str]]) -> None:
        nonlocal forward_passes
        pending = list(dict.fromkeys(mask for mask in masks if mask not in raw_cache))
        if not pending:
            return
        for start in range(0, len(pending), mask_batch_size):
            chunk = pending[start : start + mask_batch_size]
            values = score_raw_batch(chunk) if score_raw_batch else [score_raw(m) for m in chunk]
            forward_passes += 1 if score_raw_batch else len(values)
            for mask, value in zip(chunk, values, strict=True):
                if not np.isfinite(value):
                    raise ValueError("non-finite raw score in Tier 1 concept benchmark")
                raw_cache[mask] = float(value)

    def raw_of(mask: frozenset[str]) -> float:
        fill([mask])
        return raw_cache[mask]

    orig_raw = raw_of(frozenset())
    if not _score_matches(orig_raw, expected_raw_score, calibrator):
        raise ValueError(
            f"checkpoint raw score {orig_raw} differs from stored score {expected_raw_score}"
        )

    orig_cal = calibrator.transform_scalar(orig_raw)
    pred_class = int(orig_raw >= calibrator.raw_threshold)
    orig_py = predicted_class_prob(orig_cal, pred_class)

    def py_of(mask: frozenset[str]) -> float:
        return predicted_class_prob(calibrator.transform_scalar(raw_of(mask)), pred_class)

    single_masks = {name: frozenset((name,)) for name in concepts}
    fill(list(single_masks.values()))
    # Predicted-class aligned attribution: positive => concept supports predicted class y_hat.
    attributions = {name: orig_py - py_of(mask) for name, mask in single_masks.items()}
    ranked = sorted(concepts, key=lambda name: (-attributions[name], name))

    random_orders = [rng.permutation(concepts).tolist() for _ in range(random_trials)]
    curves: list[dict[str, Any]] = []
    for k in budgets:
        top = frozenset(ranked[:k])
        keep_mask = universe - top
        random_sets = [frozenset(order[:k]) for order in random_orders]
        fill([top, keep_mask, *random_sets, *(universe - s for s in random_sets)])

        del_raw = raw_of(top)
        del_cal = calibrator.transform_scalar(del_raw)
        fid_pos = orig_py - py_of(top)
        fid_neg_signed = orig_py - py_of(keep_mask)
        fid_neg = max(0.0, fid_neg_signed)
        c_score = float(characterisation_score(fid_pos, fid_neg))
        flipped = int((del_raw >= calibrator.raw_threshold) != (pred_class == 1))

        rand_fid_pos_list = [orig_py - py_of(s) for s in random_sets]
        rand_fid_neg_signed_list = [orig_py - py_of(universe - s) for s in random_sets]
        rand_fid_neg_list = [max(0.0, v) for v in rand_fid_neg_signed_list]
        rand_del_cal_mean = float(
            np.mean([calibrator.transform_scalar(raw_of(s)) for s in random_sets])
        )
        rand_flipped = float(
            np.mean([(raw_of(s) >= calibrator.raw_threshold) != (pred_class == 1) for s in random_sets])
        )
        rand_c_score = float(
            np.mean(
                [
                    float(characterisation_score(fp, fn))
                    for fp, fn in zip(rand_fid_pos_list, rand_fid_neg_list, strict=True)
                ]
            )
        )

        curves.append(
            {
                "k": k,
                "fid_pos": float(fid_pos),
                "fid_neg": float(fid_neg),
                "fid_neg_signed": float(fid_neg_signed),
                "c_score": c_score,
                "flipped": flipped,
                "cal_prob_after_top_deletion": float(del_cal),
                "cal_prob_after_random_deletion": rand_del_cal_mean,
                "random_fid_pos": float(np.mean(rand_fid_pos_list)),
                "random_fid_neg": float(np.mean(rand_fid_neg_list)),
                "random_fid_neg_signed": float(np.mean(rand_fid_neg_signed_list)),
                "random_c_score": rand_c_score,
                "random_flipped": rand_flipped,
            }
        )

    modality_reliance: dict[str, dict[str, float]] = {}
    if modality_scorers:
        for group_name, fn in modality_scorers.items():
            m_raw = float(fn())
            forward_passes += 1
            m_cal = calibrator.transform_scalar(m_raw)
            m_py = predicted_class_prob(m_cal, pred_class)
            modality_reliance[group_name] = {
                "abs_prob_delta": abs(orig_cal - m_cal),
                "py_drop": orig_py - m_py,
                "flipped": int((m_raw >= calibrator.raw_threshold) != (pred_class == 1)),
            }

    return {
        "raw_score": float(orig_raw),
        "calibrated_prob": float(orig_cal),
        "predicted_class": pred_class,
        "absolute_score_error": abs(orig_raw - expected_raw_score),
        "ranked_concepts": ranked,
        "attributions": attributions,
        "curves": curves,
        "modality_reliance": modality_reliance,
        "model_calls": len(raw_cache) + len(modality_reliance),
        "forward_passes": forward_passes,
        "seconds": perf_counter() - started,
    }
