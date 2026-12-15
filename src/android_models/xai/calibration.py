"""Validation-only Platt probability calibration for cross-family XAI comparison.

Reference:
- Platt, J. (1999). Probabilistic Outputs for Support Vector Machines.
- Guo, C. et al. (2017). On Calibration of Modern Neural Networks (ICML 2017).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

PROB_EPS = 1e-6


def _to_logit_space(raw: np.ndarray, score_kind: str) -> np.ndarray:
    values = np.asarray(raw, dtype=np.float64)
    if score_kind in {"margin", "logit"}:
        return values
    if score_kind == "probability":
        clipped = np.clip(values, PROB_EPS, 1.0 - PROB_EPS)
        return np.log(clipped / (1.0 - clipped))
    raise ValueError(f"unsupported score_kind for calibration: {score_kind}")


def expected_calibration_error(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10
) -> float:
    """Compute Expected Calibration Error (ECE) with uniform probability bins."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    if y.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += float(mask.mean()) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(ece)


@dataclass(frozen=True)
class PlattCalibrator:
    """Monotonic sigmoid calibrator mapping raw model scores to calibrated P(malware)."""

    score_kind: str
    coef: float
    intercept: float
    raw_threshold: float
    calibrated_threshold: float
    validation_brier_raw: float | None
    validation_brier_calibrated: float
    validation_ece_raw: float | None
    validation_ece_calibrated: float

    def transform_scalar(self, raw_score: float) -> float:
        z = float(_to_logit_space(np.asarray([raw_score]), self.score_kind)[0])
        logit = self.coef * z + self.intercept
        # Numerically stable sigmoid.
        if logit >= 0:
            exp_neg = float(np.exp(-logit))
            return 1.0 / (1.0 + exp_neg)
        exp_pos = float(np.exp(logit))
        return exp_pos / (1.0 + exp_pos)

    def transform_array(self, raw_scores: np.ndarray) -> np.ndarray:
        z = _to_logit_space(raw_scores, self.score_kind)
        logits = self.coef * z + self.intercept
        return np.where(
            logits >= 0,
            1.0 / (1.0 + np.exp(-np.clip(logits, -500.0, 500.0))),
            np.exp(np.clip(logits, -500.0, 500.0))
            / (1.0 + np.exp(np.clip(logits, -500.0, 500.0))),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "platt_logistic_validation",
            "score_kind": self.score_kind,
            "coef": self.coef,
            "intercept": self.intercept,
            "raw_threshold": self.raw_threshold,
            "calibrated_threshold": self.calibrated_threshold,
            "validation_brier_raw": self.validation_brier_raw,
            "validation_brier_calibrated": self.validation_brier_calibrated,
            "validation_ece_raw": self.validation_ece_raw,
            "validation_ece_calibrated": self.validation_ece_calibrated,
        }


def fit_platt_calibrator(
    validation_raw_scores: np.ndarray,
    validation_labels: np.ndarray,
    score_kind: str,
    raw_threshold: float,
) -> PlattCalibrator:
    """Fit Platt scaling strictly on frozen validation predictions."""
    y = np.asarray(validation_labels, dtype=np.int64)
    raw = np.asarray(validation_raw_scores, dtype=np.float64)
    if len(np.unique(y)) < 2:
        raise ValueError("Platt calibration requires both classes in validation")
    z = _to_logit_space(raw, score_kind)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(z[:, None], y)
    coef = float(lr.coef_[0, 0])
    intercept = float(lr.intercept_[0])
    if coef <= 0.0:
        raise ValueError(f"Non-monotonic Platt calibrator slope ({coef}) on validation")

    cal_val = lr.predict_proba(z[:, None])[:, 1]
    brier_cal = float(brier_score_loss(y, cal_val))
    ece_cal = expected_calibration_error(y, cal_val)

    if score_kind == "probability":
        raw_probs = np.clip(raw, 0.0, 1.0)
        brier_raw: float | None = float(brier_score_loss(y, raw_probs))
        ece_raw: float | None = expected_calibration_error(y, raw_probs)
    elif score_kind == "logit":
        raw_probs = 1.0 / (1.0 + np.exp(-np.clip(raw, -500.0, 500.0)))
        brier_raw = float(brier_score_loss(y, raw_probs))
        ece_raw = expected_calibration_error(y, raw_probs)
    else:
        brier_raw = None
        ece_raw = None

    placeholder = PlattCalibrator(
        score_kind=score_kind,
        coef=coef,
        intercept=intercept,
        raw_threshold=float(raw_threshold),
        calibrated_threshold=0.5,
        validation_brier_raw=brier_raw,
        validation_brier_calibrated=brier_cal,
        validation_ece_raw=ece_raw,
        validation_ece_calibrated=ece_cal,
    )
    cal_thr = placeholder.transform_scalar(float(raw_threshold))
    return PlattCalibrator(
        score_kind=score_kind,
        coef=coef,
        intercept=intercept,
        raw_threshold=float(raw_threshold),
        calibrated_threshold=cal_thr,
        validation_brier_raw=brier_raw,
        validation_brier_calibrated=brier_cal,
        validation_ece_raw=ece_raw,
        validation_ece_calibrated=ece_cal,
    )
