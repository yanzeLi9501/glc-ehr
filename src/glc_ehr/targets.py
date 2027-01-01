"""GLC-Soft confidence-weighted soft targets and symmetric soft-target class balancing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from glc_ehr._validation import score_arrays
from glc_ehr.phenotypes import CHRONIC_PHENOTYPES


def build_glc_soft_targets(
    scores_df: pd.DataFrame,
    *,
    alpha: float = 0.25,
    negated_r3_weight: float = 0.25,
    r5_weight: float = 0.5,
    score_col: str = "P",
    chronic_phenotypes: frozenset[str] = CHRONIC_PHENOTYPES,
) -> pd.DataFrame:
    """Construct GLC-Soft training targets ``target`` and example weights ``weight``.

    Rules per concordance state:
    - R1 / R2: hard narrative target ``y`` with weight 1.0
    - Non-negated R3: soft target ``alpha * P`` (default ``0.25 * P``), weight 1.0
    - Negated R3 (``s < 0`` or explicit flag): target 0.0, weight ``negated_r3_weight`` (default 0.25)
    - R4 (chronic): target 1.0, weight ``0.5 + 0.5 * P``
    - R4 (non-chronic): target 1.0, weight ``P``
    - R5 (unmeasured): retains narrative label ``y`` with weight ``r5_weight`` (default 0.5)
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must lie in [0, 1], got {alpha!r}")
    if not all(np.isfinite(w) and w >= 0 for w in (negated_r3_weight, r5_weight)):
        raise ValueError("Example weights must be finite and non-negative")

    P, y, state, _, _, negated = score_arrays(scores_df, score_col)
    is_chronic = scores_df["phenotype"].isin(chronic_phenotypes).to_numpy()

    target = y.copy()
    weight = np.ones(len(scores_df), dtype=np.float64)

    r3_ok = (state == "R3") & ~negated
    r3_neg = (state == "R3") & negated
    r4 = state == "R4"
    r5 = state == "R5"

    target[r3_ok] = alpha * P[r3_ok]
    target[r3_neg] = 0.0
    weight[r3_neg] = float(negated_r3_weight)
    weight[r4] = np.where(is_chronic[r4], 0.5 + 0.5 * P[r4], P[r4])
    weight[r5] = float(r5_weight)

    out = scores_df.copy()
    out["target"] = target
    out["weight"] = weight
    return out


def compute_softsym_weights(
    targets: np.ndarray,
    weights: np.ndarray,
    *,
    max_ratio: float = 20.0,
) -> np.ndarray:
    """Compute symmetric soft-target class-balancing weights ``W = g * w * (1 + (r - 1) * t)``.

    A positive scalar weight preserves the minimizer of binary cross-entropy.
    Each nonzero task is normalized to mean weight 1. All-zero tasks remain zero.
    Supports 1D vectors ``(N,)`` or 2D multi-task matrices ``(N, K)``.
    """
    t = np.asarray(targets, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if t.ndim not in (1, 2) or not np.isfinite(max_ratio) or max_ratio < 1.0:
        raise ValueError("Expected 1D or 2D targets and a finite max_ratio >= 1")
    if t.shape != w.shape:
        raise ValueError(f"targets shape {t.shape} != weights shape {w.shape}")
    if np.any(~np.isfinite(t)) or np.any((t < 0.0) | (t > 1.0)):
        raise ValueError("targets must be finite values in [0, 1]")
    if np.any(~np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("weights must be finite non-negative values")

    n_rows = t.shape[0]
    if n_rows == 0:
        return np.empty_like(t, dtype=np.float64)

    # Scale the counts and their unit pseudocount together to avoid overflow.
    scale = np.maximum(1.0, w.max(axis=0))
    with np.errstate(under="ignore"):  # The rescaled pseudocount can be subnormal.
        scaled = w / scale
        pos = (scaled * t).sum(axis=0) + 1.0 / scale
        neg = (scaled * (1.0 - t)).sum(axis=0) + 1.0 / scale
        r = np.clip(np.sqrt(neg) / np.sqrt(pos), 1.0, max_ratio)
        raw = scaled * (1.0 + (r - 1.0) * t)
        mass = raw.sum(axis=0)
        return n_rows * np.divide(raw, mass, out=np.zeros_like(raw), where=mass > 0)
