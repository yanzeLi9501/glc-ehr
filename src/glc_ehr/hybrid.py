"""Optional prior-centered log-odds residual fusion for hybrid neural-formula scoring."""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit


def _check_settings(prob_eps: float, clip_bound: float) -> None:
    if not 0.0 < prob_eps < 0.5 or 1.0 - prob_eps == 1.0:
        raise ValueError("prob_eps must give distinct clipping limits strictly inside (0, 1)")
    if not np.isfinite(clip_bound) or clip_bound < 0.0:
        raise ValueError("clip_bound must be finite and non-negative")


def _prior(prior_ref: np.ndarray | float, shape: tuple[int, ...]) -> np.ndarray:
    pi = np.asarray(prior_ref, dtype=np.float64)
    if not np.all((pi > 0.0) & (pi < 1.0)):
        raise ValueError("prior_ref must lie strictly in (0, 1)")
    return np.broadcast_to(pi, shape)


def compute_residual_log_odds(
    prob: np.ndarray,
    prior_ref: np.ndarray | float,
    *,
    prob_eps: float = 1e-4,
    clip_bound: float = 6.0,
) -> np.ndarray:
    """Compute bounded prior-centered log-odds residual ``clip(logit(clip(p)) - logit(pi), -B, B)``.

    Missing probabilities propagate as NaN. The prior must broadcast to the probability
    array without adding new dimensions.
    """
    _check_settings(prob_eps, clip_bound)
    p = np.asarray(prob, dtype=np.float64)
    pi = _prior(prior_ref, p.shape)
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("prob must contain probabilities in [0, 1] or NaN")
    p_clip = np.clip(p, prob_eps, 1.0 - prob_eps)
    delta = logit(p_clip) - logit(pi)
    return np.clip(delta, -clip_bound, clip_bound)


def fuse_neural_residuals(
    eta_formula: np.ndarray,
    prior_ref: np.ndarray | float,
    *,
    p_text: np.ndarray | None = None,
    p_lab: np.ndarray | None = None,
    w_text: float = 0.30,
    w_lab: float = 0.25,
    prob_eps: float = 1e-4,
    clip_bound: float = 6.0,
    missing_prob_fill: float = 0.5,
) -> np.ndarray:
    """Combine GLC-EHR formula log-odds ``eta_formula`` with optional out-of-fold neural residuals.

    Formula:
        ``P_hybrid = expit(eta_formula + w_text * delta_text + w_lab * delta_lab)``

    An absent modality contributes zero. Within a supplied modality, missing probabilities
    use ``missing_prob_fill`` (0.5 by default, which can produce a nonzero residual).
    Unmeasured pairs where ``eta_formula`` is NaN remain strictly NaN (indeterminate).
    """
    eta = np.asarray(eta_formula, dtype=np.float64)
    _check_settings(prob_eps, clip_bound)
    pi = _prior(prior_ref, eta.shape)
    if np.isinf(eta).any() or not np.isfinite([w_text, w_lab]).all():
        raise ValueError("eta_formula cannot be infinite and weights must be finite")
    if not 0.0 <= missing_prob_fill <= 1.0:
        raise ValueError("missing_prob_fill must lie in [0, 1]")
    total = eta.copy()
    for prob, weight in ((p_text, w_text), (p_lab, w_lab)):
        if prob is None:
            continue
        p = np.asarray(prob, dtype=np.float64)
        if p.shape != eta.shape:
            raise ValueError("Modality probabilities must match eta_formula shape")
        delta = compute_residual_log_odds(
            np.where(np.isnan(p), missing_prob_fill, p), pi, prob_eps=prob_eps, clip_bound=clip_bound
        )
        with np.errstate(over="raise", invalid="raise"):
            try:
                total += weight * delta
            except FloatingPointError:
                raise ValueError("Weighted residual exceeds the finite log-odds range") from None
    return expit(total)
