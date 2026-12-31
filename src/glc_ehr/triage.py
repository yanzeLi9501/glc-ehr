"""GLC Triage v2.1 (Tiered-ECDF) chart-review prioritization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd
from scipy.special import expit

from glc_ehr._validation import check_pairs, key_values, score_arrays
from glc_ehr.phenotypes import CHRONIC_PHENOTYPES, DEFAULT_ATTENUATION


@dataclass(frozen=True)
class TriageReference:
    """Sorted concordant-pair (R1/R2) weighted disagreement arrays fitted strictly on training data."""

    ecdf_by_key: dict[tuple[str, str], np.ndarray]
    stratum_col: str | None
    attenuation_map: Mapping[str, float] | None = None
    chronic_phenotypes: frozenset[str] = CHRONIC_PHENOTYPES
    score_col: str = "P"


def _strata(df: pd.DataFrame, col: str | None) -> np.ndarray:
    if col is None:
        return np.full(len(df), "default", dtype=object)
    return key_values(df, col).to_numpy()


def weighted_disagreement(
    prob: np.ndarray,
    y: np.ndarray,
    state: np.ndarray,
    s: np.ndarray,
    phenotypes: np.ndarray,
    *,
    negated: np.ndarray | None = None,
    attenuation_map: Mapping[str, float] | None = None,
    chronic_phenotypes: frozenset[str] = CHRONIC_PHENOTYPES,
) -> np.ndarray:
    """Compute weighted disagreement ``D(x) = f * ((1 - y) * x + y * (1 - x))``.

    Weighting factor ``f``:
    - ``1 - c`` for chronic ``y = 1`` pairs (R1, R4)
    - ``0.5`` for explicitly negated R3 pairs (``s < 0`` or explicit flag)
    - ``1.0`` otherwise
    """
    x = np.asarray(prob, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    st = np.asarray(state, dtype=str)
    sv = np.asarray(s, dtype=np.float64)
    ph = np.asarray(phenotypes, dtype=object)
    check_pairs(x, yv, st, sv, ph)
    neg = sv < 0.0
    if negated is not None:
        flag = np.asarray(negated)
        if flag.shape != x.shape or not np.isin(flag, [0, 1]).all():
            raise ValueError("negated must be a binary vector matching prob")
        neg |= flag == 1

    c_map = dict(DEFAULT_ATTENUATION)
    if attenuation_map:
        c_map.update(attenuation_map)
    if any(not 0 <= c < 1 for c in c_map.values()):
        raise ValueError("Attenuation must lie in [0, 1)")

    c_vals = np.array([c_map.get(p, 0.0) if p in chronic_phenotypes else 0.0 for p in ph], dtype=np.float64)
    f = np.where(
        yv == 1,
        1.0 - c_vals,
        np.where((st == "R3") & neg, 0.5, 1.0),
    )
    return f * np.where(yv == 1, 1.0 - x, x)


def fit_triage_reference(
    train_scores_df: pd.DataFrame,
    *,
    stratum_col: str | None = None,
    score_col: str = "P",
    attenuation_map: Mapping[str, float] | None = None,
    chronic_phenotypes: frozenset[str] = CHRONIC_PHENOTYPES,
) -> TriageReference:
    """Fit within-stratum, within-phenotype empirical reference distributions on concordant (R1/R2) training pairs."""
    p, y, st, s, ph, neg = score_arrays(train_scores_df, score_col)
    strata = _strata(train_scores_df, stratum_col)
    conc = (st == "R1") | (st == "R2")
    if not conc.any():
        raise ValueError("No finite concordant (R1/R2) training rows available for ECDF reference")

    d_vals = weighted_disagreement(
        p[conc], y[conc], st[conc], s[conc], ph[conc], negated=neg[conc],
        attenuation_map=attenuation_map,
        chronic_phenotypes=chronic_phenotypes,
    )
    groups = pd.DataFrame({"stratum": strata[conc], "phenotype": ph[conc], "d": d_vals})
    ecdf_by_key = {
        key: np.sort(grp["d"].to_numpy())
        for key, grp in groups.groupby(["stratum", "phenotype"], sort=False)
    }
    return TriageReference(
        ecdf_by_key, stratum_col, dict(attenuation_map or {}), chronic_phenotypes, score_col
    )


def rank_for_review(
    scores_df: pd.DataFrame,
    reference: TriageReference,
    *,
    score_col: str | None = None,
    attenuation_map: Mapping[str, float] | None = None,
    chronic_phenotypes: frozenset[str] | None = None,
    id_col: str = "encounter_id",
) -> pd.DataFrame:
    """Rank measured admission-phenotype pairs for manual chart review (GLC triage v2.1).

    - Tier 1 (discordant R3/R4): ranked descending by prior-free ``D(expit(T(q, s) + log(LR)))``
    - Tier 2 (concordant R1/R2): ranked descending by within-stratum training ECDF of ``D(P)``
    - Unmeasured R5 rows receive NaN priority and are placed after all measured rows.
    - Ties use lexical identifier and phenotype order, then original row order.
      Without an identifier column ties retain input order.
    """
    required = {"text_term", "log_lr"}
    missing = required - set(scores_df.columns)
    if missing:
        raise ValueError(f"scores_df missing required columns: {sorted(missing)}")

    if score_col is None:
        score_col = reference.score_col
    if attenuation_map is None:
        attenuation_map = reference.attenuation_map
    if chronic_phenotypes is None:
        chronic_phenotypes = reference.chronic_phenotypes
    P, yv, st, sv, ph, neg = score_arrays(scores_df, score_col)
    strata = _strata(scores_df, reference.stratum_col)
    text = scores_df["text_term"].to_numpy(dtype=np.float64, na_value=np.nan)
    ll = scores_df["log_lr"].to_numpy(dtype=np.float64, na_value=np.nan)
    if np.any((st != "R5") & (~np.isfinite(text) | ~np.isfinite(ll))):
        raise ValueError("Measured pairs require finite text_term and log_lr")
    ev_prob = expit(np.where(st == "R5", np.nan, text + ll))

    d_pf = weighted_disagreement(
        ev_prob, yv, st, sv, ph, negated=neg, attenuation_map=attenuation_map, chronic_phenotypes=chronic_phenotypes
    )
    d_p = weighted_disagreement(
        P, yv, st, sv, ph, negated=neg, attenuation_map=attenuation_map, chronic_phenotypes=chronic_phenotypes
    )

    is_disc = (st == "R3") | (st == "R4")
    is_conc = (st == "R1") | (st == "R2")
    tier = np.where(is_disc, 1, np.where(is_conc, 2, 3))
    priority = np.full(len(scores_df), np.nan, dtype=np.float64)

    priority[is_disc] = 1.0 + d_pf[is_disc]

    for idx in np.flatnonzero(is_conc):
        ref = reference.ecdf_by_key.get((strata[idx], ph[idx]))
        if ref is None or len(ref) == 0:
            priority[idx] = 0.0
        else:
            priority[idx] = np.searchsorted(ref, d_p[idx], side="right") / len(ref)

    out = scores_df.copy()
    out["triage_tier"] = tier
    out["triage_priority"] = priority
    # Sort Tier 1 descending, then Tier 2 descending, then Tier 3 (R5) last
    sort_key = np.where(np.isfinite(priority), -priority, np.inf)
    if id_col in scores_df:
        ids = key_values(scores_df, id_col).to_numpy()
        order = np.lexsort((ph, ids, sort_key, tier))
    else:
        order = np.lexsort((sort_key, tier))
    out = out.iloc[order].reset_index(drop=True)
    out["review_rank"] = np.arange(1, len(out) + 1, dtype=np.int64)
    return out
