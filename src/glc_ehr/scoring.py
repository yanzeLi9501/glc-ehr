"""Core GLC-EHR v2.1 continuous confidence scoring and optional GLC-Safe rules.

Implements:
- Leakage-free training-only prior estimation (measurement-only and chronic union priors)
- Guideline screening evidence log-likelihood ratio with chronic attenuation ``c``
- Documentation-quality-weighted narrative term ``T(q, s)``
- Continuous uncalibrated positivity score ``P = expit(logit(pi) + T(q, s) + log(LR))``
  and narrative label confidence ``P`` (if ``y = 1``) or ``1 - P`` (if ``y = 0``), leaving
  unmeasured pairs (state R5) strictly indeterminate (NaN)
- Optional asymmetric GLC-Safe v2.1 reference bands prohibiting negative flags for
  chronic labels and positive proposals for explicitly negated R3 pairs
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from numbers import Real
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from glc_ehr._validation import key_values as _key_values
from glc_ehr.phenotypes import (
    ALL_PHENOTYPES,
    CHRONIC_PHENOTYPES,
    DEFAULT_ATTENUATION,
    SHARED_PHENOTYPES,
    compute_phenotype_margin,
)

SCORE_VERSION = "v2.1"


def _scalar(value: float, name: str) -> float:
    try:
        valid = isinstance(value, Real) and not isinstance(value, bool) and np.isfinite(float(value))
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def _vector(values: np.ndarray, name: str, n: int | None = None) -> np.ndarray:
    """Require aligned real vectors, disallowing accidental NumPy broadcasting."""
    arr = np.asarray(values)
    if arr.ndim != 1 or (n is not None and len(arr) != n):
        raise ValueError(f"{name} must be a one-dimensional array matching the other inputs")
    if arr.dtype.kind not in "biufO":
        raise ValueError(f"{name} must be numeric")
    if arr.dtype.kind == "O":
        # Nullable pandas booleans/integers can represent missing R5 evidence with pd.NA.
        arr = np.where(pd.isna(arr), np.nan, arr)
    try:
        return arr.astype(np.float64, copy=False)
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"{name} must be numeric") from None


def _binary(
    values: np.ndarray, name: str, n: int | None = None, *, where: np.ndarray | None = None,
) -> np.ndarray:
    arr = _vector(values, name, n)
    checked = arr if where is None else arr[where]
    if not ((checked == 0) | (checked == 1)).all():
        raise ValueError(f"{name} must be binary on evaluable rows")
    return arr == 1


def _training_mask(values: np.ndarray | Sequence[bool], n: int) -> np.ndarray:
    mask = np.asarray(values)
    if mask.dtype != bool or mask.shape != (n,):
        raise ValueError("train_mask must be a matching one-dimensional boolean array")
    return mask


def _strength(s: np.ndarray, n: int) -> np.ndarray:
    sv = _vector(s, "s", n)
    if not ((sv >= -0.5) & (sv <= 1.0)).all():
        raise ValueError("Assertion strength s must lie within [-0.5, 1]")
    return sv


def _negation(s: np.ndarray, negated: np.ndarray | None) -> np.ndarray:
    # A hedge can take precedence over an explicit negation in the assertion score.
    return s < 0 if negated is None else (s < 0) | _binary(negated, "negated", len(s))


def _check_margins(m: np.ndarray, avail: np.ndarray, pos: np.ndarray) -> None:
    if np.isinf(m).any() or not np.isfinite(m[avail]).all():
        raise ValueError("Margins must be finite when measured and cannot be infinite")
    # Exactly zero can be positive or negative depending on the cutoff convention.
    if np.any(avail & (((m > 0) & ~pos) | ((m < 0) & pos))):
        raise ValueError("lab_positive disagrees with the measured margin sign")


@dataclass(frozen=True)
class PriorEstimate:
    """Training-only empirical prior summary for a single stratum."""

    phenotype: str
    train_eligible: int
    train_lab_positive: int
    train_r4: int
    train_union_positive: int
    pi_lab: float
    pi_union: float
    pi_eff: float
    prior_source: str
    lab_rule: str
    union_rule: str
    score_version: str = SCORE_VERSION

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _smoothed_rate(k: int, n: int) -> tuple[float, str]:
    if n <= 0:
        return 0.5, "empty_neutral"
    if k == 0 or k == n:
        return (k + 0.5) / (n + 1.0), "half_count"
    return k / float(n), "empirical"


def fit_priors(
    margin: np.ndarray,
    lab_positive: np.ndarray,
    y: np.ndarray,
    train_mask: np.ndarray,
    phenotype: str,
    *,
    chronic_phenotypes: frozenset[str] = CHRONIC_PHENOTYPES,
) -> PriorEstimate:
    """Estimate training-only measurement and union priors on measured training pairs."""
    m = _vector(margin, "margin")
    tr = _training_mask(train_mask, len(m))
    measured_train = tr & np.isfinite(m)
    pos = _binary(lab_positive, "lab_positive", len(m), where=measured_train)
    _check_margins(m, measured_train, pos)
    lab_b = pos[measured_train]
    txt_b = _binary(y, "y", len(m), where=measured_train)[measured_train]
    n = int(len(lab_b))
    k_lab = int(lab_b.sum())
    k_r4 = int((~lab_b & txt_b).sum())
    k_union = int((lab_b | txt_b).sum())
    if k_union != k_lab + k_r4:
        raise AssertionError("Union count identity failed")

    pi_lab, lab_rule = _smoothed_rate(k_lab, n)
    pi_union, union_rule = _smoothed_rate(k_union, n)
    is_chronic = phenotype in chronic_phenotypes
    return PriorEstimate(
        phenotype=phenotype,
        train_eligible=n,
        train_lab_positive=k_lab,
        train_r4=k_r4,
        train_union_positive=k_union,
        pi_lab=pi_lab,
        pi_union=pi_union,
        pi_eff=pi_union if is_chronic else pi_lab,
        prior_source="union" if is_chronic else "lab",
        lab_rule=lab_rule,
        union_rule=union_rule,
    )


def compute_lab_log_lr(
    margin: np.ndarray,
    attenuation: float,
    *,
    beta: float = 1.5,
) -> np.ndarray:
    """Compute the bounded, chronic-attenuated screening evidence log-multiplier ``log(LR)``."""
    attenuation = _scalar(attenuation, "attenuation")
    beta = _scalar(beta, "beta")
    if not (0.0 <= attenuation < 1.0):
        raise ValueError(f"attenuation c must lie in [0, 1), got {attenuation!r}")
    if beta < 0:
        raise ValueError("beta must be non-negative")
    m = _vector(margin, "margin")
    if np.isinf(m).any():
        raise ValueError("Infinite margin values are not allowed")
    # Equivalent to clipping expit(beta * m) to [0.01, 0.99], avoiding round trips
    # through probabilities at policy thresholds.
    bound = np.log(99.0)
    with np.errstate(over="ignore"):
        out = np.clip(beta * m, -bound, bound)
    if attenuation:
        below = out < 0
        out[below] = np.log1p((1.0 - attenuation) * np.expm1(out[below]))
    return out


def compute_text_term(
    q: np.ndarray,
    s: np.ndarray,
    *,
    eps: float = 0.4,
) -> np.ndarray:
    """Compute the documentation-quality-weighted narrative evidence term ``T(q, s)``."""
    qv = _vector(q, "q")
    sv = _strength(s, len(qv))
    eps = _scalar(eps, "eps")
    if eps < 0:
        raise ValueError("eps must be non-negative")
    if not ((qv >= 0.0) & (qv <= 1.0)).all():
        raise ValueError("Documentation quality q must lie within [0, 1]")
    return np.where(sv == 0.0, -eps * qv, (0.6 + 1.6 * qv) * sv)


def assign_concordance_state(
    lab_available: np.ndarray,
    lab_positive: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """Partition pairs into concordance states R1, R2, R3, R4, and R5 (unmeasured)."""
    avail = _binary(lab_available, "lab_available")
    pos = _binary(lab_positive, "lab_positive", len(avail), where=avail)
    yv = _binary(y, "y", len(avail))
    return np.select(
        [~avail, pos & (yv == 1), (~pos) & (yv == 0), pos & (yv == 0)],
        ["R5", "R1", "R2", "R3"],
        default="R4",
    )


def apply_glc_safe(
    P: np.ndarray,
    y: np.ndarray,
    lab_available: np.ndarray,
    lab_positive: np.ndarray,
    log_lr: np.ndarray,
    s: np.ndarray,
    *,
    is_chronic: bool,
    negated: np.ndarray | None = None,
) -> np.ndarray:
    """Apply optional asymmetric GLC-Safe v2.1 rules.

    Guarantees by construction:
    - R5 (unmeasured) -> ``'indeterminate'``
    - R1 never receives ``'flag_negative'``
    - R3 never receives ``'accept_negative'``
    - Explicitly negated R3 (``s < 0`` or ``negated``) never receives ``'relabel_positive'``
    - Chronic phenotypes never receive ``'flag_negative'``
    """
    if not isinstance(is_chronic, (bool, np.bool_)):
        raise ValueError("is_chronic must be boolean")
    avail = _binary(lab_available, "lab_available")
    n = len(avail)
    pos = _binary(lab_positive, "lab_positive", n, where=avail)
    yv = _binary(y, "y", n)
    pv = _vector(P, "P", n)
    ll = _vector(log_lr, "log_lr", n)
    neg = _negation(_strength(s, n), negated)
    if not ((pv[avail] >= 0) & (pv[avail] <= 1)).all() or not np.isfinite(ll[avail]).all():
        raise ValueError("Measured rows require P in [0, 1] and finite log_lr")

    r1 = avail & pos & (yv == 1)
    r2 = avail & (~pos) & (yv == 0)
    r3 = avail & pos & (yv == 0)
    r4 = avail & (~pos) & (yv == 1)

    actions = np.full(len(yv), "review", dtype=object)
    actions[~avail] = "indeterminate"
    actions[r1 & ((pv >= 0.80) | (ll >= 0.5))] = "accept_positive"
    actions[r2 & ((pv <= 0.20) | (ll <= -0.5))] = "accept_negative"
    actions[r3 & ~neg & ((pv >= 0.85) | (ll >= 2.25))] = "relabel_positive"
    if not is_chronic:
        actions[r4 & (pv <= 0.15) & (ll <= -2.0)] = "flag_negative"
    return actions


def apply_symmetric_policy(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Symmetric threshold comparator (provided solely for sensitivity auditing)."""
    pv = _vector(P, "P")
    yv = _binary(y, "y", len(pv))
    if np.any((pv < 0) | (pv > 1)):
        raise ValueError("P must lie within [0, 1] or be NaN")
    return np.select(
        [~np.isfinite(pv), (yv == 0) & (pv <= 0.20), (yv == 1) & (pv >= 0.80), (yv == 0) & (pv >= 0.85), (yv == 1) & (pv <= 0.15)],
        ["indeterminate", "accept_negative", "accept_positive", "relabel_positive", "flag_negative"],
        default="review",
    )


def score_pairs(
    margin: np.ndarray,
    lab_available: np.ndarray,
    lab_positive: np.ndarray,
    q: np.ndarray,
    s: np.ndarray,
    y: np.ndarray,
    prior: float,
    attenuation: float,
    *,
    is_chronic: bool,
    beta: float = 1.5,
    eps: float = 0.4,
    negated: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute scores and GLC-Safe actions for aligned one-dimensional vectors.

    Use finite ``q`` in [0, 1], ``s`` in [-0.5, 1] and binary ``y`` for all pairs.
    Pass optional negation flags to preserve mixed hedged/negated mentions.
    Unavailable pairs retain their narrative features but no laboratory evidence.
    """
    prior = _scalar(prior, "prior")
    if not (0.0 < prior < 1.0):
        raise ValueError(f"prior must lie strictly in (0, 1), got {prior!r}")
    m = _vector(margin, "margin")
    n = len(m)
    avail = _binary(lab_available, "lab_available", n)
    pos = _binary(lab_positive, "lab_positive", n, where=avail)
    _check_margins(m, avail, pos)
    m = np.where(avail, m, np.nan)
    qv = _vector(q, "q", n)
    sv = _vector(s, "s", n)
    yv = _binary(y, "y", n).astype(np.int8)
    neg = _negation(sv, negated)

    ll = compute_lab_log_lr(m, attenuation=attenuation, beta=beta)
    text_term = compute_text_term(qv, sv, eps=eps)
    eta = np.where(avail, float(logit(prior)) + text_term + ll, np.nan)
    P = np.clip(expit(eta), np.finfo(float).smallest_subnormal, np.nextafter(1.0, 0.0))
    confidence = np.where(avail, np.where(yv == 1, P, 1.0 - P), np.nan)
    state = assign_concordance_state(avail, pos, yv)
    glc_safe = apply_glc_safe(P, yv, avail, pos, ll, sv, is_chronic=is_chronic, negated=neg)

    return pd.DataFrame(
        {
            "lab_available": avail.astype(np.int8),
            "lab_positive": np.where(avail, pos.astype(np.float64), np.nan),
            "margin": m,
            "q": qv,
            "s": sv,
            "negated": neg.astype(np.int8),
            "y": yv,
            "state": state,
            "log_lr": ll,
            "text_term": text_term,
            "eta": eta,
            "P": P,
            "confidence": confidence,
            "glc_safe": glc_safe,
        }
    )


_RESULT_COLUMNS = set(PriorEstimate.__dataclass_fields__) | {
    "lab_available", "lab_positive", "margin", "q", "s", "negated", "y", "state",
    "log_lr", "text_term", "eta", "P", "confidence", "glc_safe", "prior_eff",
    "attenuation", "target", "weight", "triage_tier", "triage_priority", "review_rank",
}


def _cohort_partition(
    df: pd.DataFrame,
    train_mask: np.ndarray | Sequence[bool] | None,
    split_col: str,
    train_label: str,
) -> np.ndarray:
    train = None if train_mask is None else _training_mask(train_mask, len(df))
    if split_col in df.columns:
        labels = _key_values(df, split_col)
        from_split = (labels == train_label).to_numpy(dtype=bool)
        if train is not None and not np.array_equal(train, from_split):
            raise ValueError("train_mask conflicts with training membership in split_col")
        train = from_split
    elif train is not None:
        labels = pd.Series(train, index=df.index)
    else:
        raise ValueError("Provide train_mask or a split column containing training stays")
    if not train.any():
        raise ValueError("At least one training stay is required")
    if "patient_id" in df.columns:
        patients = _key_values(df, "patient_id")
        if (labels.groupby(patients, sort=False).nunique() > 1).any():
            raise ValueError("Each patient_id must belong to a single partition")
    return train


def score_cohort(
    df: pd.DataFrame,
    *,
    phenotypes: Sequence[str] = SHARED_PHENOTYPES,
    train_mask: np.ndarray | Sequence[bool] | None = None,
    split_col: str = "split",
    train_label: str = "train",
    id_col: str = "encounter_id",
    stratum_col: str | None = None,
    value_suffix: str = "first",
    apply_persistence: bool = True,
    attenuation_map: Mapping[str, float] | None = None,
    chronic_phenotypes: frozenset[str] = CHRONIC_PHENOTYPES,
    precomputed_narrative: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """End-to-end GLC-EHR v2.1 scoring across a stay-level cohort DataFrame.

    Fits training-only templates, length percentiles, and priors (optionally stratified by
    ``stratum_col``, such as hospital or site) strictly on training stays, then scores all
    stays. Each stratum needs a training stay. A supplied ``patient_id`` must
    be disjoint across partitions. A positional boolean ``train_mask`` must
    agree with the training labels when ``split_col`` exists. For a custom
    mask without split labels, set ``split_col`` to an unused column name.

    Precomputed narrative features must be fitted on the same training
    partition by the caller. Supply one row per stay and phenotype, with
    columns ``id_col``, ``phenotype``, ``q``, ``s``, ``y``, and optionally ``negated``.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(scores_df, priors_df)`` where ``scores_df`` has one row per ``(encounter_id, phenotype)``
        and ``priors_df`` summarizes the training-only priors per stratum and phenotype.
    """
    from glc_ehr.parser import compute_documentation_quality

    if not isinstance(df, pd.DataFrame) or df.empty or not df.columns.is_unique:
        raise ValueError("Expected a nonempty cohort DataFrame with unique column names")
    keys = [id_col, split_col] + ([] if stratum_col is None else [stratum_col])
    if any(not isinstance(k, str) or not k.strip() for k in keys):
        raise ValueError("Key column names must be nonblank strings")
    if len(set(keys)) != len(keys) or _RESULT_COLUMNS.intersection(keys):
        raise ValueError("Key column names must be distinct and cannot overwrite result columns")
    if _key_values(df, id_col).duplicated().any():
        raise ValueError(f"Column {id_col!r} must contain unique stay identifiers")
    tr_all = _cohort_partition(df, train_mask, split_col, train_label)
    if phenotypes is None:
        raise ValueError("Specify one or more known phenotypes")
    phenotypes = tuple(phenotypes)
    if not phenotypes or any(not isinstance(p, str) or p not in ALL_PHENOTYPES for p in phenotypes):
        raise ValueError("Specify one or more known phenotypes")
    if len(set(phenotypes)) != len(phenotypes):
        raise ValueError("Duplicate phenotypes are not allowed")

    if precomputed_narrative is not None:
        required = {id_col, "phenotype", "q", "s", "y"}
        if (not isinstance(precomputed_narrative, pd.DataFrame)
                or not precomputed_narrative.columns.is_unique
                or not required.issubset(precomputed_narrative.columns)):
            raise ValueError("precomputed_narrative needs unique columns including ID, phenotype, q, s, y")
        _key_values(precomputed_narrative, id_col)
        _key_values(precomputed_narrative, "phenotype")
        narrative = precomputed_narrative.set_index(["phenotype", id_col])
        if not narrative.index.is_unique:
            raise ValueError("Duplicate stay-phenotype pairs in precomputed_narrative")

    c_map = dict(DEFAULT_ATTENUATION)
    if attenuation_map:
        c_map.update(attenuation_map)

    strata = _key_values(df, stratum_col) if stratum_col is not None else pd.Series("default", index=df.index)

    score_parts: list[pd.DataFrame] = []
    prior_rows: list[dict[str, object]] = []

    for stratum in strata.unique():
        sub_mask = (strata == stratum).to_numpy(dtype=bool)
        sub_df = df.loc[sub_mask].reset_index(drop=True)
        sub_tr = tr_all[sub_mask]
        if not sub_tr.any():
            raise ValueError("Each stratum requires at least one training stay")

        if precomputed_narrative is None:
            _, _, per_pheno = compute_documentation_quality(
                sub_df,
                train_mask=sub_tr,
                phenotypes=phenotypes,
            )
        else:
            per_pheno = None

        for pheno in phenotypes:
            margin, avail, pos = compute_phenotype_margin(
                sub_df,
                pheno,
                value_suffix=value_suffix,
                apply_persistence=apply_persistence,
            )
            if per_pheno is not None:
                q = per_pheno[pheno]["q"]
                s = per_pheno[pheno]["s"]
                y = per_pheno[pheno]["y"]
                negated = per_pheno[pheno]["negated"]
            else:
                pairs = pd.MultiIndex.from_product([[pheno], sub_df[id_col]])
                indexer = narrative.index.get_indexer(pairs)
                if (indexer < 0).any():
                    raise ValueError("Missing stay-phenotype pairs in precomputed_narrative")
                sub_n = narrative.iloc[indexer]
                q = sub_n["q"].to_numpy()
                s = sub_n["s"].to_numpy()
                y = sub_n["y"].to_numpy()
                negated = sub_n["negated"].to_numpy() if "negated" in sub_n else None

            prior_est = fit_priors(
                margin,
                pos,
                y,
                sub_tr,
                pheno,
                chronic_phenotypes=chronic_phenotypes,
            )
            pr_rec = prior_est.to_dict()
            if stratum_col is not None:
                pr_rec[stratum_col] = stratum
            pr_rec["attenuation"] = c_map[pheno]
            prior_rows.append(pr_rec)

            scored = score_pairs(
                margin,
                avail,
                pos,
                q,
                s,
                y,
                prior=prior_est.pi_eff,
                attenuation=c_map[pheno],
                is_chronic=(pheno in chronic_phenotypes),
                negated=negated,
            )
            scored.insert(0, "phenotype", pheno)
            scored.insert(0, id_col, sub_df[id_col].to_numpy())
            if stratum_col is not None:
                scored.insert(1, stratum_col, stratum)
            if split_col in sub_df.columns:
                scored.insert(2 if stratum_col is not None else 1, split_col, sub_df[split_col].to_numpy())
            scored["prior_eff"] = prior_est.pi_eff
            scored["prior_source"] = prior_est.prior_source
            scored["score_version"] = SCORE_VERSION
            score_parts.append(scored)

    return pd.concat(score_parts, ignore_index=True), pd.DataFrame(prior_rows)
