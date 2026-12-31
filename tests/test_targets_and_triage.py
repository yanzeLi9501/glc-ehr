"""Unit tests for GLC-Soft targets, SoftSym class balancing, and Tiered-ECDF triage."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from glc_ehr.scoring import score_cohort
from glc_ehr.synthetic import generate_synthetic_cohort
from glc_ehr.targets import build_glc_soft_targets, compute_softsym_weights
from glc_ehr.triage import fit_triage_reference, rank_for_review, weighted_disagreement


def test_glc_soft_targets_all_states() -> None:
    df = pd.DataFrame(
        {
            "phenotype": ["diabetes", "diabetes", "diabetes", "diabetes", "diabetes", "anemia", "anemia"],
            "state": ["R1", "R2", "R3", "R3", "R4", "R4", "R5"],
            "y": [1, 0, 0, 0, 1, 1, 1],
            "s": [1.0, 0.0, 0.0, -0.5, 0.75, 0.75, 0.75],
            "P": [0.92, 0.08, 0.80, 0.80, 0.40, 0.40, np.nan],
        }
    )
    out = build_glc_soft_targets(df, alpha=0.25)
    assert np.allclose(out["target"], [1.0, 0.0, 0.20, 0.0, 1.0, 1.0, 1.0])
    assert np.allclose(out["weight"], [1.0, 1.0, 1.0, 0.25, 0.70, 0.40, 0.50])


def test_softsym_weights_hard_and_soft_properties() -> None:
    # For hard targets t in {0, 1}, positive-to-negative weight ratio equals r = sqrt((A - S + 1) / (S + 1))
    t = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    w = np.ones_like(t)
    eff = compute_softsym_weights(t, w)
    expected_r = math.sqrt((5.0 - 1.0 + 1.0) / (1.0 + 1.0))
    assert math.isclose(eff[0] / eff[1], expected_r, rel_tol=1e-12)
    assert math.isclose(float(eff.sum()), 5.0, rel_tol=1e-12)

    # Multi-task 2D support
    t2 = np.column_stack([t, np.array([0.2, 0.8, 0.1, 0.0, 0.9])])
    w2 = np.ones_like(t2)
    eff2 = compute_softsym_weights(t2, w2)
    assert eff2.shape == t2.shape
    assert np.allclose(eff2.sum(axis=0), [5.0, 5.0])


def test_tiered_ecdf_triage_strict_tier_ordering_and_factors() -> None:
    # Direct weighted disagreement check
    d = weighted_disagreement(
        prob=np.array([0.3, 0.8, 0.8, 0.2]),
        y=np.array([1, 0, 0, 1]),
        state=np.array(["R4", "R3", "R3", "R4"]),
        s=np.array([0.75, 0.0, -0.5, 0.75]),
        phenotypes=np.array(["diabetes", "diabetes", "diabetes", "anemia"]),
    )
    # diabetes chronic y=1 -> f=0.6 -> 0.6*(1-0.3)=0.42
    # diabetes R3 s=0 -> f=1.0 -> 0.8
    # diabetes R3 s<0 -> f=0.5 -> 0.4
    # anemia non-chronic y=1 -> f=1.0 -> 1.0*(1-0.2)=0.8
    assert np.allclose(d, [0.42, 0.80, 0.40, 0.80])

    cohort = generate_synthetic_cohort(n_patients=60, seed=99, language="zh")
    scores, _ = score_cohort(cohort, stratum_col="site")
    ref = fit_triage_reference(scores[scores["split"] == "train"], stratum_col="site")
    ranked = rank_for_review(scores[scores["split"] == "test"], ref)

    # Tier 1 (R3/R4) strictly precedes Tier 2 (R1/R2), which strictly precedes Tier 3 (R5)
    tiers = ranked["triage_tier"].to_numpy()
    assert np.all(np.diff(tiers) >= 0)
    t1 = ranked[ranked["triage_tier"] == 1]
    t2 = ranked[ranked["triage_tier"] == 2]
    t3 = ranked[ranked["triage_tier"] == 3]
    assert set(t1["state"]) <= {"R3", "R4"}
    assert set(t2["state"]) <= {"R1", "R2"}
    assert set(t3["state"]) <= {"R5"}
    if len(t1) > 1:
        assert np.all(np.diff(t1["triage_priority"].to_numpy()) <= 1e-12)
    if len(t2) > 1:
        assert np.all(np.diff(t2["triage_priority"].to_numpy()) <= 1e-12)
    assert t3["triage_priority"].isna().all()


def _pairs() -> pd.DataFrame:
    return pd.DataFrame({
        "encounter_id": ["B", "A", "C", "D"], "site": ["S"] * 4,
        "phenotype": ["diabetes"] * 4, "state": ["R2", "R2", "R1", "R5"],
        "y": [0, 0, 1, 1], "s": [0, 0, 1, 1], "P": [0.2, 0.2, 0.5, np.nan],
        "text_term": [-0.2, -0.2, 0.8, 0.8], "log_lr": [-1, -1, 1, np.nan],
    })


def test_ecdf_ties_custom_fit_unseen_site_and_empty_evaluation() -> None:
    df = _pairs().rename(columns={"P": "custom"})
    ref = fit_triage_reference(df, stratum_col="site", score_col="custom", attenuation_map={"diabetes": 0.8})
    ranked = rank_for_review(df, ref)
    assert ranked["encounter_id"].tolist() == ["A", "B", "C", "D"]
    assert np.allclose(ranked["triage_priority"][:3], [1, 1, 1 / 3])
    assert np.isnan(ranked["triage_priority"][3])
    pd.testing.assert_frame_equal(ranked, rank_for_review(df.iloc[::-1], ref))
    assert rank_for_review(df.iloc[:0], ref).empty
    assert rank_for_review(df.assign(site="U"), ref)["triage_priority"][:3].eq(0).all()
    with pytest.raises(ValueError):
        rank_for_review(df.drop(columns="site"), ref)
    with pytest.raises(ValueError):
        rank_for_review(df.assign(encounter_id=["A", None, "C", "D"]), ref)
    with pytest.raises(ValueError):
        fit_triage_reference(df.assign(site=[1, "1", 1, 1]), stratum_col="site", score_col="custom")
    with pytest.raises(ValueError):
        fit_triage_reference(df.iloc[:0], score_col="custom")


def test_mixed_negation_is_protected_end_to_end() -> None:
    cohort = pd.DataFrame({
        "encounter_id": ["A", "B", "C"], "split": ["train", "test", "test"],
        "cc": ["Routine.", "Denies diabetes.", "Possible diabetes."],
        "pmh": ["", "Possible diabetes.", ""], "a1c_first": [5.0, 10.0, 10.0],
    })
    scores, _ = score_cohort(cohort, phenotypes=("diabetes",))
    assert scores["state"].tolist() == ["R2", "R3", "R3"]
    assert scores["s"].tolist() == [0, 0.25, 0.25]
    assert scores["negated"].tolist() == [0, 1, 0]
    assert scores["glc_safe"].tolist()[1:] == ["review", "relabel_positive"]
    out = build_glc_soft_targets(scores)
    assert out.loc[1, "weight"] == 0.25 and out.loc[1, "target"] == 0
    assert out.loc[2, "weight"] == 1 and out.loc[2, "target"] == 0.25 * scores.loc[2, "P"]
    ref = fit_triage_reference(scores.iloc[:1])
    ranked = rank_for_review(scores.iloc[1:], ref)
    assert ranked["encounter_id"].tolist() == ["C", "B"]
    evidence = scores.loc[1, "text_term"] + scores.loc[1, "log_lr"]
    assert ranked.loc[1, "triage_priority"] == pytest.approx(1 + 0.5 / (1 + math.exp(-evidence)))


@pytest.mark.parametrize("column, bad", [
    ("state", "other"), ("state", None), ("y", 0.1), ("y", 1), ("s", np.nan),
    ("P", np.nan), ("P", 1.1), ("phenotype", None), ("phenotype", "diabetes "), ("negated", 2),
])
def test_reject_malformed_scores(column: str, bad: object) -> None:
    sample = _pairs().iloc[:1].assign(**{column: bad})
    ref = fit_triage_reference(_pairs())
    with pytest.raises(ValueError):
        build_glc_soft_targets(sample)
    with pytest.raises(ValueError):
        fit_triage_reference(sample)
    with pytest.raises(ValueError):
        rank_for_review(sample, ref)


def test_nullable_scores_invalid_weights_and_missing_evidence() -> None:
    df = _pairs().astype({"P": "Float64", "state": "category"})
    assert build_glc_soft_targets(df).iloc[-1]["weight"] == 0.5
    assert build_glc_soft_targets(df.iloc[:0]).empty
    with pytest.raises(ValueError):
        build_glc_soft_targets(df, negated_r3_weight=np.inf)
    with pytest.raises(ValueError):
        build_glc_soft_targets(df, r5_weight=-1)
    with pytest.raises(ValueError):
        build_glc_soft_targets(df.assign(P=0.3))
    with pytest.raises(ValueError):
        rank_for_review(df.assign(log_lr=np.nan), fit_triage_reference(df))
    with pytest.raises(ValueError):
        fit_triage_reference(df, attenuation_map={"diabetes": np.nan})


def test_softsym_degenerate_and_extreme_masses() -> None:
    t = np.array([[0.5, 0, 0.5], [0, 1, 1]])
    w = np.array([[0.1, 0, 1e308], [0, 0, 1e308]])
    with np.errstate(all="raise"):
        result = compute_softsym_weights(t, w)
    assert np.allclose(result.sum(axis=0), [2, 0, 2])
    assert compute_softsym_weights(t[:0], w[:0]).shape == (0, 3)
    for invalid in (np.ones(()), np.ones((1, 1, 1))):
        with pytest.raises(ValueError):
            compute_softsym_weights(invalid, invalid)
    for bound in (0.1, np.nan, np.inf):
        with pytest.raises(ValueError):
            compute_softsym_weights(t, w, max_ratio=bound)
