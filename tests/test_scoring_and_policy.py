"""Unit tests for GLC-EHR v2.1 scoring formulas, priors, worked example, and GLC-Safe."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from glc_ehr.scoring import (
    apply_glc_safe,
    apply_symmetric_policy,
    assign_concordance_state,
    compute_lab_log_lr,
    compute_text_term,
    fit_priors,
    score_cohort,
    score_pairs,
)
from glc_ehr.synthetic import generate_synthetic_cohort


def test_worked_formula_example_exact_arithmetic() -> None:
    # Fixed arithmetic example with q=0.78, s=0 (T=-0.312), log(LR)=3.00
    # Two synthetic priors with the same laboratory and text evidence.
    q = np.array([0.78])
    s = np.array([0.0])
    T = compute_text_term(q, s)
    assert math.isclose(float(T[0]), -0.312, abs_tol=1e-12)

    for pi, expected in [(0.05, 0.43623928660135314), (0.25, 0.8305299409017264)]:
        pair = score_pairs([2.0], [1], [1], q, s, [0], pi, 0.4, is_chronic=True)
        assert math.isclose(pair.loc[0, "P"], expected, rel_tol=1e-12)


def test_fit_priors_union_vs_lab_and_half_count_smoothing() -> None:
    # 5 measured training rows: 1 lab_pos, 2 R4 (lab_neg & y==1), 2 R2
    margin = np.array([1.0, -1.0, -1.0, -1.0, -1.0, np.nan, 2.0])
    pos = np.array([1, 0, 0, 0, 0, 0, 1])
    y = np.array([1, 1, 1, 0, 0, 1, 1])
    train = np.array([True, True, True, True, True, True, False])

    pr_dm = fit_priors(margin, pos, y, train, "diabetes")
    assert pr_dm.train_eligible == 5
    assert pr_dm.train_lab_positive == 1
    assert pr_dm.train_r4 == 2
    assert pr_dm.train_union_positive == 3
    assert math.isclose(pr_dm.pi_lab, 0.2)
    assert math.isclose(pr_dm.pi_union, 0.6)
    assert math.isclose(pr_dm.pi_eff, 0.6)
    assert pr_dm.prior_source == "union"

    pr_an = fit_priors(margin, pos, y, train, "anemia")
    assert math.isclose(pr_an.pi_eff, 0.2)
    assert pr_an.prior_source == "lab"

    # Zero positives triggers half-count smoothing (0.5 / (n + 1))
    pr_zero = fit_priors(np.array([-1.0, -2.0]), np.array([0, 0]), np.array([0, 0]), np.array([True, True]), "anemia")
    assert pr_zero.lab_rule == "half_count"
    assert math.isclose(pr_zero.pi_lab, 0.5 / 3.0)


def test_attenuation_floor_and_glc_safe_invariants() -> None:
    ll_chronic = compute_lab_log_lr(np.array([-10.0]), attenuation=0.40)[0]
    expected_floor = math.log(0.40 + 0.60 * (0.01 / 0.99))
    assert math.isclose(ll_chronic, expected_floor, rel_tol=1e-12)

    # Test all five states + explicitly negated R3 + chronic R4 protection
    margin = np.array([2.0, -2.0, 2.5, 2.5, -5.0, np.nan])
    avail = np.array([True, True, True, True, True, False])
    pos = np.array([True, False, True, True, False, False])
    q = np.array([0.8, 0.8, 0.8, 0.8, 0.8, 0.8])
    s = np.array([1.0, 0.0, 0.0, -0.5, 0.75, 0.0])
    y = np.array([1, 0, 0, 0, 1, 0])

    # Chronic: R4 NEVER flagged negative, negated R3 NEVER proposed positive, R5 indeterminate
    df_c = score_pairs(margin, avail, pos, q, s, y, prior=0.25, attenuation=0.40, is_chronic=True)
    assert list(df_c["state"]) == ["R1", "R2", "R3", "R3", "R4", "R5"]
    assert df_c.loc[2, "glc_safe"] == "relabel_positive"
    assert df_c.loc[3, "glc_safe"] == "review"  # s < 0 protected
    assert df_c.loc[4, "glc_safe"] == "review"  # chronic R4 protected
    assert df_c.loc[5, "glc_safe"] == "indeterminate"
    assert np.isnan(df_c.loc[5, "P"]) and np.isnan(df_c.loc[5, "confidence"])

    # Non-chronic R4 with extreme negative evidence can be flagged negative
    df_nc = score_pairs(
        np.array([-5.0]), np.array([True]), np.array([False]), np.array([0.2]),
        np.array([0.75]), np.array([1]), prior=0.05, attenuation=0.05, is_chronic=False,
    )
    assert df_nc.loc[0, "glc_safe"] == "flag_negative"
    assert math.isclose(df_nc.loc[0, "confidence"], df_nc.loc[0, "P"], rel_tol=1e-12)

    # Symmetric policy helper remains available for ablation
    sym = apply_symmetric_policy(np.array([0.10, 0.90, np.nan]), np.array([1, 0, 0]))
    assert list(sym) == ["flag_negative", "relabel_positive", "indeterminate"]


def test_score_cohort_end_to_end_leakage_free() -> None:
    cohort = generate_synthetic_cohort(n_patients=50, seed=123, language="en")
    scores, priors = score_cohort(cohort, stratum_col="site")

    assert len(scores) == len(cohort) * 8
    assert len(priors) == 2 * 8
    measured = scores["lab_available"] == 1
    assert scores.loc[measured, "P"].between(0.0, 1.0).all()
    assert scores.loc[measured, "confidence"].between(0.0, 1.0).all()
    assert scores.loc[~measured, "P"].isna().all()
    assert (scores.loc[~measured, "state"] == "R5").all()
    assert (scores.loc[~measured, "glc_safe"] == "indeterminate").all()
    # Zero chronic negative flags and zero negated R3 positive proposals
    chronic_mask = scores["phenotype"].isin(["diabetes", "dyslipidemia", "hyperuricemia"])
    assert not (chronic_mask & (scores["glc_safe"] == "flag_negative")).any()
    assert not ((scores["state"] == "R3") & (scores["s"] < 0) & (scores["glc_safe"] == "relabel_positive")).any()


def test_exact_thresholds_and_mixed_negation() -> None:
    actions = apply_glc_safe(
        [0.80, 0.20, 0.85, 0.15, 0.3, 0.5, 0.5, 0.95],
        [1, 0, 0, 1, 1, 0, 0, 0],
        [True] * 8,
        [1, 0, 1, 0, 1, 0, 1, 1],
        [0, 0, 0, -2, 0.5, -0.5, 2.25, 3],
        [0.75, 0, 0, 0.75, 0.75, 0, 0, 0.25],
        is_chronic=False,
        negated=[0] * 7 + [1],
    )
    assert actions.tolist() == [
        "accept_positive", "accept_negative", "relabel_positive", "flag_negative",
        "accept_positive", "accept_negative", "relabel_positive", "review",
    ]
    out = score_pairs(
        [1.5, 1.5, 1.5], [1] * 3, [1] * 3, [0.4] * 3, [0.25, -0.5, 0.25], [0] * 3,
        prior=0.1, attenuation=0.4, is_chronic=True, negated=[1, 0, 0],
    )
    np.testing.assert_array_equal(out["log_lr"], [2.25] * 3)
    assert list(out["negated"]) == [1, 1, 0]
    assert list(out["glc_safe"]) == ["review", "review", "relabel_positive"]
    np.testing.assert_allclose(out["confidence"], 1 - out["P"])


def test_unmeasured_mask_overrides_placeholder_and_empty_scores() -> None:
    missing_pos = pd.Series([pd.NA], dtype="boolean")
    out = score_pairs([5], [0], missing_pos, [0], [0], [0], 0.5, 0.4, is_chronic=True)
    assert out.loc[0, "state"] == "R5"
    assert out.loc[0, "glc_safe"] == "indeterminate"
    assert out[["lab_positive", "margin", "log_lr", "eta", "P", "confidence"]].isna().all().all()
    empty = score_pairs([], [], [], [], [], [], 0.5, 0.4, is_chronic=True)
    assert empty.empty and empty.columns.equals(out.columns)
    prior = fit_priors([np.nan, 2], [np.nan, 1], [0, 1], [True, False], "anemia")
    assert prior.pi_eff == 0.5 and prior.lab_rule == "empty_neutral"


def test_bounded_evidence_and_probability_extremes() -> None:
    margins = np.array([-1e308, -2.0, -0.01, 0.0, 0.01, 2.0, 1e308])
    for c in (0.0, 0.4, 0.99):
        evidence = compute_lab_log_lr(margins, c, beta=2.0)
        # Bound before multiplying to avoid overflow in the independent reference.
        u = np.clip(expit(2 * np.clip(margins, -10, 10)), 0.01, 0.99)
        odds = u / (1 - u)
        expected = np.log(np.where(margins >= 0, odds, c + (1.0 - c) * odds))
        np.testing.assert_allclose(evidence, expected, atol=1e-14)
    with np.errstate(all="raise"):
        out = score_pairs([10], [1], [1], [1], [1], [1], np.nextafter(1.0, 0.0), 0.4, is_chronic=True)
    assert 0 < out.loc[0, "P"] < 1


@pytest.mark.parametrize("changes", [
    {"y": [0.5]}, {"y": [256]}, {"y": [np.nan]}, {"lab_available": [np.nan]},
    {"lab_positive": [2]}, {"lab_positive": [0]}, {"margin": [np.nan]}, {"margin": [np.inf]},
    {"q": [np.nan]}, {"q": [np.inf]}, {"q": [1.01]}, {"s": [np.nan]}, {"s": [-0.51]},
    {"s": [1.1]}, {"negated": [2]}, {"s": [0, 1]}, {"y": [[0]]}, {"lab_available": True},
    {"prior": 1.0}, {"attenuation": -0.1}, {"beta": -1.0}, {"eps": np.inf}, {"is_chronic": "no"},
])
def test_score_pairs_rejects_invalid_inputs(changes: dict) -> None:
    args = dict(margin=[1], lab_available=[1], lab_positive=[1], q=[0.7], s=[0], y=[0],
                prior=0.5, attenuation=0.4, is_chronic=True)
    with pytest.raises(ValueError):
        score_pairs(**(args | changes))


def test_direct_policy_and_prior_validation() -> None:
    with pytest.raises(ValueError):
        assign_concordance_state([1], [1], [0.5])
    with pytest.raises(ValueError):
        apply_glc_safe([np.nan], [0], [1], [1], [3.0], [0], is_chronic=True)
    with pytest.raises(ValueError):
        apply_symmetric_policy([0.3, 0.5], [1])
    with pytest.raises(ValueError):
        fit_priors([1], [1, 1], [0], [True], "anemia")
    with pytest.raises(ValueError):
        fit_priors([1], [1], [0], [[True]], "anemia")


def _two_stays() -> pd.DataFrame:
    return pd.DataFrame({
        "encounter_id": ["a", "b"], "patient_id": ["p", "q"], "split": ["train", "test"],
        "site": ["A", "A"], "cc": ["", "diabetes"], "a1c_first": [5.0, 8.0],
    })


def test_score_cohort_precomputed_alignment_and_validation() -> None:
    cohort = _two_stays().drop(columns="cc")
    narrative = pd.DataFrame({
        "encounter_id": ["b", "a"], "phenotype": ["diabetes", "diabetes"], "q": [0.5, 0.3],
        "s": [0.25, 0.75], "y": [0, 1], "negated": [1, 0],
    })
    scores, priors = score_cohort(cohort, phenotypes=["diabetes"], precomputed_narrative=narrative)
    assert list(scores["state"]) == ["R4", "R3"]
    assert list(scores["glc_safe"]) == ["review", "review"]
    assert priors.loc[0, "pi_eff"] == 0.75
    for invalid in (narrative.drop(columns="q"), narrative.iloc[:1], pd.concat([narrative] * 2),
                    narrative.assign(y=[0.5, 1]), narrative.assign(s=[np.nan, 0.75])):
        with pytest.raises(ValueError):
            score_cohort(cohort, phenotypes=["diabetes"], precomputed_narrative=invalid)


def test_score_cohort_patient_disjoint_partitions() -> None:
    cohort = _two_stays()
    for mask in (["True", "False"], [1, 0], [True, True], [True], [[True], [False]]):
        with pytest.raises(ValueError, match="train_mask"):
            score_cohort(cohort, train_mask=mask)
    repeated = cohort.assign(patient_id=["p", "p"])
    with pytest.raises(ValueError, match="patient_id"):
        score_cohort(repeated)
    with pytest.raises(ValueError, match="patient_id"):
        score_cohort(repeated, train_mask=[True, False], split_col="unused")
    scores, pr = score_cohort(cohort, train_mask=[False, True], split_col="unused", phenotypes=["diabetes"])
    assert "split" not in scores and pr.loc[0, "train_lab_positive"] == 1
    with pytest.raises(ValueError, match="stratum"):
        score_cohort(cohort.assign(site=["A", "B"]), stratum_col="site")


def test_score_cohort_input_schema_and_metadata_collisions() -> None:
    cohort = _two_stays()
    for key in ("encounter_id", "patient_id", "site", "split"):
        for invalid in (None, " ", ""):
            bad = cohort.copy()
            bad.loc[1, key] = invalid
            with pytest.raises(ValueError):
                score_cohort(bad, stratum_col="site")
    for key in ("prior_eff", "pi_lab", "phenotype", "target", "review_rank", "score_version"):
        with pytest.raises(ValueError, match="result columns"):
            score_cohort(cohort.rename(columns={"site": key}), stratum_col=key)
    for bad in (cohort.iloc[:0], cohort.drop(columns="encounter_id"), cohort.assign(encounter_id="a"),
                pd.concat([cohort, cohort[["site"]]], axis=1)):
        with pytest.raises(ValueError):
            score_cohort(bad)
    for phenotypes in (None, [], ["anemia", "anemia"], ["unknown"]):
        with pytest.raises(ValueError):
            score_cohort(cohort, phenotypes=phenotypes)
