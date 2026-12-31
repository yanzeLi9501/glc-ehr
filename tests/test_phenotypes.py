"""Unit tests for guideline screening margins, eGFR, persistence scaling, and unit conversions."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from glc_ehr.phenotypes import (
    ALL_PHENOTYPES,
    CHRONIC_PHENOTYPES,
    DEFAULT_ATTENUATION,
    SHARED_PHENOTYPES,
    compute_ckd_epi_2021_egfr,
    compute_phenotype_margin,
    convert_analyte_unit,
    persistence_multiplier,
)


def test_phenotype_registries_and_attenuation() -> None:
    assert len(SHARED_PHENOTYPES) == 8
    assert len(ALL_PHENOTYPES) == 10
    assert CHRONIC_PHENOTYPES == {"diabetes", "dyslipidemia", "hyperuricemia", "hypertension_bp"}
    for p in ALL_PHENOTYPES:
        assert 0.0 < DEFAULT_ATTENUATION[p] < 1.0


def test_unit_conversions() -> None:
    val, unit = convert_analyte_unit("a1c", 48.0, "mmol/mol")
    assert unit == "%"
    assert math.isclose(float(val), 48.0 * 0.09148 + 2.152, rel_tol=1e-12)

    cr_umol, cr_unit = convert_analyte_unit("cr", 1.0, "mg/dL")
    assert cr_unit == "umol/L"
    assert math.isclose(float(cr_umol), 88.42, rel_tol=1e-12)

    hb_gl, hb_unit = convert_analyte_unit("hb", 11.5, "g/dL")
    assert hb_unit == "g/L"
    assert math.isclose(float(hb_gl), 115.0, rel_tol=1e-12)

    plt_val, plt_unit = convert_analyte_unit("plt", 85.0, "G/L")
    assert plt_unit == "10^9/L"
    assert math.isclose(float(plt_val), 85.0, rel_tol=1e-12)

    with pytest.raises(ValueError):
        convert_analyte_unit("hb", 100.0, "invalid_unit")


def test_ckd_epi_2021_egfr_known_values_and_missingness() -> None:
    # Female, 60 yrs, Cr = 88.42 umol/L (1.0 mg/dL) -> ratio = 1/0.7 > 1
    e_f = compute_ckd_epi_2021_egfr(np.array([88.42]), np.array([60.0]), np.array([1.0]))
    expected_f = 142.0 * ((1.0 / 0.7) ** -1.2) * (0.9938**60.0) * 1.012
    assert math.isclose(float(e_f[0]), expected_f, rel_tol=1e-12)

    # Missing sex or pediatric age yields NaN (R5 indeterminate)
    e_bad = compute_ckd_epi_2021_egfr(
        np.array([88.42, 88.42, -5.0]),
        np.array([50.0, 16.0, 50.0]),
        np.array([np.nan, 0.0, 0.0]),
    )
    assert np.isnan(e_bad).all()


def test_persistence_multiplier_rules() -> None:
    m = np.array([1.0, 1.0, 1.0, -1.0, 0.0])
    n = np.array([2, 3, 2, 5, 4])
    abn = np.array([2, 1, 1, 3, 2])
    mult = persistence_multiplier(m, n, abn)
    assert np.allclose(mult, [1.25, 0.65, 1.0, 1.0, 1.0])


def test_anemia_sex_specific_thresholds_and_missing_sex() -> None:
    df = pd.DataFrame(
        {
            "hb_first": [125.0, 125.0, 110.0, 125.0],
            "sex_female": [0.0, 1.0, 1.0, np.nan],
        }
    )
    m, avail, pos = compute_phenotype_margin(df, "anemia", apply_persistence=False)
    assert list(avail) == [True, True, True, False]
    assert list(pos) == [True, False, True, False]
    assert np.allclose(m[:3], [0.5, -0.5, 1.0])
    assert np.isnan(m[3])


def test_diabetes_piecewise_glucose_and_fasting_cap() -> None:
    df = pd.DataFrame(
        {
            "a1c_first": [np.nan, np.nan, np.nan, 6.8, np.nan],
            "fpg_first": [np.nan, np.nan, 9.0, 9.0, 9.0],
            "fpg_n": [0, 0, 1, 1, 2],
            "fpg_abn": [0, 0, 1, 1, 2],
            "glu_first": [7.8, 11.1, np.nan, np.nan, np.nan],
        }
    )
    m, avail, pos = compute_phenotype_margin(df, "diabetes", apply_persistence=True)
    assert avail.all()
    # Row 0: glu = 7.8 -> margin = -0.3, negative
    assert math.isclose(m[0], -0.3, abs_tol=1e-12) and not pos[0]
    # Row 1: glu = 11.1 -> boundary m = 0.0, inclusive positive
    assert math.isclose(m[1], 0.0, abs_tol=1e-12) and pos[1]
    # Row 2: single unconfirmed fpg = 9.0 (raw m = 2/1.5 = 1.333) capped at 0.5
    assert math.isclose(m[2], 0.5, abs_tol=1e-12) and pos[2]
    # Row 3: confirmed by a1c = 6.8 -> uncapped fpg = 2/1.5 = 1.333 > a1c margin 0.6
    assert math.isclose(m[3], 2.0 / 1.5, abs_tol=1e-12) and pos[3]
    # Row 4: confirmed by fpg_abn >= 2 -> uncapped and scaled by persistence 1.25
    assert math.isclose(m[4], (2.0 / 1.5) * 1.25, abs_tol=1e-12) and pos[4]


def test_hepatic_injury_ast_guard_and_log2_margin() -> None:
    df = pd.DataFrame(
        {
            "alt_first": [20.0, 50.0, 160.0],
            "ast_first": [160.0, 160.0, 20.0],
            "tbil_first": [10.0, 10.0, 10.0],
        }
    )
    m, avail, pos = compute_phenotype_margin(df, "hepatic_injury", apply_persistence=False)
    assert avail.all()
    # Row 0: ALT=20 (<40) disables AST term -> negative
    assert not pos[0] and m[0] < 0.0
    # Row 1: ALT=50 (>=40) activates AST=160 -> log2(160/80)/0.5 = 2.0
    assert pos[1] and math.isclose(m[1], 2.0, abs_tol=1e-12)
    # Row 2: ALT=160 -> log2(160/80)/0.5 = 2.0
    assert pos[2] and math.isclose(m[2], 2.0, abs_tol=1e-12)


def test_unit_conversion_array_contract_and_nullable_egfr() -> None:
    raw = np.array([1.0, np.nan])
    converted, _ = convert_analyte_unit("cr", raw, "mg/dL")
    np.testing.assert_allclose(converted, [88.42, np.nan])
    assert raw[0] == 1.0
    scalar, _ = convert_analyte_unit("glu", 18.0182, "mg / dL")
    assert isinstance(scalar, np.ndarray) and scalar.shape == () and scalar.item() == 1.0
    for unit in ("µmol/L", "μmol/L", " Μmol / L "):
        np.testing.assert_allclose(convert_analyte_unit("cr", raw, unit)[0], raw)
    with pytest.raises(ValueError, match="unit"):
        convert_analyte_unit("cr", raw, None)

    egfr = compute_ckd_epi_2021_egfr(
        pd.Series([44.21, pd.NA, 44.21], dtype="Float64"),
        np.array([18, 40, 50]),
        pd.Series([0, 1, pd.NA], dtype="Int64"),
    )
    expected = 142.0 * (0.5 / 0.9) ** -0.302 * 0.9938**18
    np.testing.assert_allclose(egfr, [expected, np.nan, np.nan])


@pytest.mark.parametrize("phenotype", ALL_PHENOTYPES)
def test_empty_and_missing_measurements(phenotype: str) -> None:
    for data in ({}, pd.DataFrame()):
        assert all(arr.shape == (0,) for arr in compute_phenotype_margin(data, phenotype))
    margin, available, positive = compute_phenotype_margin(pd.DataFrame(index=[8, 1]), phenotype)
    assert margin.shape == (2,) and np.isnan(margin).all()
    assert not available.any() and not positive.any()


def test_invalid_measurements_do_not_override_valid_components() -> None:
    data = {
        "tc_first": [np.inf, -np.inf, "invalid", 1000, pd.NA],
        "ldl_first": [3.4, 4.8, pd.NA, np.nan, 4.1],
    }
    for source in (data, pd.DataFrame(data)):
        margin, available, positive = compute_phenotype_margin(source, "dyslipidemia")
        np.testing.assert_allclose(margin, [-1.0, 1.0, np.nan, np.nan, 0.0])
        assert available.tolist() == [True, True, False, False, True]
        assert positive.tolist() == [False, True, False, False, True]
    liver = {"alt_first": [-1, np.inf], "ast_first": [160, 160]}
    assert np.isnan(compute_phenotype_margin(liver, "hepatic_injury")[0]).all()


def test_invalid_counts_cannot_confirm_or_scale_glucose() -> None:
    data = {
        "fpg_first": [9.0] * 6,
        "fpg_n": [1, np.nan, 2.5, np.inf, 3, 3],
        "fpg_abn": [2, 2, 2, 1, 2.5, 1],
    }
    margin, _, _ = compute_phenotype_margin(data, "diabetes")
    np.testing.assert_allclose(margin, [0.5] * 5 + [0.5 * 0.65])
    bp = {"sbp_first": [155.0], "sbp_n": [2], "sbp_abn": [2]}
    assert compute_phenotype_margin(bp, "hypertension_bp")[0].item() == 1.0


def test_ambiguous_rows_and_columns_rejected() -> None:
    with pytest.raises(ValueError):
        compute_phenotype_margin({"sex_female": [1], "hb_first": [110, 140]}, "anemia")
    with pytest.raises(ValueError):
        compute_phenotype_margin({"k_first": [[4.0]]}, "hypokalemia")
    with pytest.raises(ValueError, match="unique"):
        compute_phenotype_margin(pd.DataFrame([[100, 150]], columns=["hb", "hb"]), "anemia")


@pytest.mark.parametrize(
    "phenotype,analyte,threshold,inclusive",
    [
        ("diabetes", "a1c", 6.5, True),
        ("diabetes", "fpg", 7.0, True),
        ("dyslipidemia", "tc", 6.2, True),
        ("dyslipidemia", "ldl", 4.1, True),
        ("dyslipidemia", "tg", 2.3, True),
        ("dyslipidemia", "hdl", 1.0, False),
        ("hyperuricemia", "ua", 420.0, False),
        ("hepatic_injury", "alt", 80.0, True),
        ("hepatic_injury", "tbil", 34.2, True),
        ("hypoalbuminemia", "alb", 35.0, False),
        ("thrombocytopenia", "plt", 100.0, False),
        ("hypokalemia", "k", 3.5, False),
        ("hypertension_bp", "sbp", 140.0, True),
        ("hypertension_bp", "dbp", 90.0, True),
    ],
)
def test_threshold_inclusivity(phenotype, analyte, threshold, inclusive) -> None:
    data = {analyte: np.array([threshold])}
    margin, available, positive = compute_phenotype_margin(data, phenotype, value_suffix="")
    assert margin.item() == 0.0 and available.item()
    assert positive.item() is inclusive
