"""Guideline-anchored screening definitions, unit conversions, and signed margins.

Implements the ten EHR phenotypes evaluated in GLC-EHR v2.1 (eight core phenotypes
plus two optional extensions: hypokalemia and elevated admission blood pressure),
the 2021 race-free CKD-EPI creatinine eGFR formula, laboratory persistence scaling,
and canonical unit conversions.
"""

from __future__ import annotations

import re
from typing import Mapping

import numpy as np
import pandas as pd

SHARED_PHENOTYPES: tuple[str, ...] = (
    "anemia",
    "diabetes",
    "renal_impairment",
    "dyslipidemia",
    "hyperuricemia",
    "hepatic_injury",
    "hypoalbuminemia",
    "thrombocytopenia",
)

EXTENSION_PHENOTYPES: tuple[str, ...] = (
    "hypokalemia",
    "hypertension_bp",
)

ALL_PHENOTYPES: tuple[str, ...] = SHARED_PHENOTYPES + EXTENSION_PHENOTYPES

PHENOTYPE_LABELS: dict[str, str] = {
    "anemia": "Anemia",
    "diabetes": "Hyperglycemia",
    "renal_impairment": "Reduced eGFR",
    "dyslipidemia": "Dyslipidemia",
    "hyperuricemia": "Hyperuricemia",
    "hepatic_injury": "Liver injury",
    "hypoalbuminemia": "Hypoalbuminemia",
    "thrombocytopenia": "Thrombocytopenia",
    "hypokalemia": "Hypokalemia",
    "hypertension_bp": "Elevated BP",
}

CHRONIC_PHENOTYPES: frozenset[str] = frozenset(
    {"diabetes", "dyslipidemia", "hyperuricemia", "hypertension_bp"}
)

DEFAULT_ATTENUATION: dict[str, float] = {
    "anemia": 0.05,
    "diabetes": 0.40,
    "renal_impairment": 0.05,
    "dyslipidemia": 0.40,
    "hyperuricemia": 0.30,
    "hepatic_injury": 0.10,
    "hypoalbuminemia": 0.05,
    "thrombocytopenia": 0.05,
    "hypokalemia": 0.05,
    "hypertension_bp": 0.55,
}

PHENOTYPE_ANALYTES: dict[str, tuple[str, ...]] = {
    "anemia": ("hb",),
    "diabetes": ("a1c", "fpg", "glu"),
    "renal_impairment": ("cr",),
    "dyslipidemia": ("tc", "ldl", "tg", "hdl"),
    "hyperuricemia": ("ua",),
    "hepatic_injury": ("alt", "tbil", "ast"),
    "hypoalbuminemia": ("alb",),
    "thrombocytopenia": ("plt",),
    "hypokalemia": ("k",),
    "hypertension_bp": ("sbp", "dbp"),
}

CANONICAL_UNITS: dict[str, str] = {
    "hb": "g/L",
    "cr": "umol/L",
    "fpg": "mmol/L",
    "glu": "mmol/L",
    "a1c": "%",
    "alt": "U/L",
    "ast": "U/L",
    "tbil": "umol/L",
    "alb": "g/L",
    "plt": "10^9/L",
    "k": "mmol/L",
    "ua": "umol/L",
    "tc": "mmol/L",
    "tg": "mmol/L",
    "ldl": "mmol/L",
    "hdl": "mmol/L",
    "sbp": "mmHg",
    "dbp": "mmHg",
}

PLAUSIBILITY_BOUNDS: dict[str, tuple[float, float]] = {
    "hb": (10.0, 260.0),
    "cr": (5.0, 4000.0),
    "fpg": (0.2, 100.0),
    "glu": (0.2, 100.0),
    "a1c": (2.0, 25.0),
    "alt": (0.0, 50000.0),
    "ast": (0.0, 50000.0),
    "tbil": (0.0, 3000.0),
    "alb": (1.0, 80.0),
    "plt": (0.0, 4000.0),
    "k": (0.5, 15.0),
    "ua": (1.0, 3000.0),
    "tc": (0.1, 60.0),
    "tg": (0.01, 200.0),
    "ldl": (0.01, 40.0),
    "hdl": (0.01, 10.0),
    "sbp": (40.0, 320.0),
    "dbp": (10.0, 200.0),
}


def _float_array(values: object) -> np.ndarray:
    """Preserve shape and support nullable pandas arrays across pandas versions."""
    arr = np.asarray(values)
    if arr.dtype.kind == "O":
        arr = np.where(pd.isna(arr), np.nan, arr)
    if arr.dtype.kind in "cmM":
        raise ValueError("Expected real numeric measurements")
    return np.asarray(arr, dtype=np.float64)


def convert_analyte_unit(
    analyte: str,
    values: np.ndarray | float,
    unit: str,
) -> tuple[np.ndarray, str]:
    """Convert common clinical units into canonical GLC-EHR units.

    Parameters
    ----------
    analyte:
        Canonical analyte code (e.g. ``'hb'``, ``'cr'``, ``'a1c'``, ``'glu'``).
    values:
        Numeric measurements.
    unit:
        Input unit string (spaces ignored, case-insensitive except for the
        uppercase giga- prefix in platelet counts in G/L).

    Returns
    -------
    tuple[np.ndarray, str]
        Converted float64 array and canonical unit string.
    """
    if analyte not in CANONICAL_UNITS:
        raise ValueError(f"Unknown analyte {analyte!r}; expected one of {sorted(CANONICAL_UNITS)}")
    if not isinstance(unit, str):
        raise ValueError("unit must be a string")
    arr = _float_array(values).copy()
    canonical = CANONICAL_UNITS[analyte]
    clean = "".join(unit.split())
    low = clean.lower().replace("μ", "u").replace("µ", "u")

    if low == canonical.lower():
        return arr, canonical
    if analyte == "plt" and (clean in ("G/L", "G/l") or re.fullmatch(r"[x×*]?10[\^~*]?9/l", low)):
        return arr, canonical
    if analyte == "k" and low == "meq/l":
        return arr, canonical
    if analyte in ("hb", "alb") and low == "g/dl":
        arr *= 10.0
    elif analyte == "a1c" and low == "mmol/mol":
        arr *= 0.09148
        arr += 2.152
    elif analyte == "cr" and low == "mg/dl":
        arr *= 88.42
    elif analyte in ("fpg", "glu") and low == "mg/dl":
        arr /= 18.0182
    elif analyte == "tbil" and low == "mg/dl":
        arr *= 17.104
    elif analyte == "ua" and low == "mg/dl":
        arr *= 59.48
    elif analyte in ("tc", "ldl", "hdl") and low == "mg/dl":
        arr /= 38.67
    elif analyte == "tg" and low == "mg/dl":
        arr /= 88.57
    else:
        raise ValueError(f"Unsupported unit {unit!r} for analyte {analyte!r} (canonical: {canonical!r})")
    return arr, canonical


def compute_ckd_epi_2021_egfr(
    creatinine_umol_l: np.ndarray | pd.Series,
    age_years: np.ndarray | pd.Series,
    sex_female: np.ndarray | pd.Series,
) -> np.ndarray:
    """Compute 2021 race-free CKD-EPI creatinine eGFR (mL/min/1.73 m^2).

    Returns NaN whenever sex is not in {0, 1}, age < 18, or creatinine is non-positive/missing.
    """
    cr = _float_array(creatinine_umol_l)
    age = _float_array(age_years)
    female = _float_array(sex_female)

    valid_sex = (female == 0.0) | (female == 1.0)
    valid = valid_sex & np.isfinite(age) & (age >= 18.0) & np.isfinite(cr) & (cr > 0.0)
    out = np.full(np.broadcast_shapes(cr.shape, age.shape, female.shape), np.nan, dtype=np.float64)
    if not np.any(valid):
        return out

    cr_v = np.broadcast_to(cr, out.shape)[valid]
    age_v = np.broadcast_to(age, out.shape)[valid]
    fem_v = np.broadcast_to(female, out.shape)[valid]

    kappa = np.where(fem_v == 1.0, 0.7, 0.9)
    alpha = np.where(fem_v == 1.0, -0.241, -0.302)
    sex_factor = np.where(fem_v == 1.0, 1.012, 1.0)
    ratio = (cr_v / 88.42) / kappa
    out[valid] = (
        142.0
        * np.minimum(ratio, 1.0) ** alpha
        * np.maximum(ratio, 1.0) ** -1.2
        * (0.9938**age_v)
        * sex_factor
    )
    return out


def _valid_counts(n: np.ndarray, abn: np.ndarray) -> np.ndarray:
    return (
        np.isfinite(n) & np.isfinite(abn) & (n == np.floor(n)) & (abn == np.floor(abn))
        & (abn >= 0) & (abn <= n)
    )


def persistence_multiplier(
    margin: np.ndarray,
    n_measurements: np.ndarray | None,
    n_abnormal: np.ndarray | None,
) -> np.ndarray:
    """Apply repeat-measurement persistence scaling strictly to positive margins (m > 0).

    - >=2 abnormal readings: 1.25x
    - 1 abnormal reading among >=3 readings: 0.65x
    - Otherwise (including missing or inconsistent counts): 1.0x
    """
    m = _float_array(margin)
    if n_measurements is None or n_abnormal is None:
        return np.ones_like(m, dtype=np.float64)
    n = _float_array(n_measurements)
    abn = _float_array(n_abnormal)
    eligible = np.isfinite(m) & (m > 0.0) & _valid_counts(n, abn)
    return np.where(
        eligible & (abn >= 2.0),
        1.25,
        np.where(eligible & (abn == 1.0) & (n >= 3.0), 0.65, 1.0),
    )


def _get_col(data: pd.DataFrame, name: str) -> np.ndarray:
    if name not in data.columns:
        return np.full(len(data), np.nan, dtype=np.float64)
    col = data[name]
    if col.dtype.kind in "cmM":
        raise ValueError(f"Expected real numeric values in {name!r}")
    return pd.to_numeric(col, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)


def compute_phenotype_margin(
    data: pd.DataFrame | Mapping[str, np.ndarray],
    phenotype: str,
    *,
    value_suffix: str = "first",
    apply_persistence: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute signed guideline margin ``m``, availability mask, and screening positivity.

    Parameters
    ----------
    data:
        DataFrame or mapping containing canonical analyte columns (e.g. ``hb_first``,
        ``cr_first``, ``age_years``, ``sex_female``) and optional count columns
        (``<analyte>_n``, ``<analyte>_abn``) for persistence scaling.
        Non-numeric measurements and values outside :data:`PLAUSIBILITY_BOUNDS`
        are treated as missing, independently for each analyte.
    phenotype:
        One of :data:`ALL_PHENOTYPES`.
    value_suffix:
        Column suffix selecting the stay measurement summary (default ``'first'``).
    apply_persistence:
        Whether to apply repeat-measurement persistence scaling to positive margins
        when ``<analyte>_n`` and ``<analyte>_abn`` columns are present (disabled
        automatically for admission blood pressure).

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(margin, lab_available, lab_positive)`` where ``margin`` is float64 (NaN when
        unmeasured), ``lab_available`` is bool, and ``lab_positive`` is bool.
    """
    if phenotype not in ALL_PHENOTYPES:
        raise ValueError(f"Unknown phenotype {phenotype!r}; expected one of {ALL_PHENOTYPES}")

    if isinstance(data, Mapping):
        columns = {name: np.asarray(values) for name, values in data.items()}
        if any(values.ndim != 1 for values in columns.values()):
            raise ValueError("Mapping values must be one-dimensional arrays")
        data = pd.DataFrame(columns)
    if not isinstance(data, pd.DataFrame) or not data.columns.is_unique:
        raise ValueError("Expected a DataFrame or mapping with unique columns")

    def val(analyte: str) -> np.ndarray:
        col = f"{analyte}_{value_suffix}" if value_suffix else analyte
        x = _get_col(data, col)
        low, high = PLAUSIBILITY_BOUNDS[analyte]
        return np.where((x >= low) & (x <= high), x, np.nan)

    def has_counts(analyte: str) -> bool:
        return f"{analyte}_n" in data and f"{analyte}_abn" in data

    parts: list[tuple[np.ndarray, np.ndarray]] = []

    def add_component(analyte: str, raw_margin: np.ndarray, is_pos: np.ndarray) -> None:
        m_c = np.asarray(raw_margin, dtype=np.float64)
        if apply_persistence and phenotype != "hypertension_bp" and has_counts(analyte):
            n_col = _get_col(data, f"{analyte}_n")
            abn_col = _get_col(data, f"{analyte}_abn")
            m_c = m_c * persistence_multiplier(m_c, n_col, abn_col)
        parts.append((m_c, np.asarray(is_pos, dtype=bool) & np.isfinite(m_c)))

    if phenotype == "anemia":
        sex_female = _get_col(data, "sex_female")
        hb = val("hb")
        cut = np.select([sex_female == 1.0, sex_female == 0.0], [120.0, 130.0], default=np.nan)
        add_component("hb", (cut - hb) / 10.0, hb < cut)

    elif phenotype == "diabetes":
        a1c = val("a1c")
        fpg = val("fpg")
        glu = val("glu")
        add_component("a1c", (a1c - 6.5) / 0.5, a1c >= 6.5)

        confirmed = a1c >= 6.5
        if apply_persistence and has_counts("fpg"):
            n = _get_col(data, "fpg_n")
            abn = _get_col(data, "fpg_abn")
            confirmed |= _valid_counts(n, abn) & (abn >= 2.0)
        fpg_m = (fpg - 7.0) / 1.5
        cap_mask = (fpg >= 7.0) & (fpg < 11.1) & (~confirmed)
        add_component("fpg", np.where(cap_mask, np.minimum(fpg_m, 0.5), fpg_m), fpg >= 7.0)

        # Piecewise-continuous random glucose margin across 7.8 and 11.1 mmol/L
        glu_m = np.where(
            glu >= 11.1,
            (glu - 11.1) / 2.0,
            np.where(glu >= 7.8, 0.3 * (glu - 11.1) / (11.1 - 7.8), -0.3 + (glu - 7.8) / 2.0),
        )
        add_component("glu", glu_m, glu >= 11.1)

    elif phenotype == "renal_impairment":
        egfr = compute_ckd_epi_2021_egfr(val("cr"), _get_col(data, "age_years"), _get_col(data, "sex_female"))
        add_component("cr", (60.0 - egfr) / 10.0, egfr < 60.0)

    elif phenotype == "dyslipidemia":
        for analyte, cut, scale, direction in (
            ("tc", 6.2, 0.8, "ge"),
            ("ldl", 4.1, 0.7, "ge"),
            ("tg", 2.3, 0.8, "ge"),
            ("hdl", 1.0, 0.2, "lt"),
        ):
            x = val(analyte)
            if direction == "lt":
                add_component(analyte, (cut - x) / scale, x < cut)
            else:
                add_component(analyte, (x - cut) / scale, x >= cut)

    elif phenotype == "hyperuricemia":
        ua = val("ua")
        add_component("ua", (ua - 420.0) / 60.0, ua > 420.0)

    elif phenotype == "hepatic_injury":
        alt = val("alt")
        tbil = val("tbil")
        ast = val("ast")
        add_component("alt", np.log2(np.maximum(alt, 1.0) / 80.0) / 0.5, alt >= 80.0)
        add_component("tbil", np.log2(np.maximum(tbil, 1.0) / 34.2) / 0.5, tbil >= 34.2)
        ast_guarded = np.where(alt >= 40.0, ast, np.nan)
        add_component(
            "ast",
            np.log2(np.maximum(ast_guarded, 1.0) / 80.0) / 0.5,
            ast_guarded >= 80.0,
        )

    elif phenotype == "hypoalbuminemia":
        alb = val("alb")
        add_component("alb", (35.0 - alb) / 3.0, alb < 35.0)

    elif phenotype == "thrombocytopenia":
        plt = val("plt")
        add_component("plt", (100.0 - plt) / 25.0, plt < 100.0)

    elif phenotype == "hypokalemia":
        k = val("k")
        add_component("k", (3.5 - k) / 0.3, k < 3.5)

    elif phenotype == "hypertension_bp":
        sbp = val("sbp")
        dbp = val("dbp")
        add_component("sbp", (sbp - 140.0) / 15.0, sbp >= 140.0)
        add_component("dbp", (dbp - 90.0) / 10.0, dbp >= 90.0)

    margin = np.fmax.reduce([p[0] for p in parts])
    positive = np.logical_or.reduce([p[1] for p in parts])
    available = np.isfinite(margin)
    if np.any((margin > 0.0) & (~positive)) or np.any((margin < 0.0) & positive):
        raise AssertionError(f"Sign consistency violation in margin calculation for {phenotype}")
    return margin, available, positive
