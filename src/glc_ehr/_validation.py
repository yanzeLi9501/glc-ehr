"""Shared checks for scored pairs consumed by targets and triage."""

from __future__ import annotations

import numpy as np
import pandas as pd


def key_values(df: pd.DataFrame, name: str) -> pd.Series:
    """Normalize nonblank keys without merging distinct input values."""
    if name not in df.columns:
        raise ValueError(f"Missing required column {name!r}")
    key = df[name]
    if key.isna().any():
        raise ValueError(f"Column {name!r} must not contain missing values")
    text = key.astype(str)
    if (text == "").any() or (text.str.strip() != text).any():
        raise ValueError(f"Column {name!r} must contain nonblank keys without surrounding spaces")
    if key.nunique() != text.nunique():
        raise ValueError(f"Column {name!r} contains ambiguous mixed-type keys")
    return text


def check_pairs(
    prob: np.ndarray, y: np.ndarray, state: np.ndarray, s: np.ndarray, phenotypes: np.ndarray,
) -> None:
    if prob.ndim != 1 or any(a.shape != prob.shape for a in (y, state, s, phenotypes)):
        raise ValueError("Pair arrays must be one-dimensional and have the same shape")
    if not np.isin(state, ["R1", "R2", "R3", "R4", "R5"]).all():
        raise ValueError("Unknown or missing concordance state")
    if any(not isinstance(p, str) or not p or p != p.strip() for p in phenotypes):
        raise ValueError("Missing or invalid phenotype")
    measured = state != "R5"
    positive = (state == "R1") | (state == "R4")
    if not np.isin(y, [0, 1]).all() or np.any(measured & (y != positive)):
        raise ValueError("y must be binary and consistent with the concordance state")
    if not np.all((s >= -0.5) & (s <= 1.0)):
        raise ValueError("Assertion strength s must lie in [-0.5, 1]")
    if not np.all(np.where(measured, (prob >= 0) & (prob <= 1), np.isnan(prob))):
        raise ValueError("Scores must lie in [0, 1] for measured pairs and be NaN for R5")


def score_arrays(
    df: pd.DataFrame, score_col: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    missing = {"phenotype", "state", "y", "s", score_col} - set(df.columns)
    if missing or not df.columns.is_unique:
        raise ValueError(f"Scores require unique columns. Missing columns: {sorted(missing)}")
    p = df[score_col].to_numpy(dtype=np.float64, na_value=np.nan)
    y = df["y"].to_numpy(dtype=np.float64, na_value=np.nan)
    s = df["s"].to_numpy(dtype=np.float64, na_value=np.nan)
    state = df["state"].astype("string").fillna("").to_numpy(dtype=str)
    ph = df["phenotype"].to_numpy()
    check_pairs(p, y, state, s, ph)
    negated = s < 0.0
    if "negated" in df:
        flag = df["negated"].to_numpy(dtype=np.float64, na_value=np.nan)
        if not np.isin(flag, [0, 1]).all():
            raise ValueError("negated must be binary")
        negated |= flag == 1
    return p, y, state, s, ph, negated
