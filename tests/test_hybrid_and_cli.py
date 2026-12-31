"""Unit tests for optional neural residual fusion and end-to-end CLI workflows."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from glc_ehr.cli import main as cli_main
from glc_ehr.hybrid import compute_residual_log_odds, fuse_neural_residuals
from glc_ehr.synthetic import generate_synthetic_cohort


def test_neural_residual_fusion_and_unmeasured_preservation() -> None:
    eta = np.array([0.5, -1.0, np.nan])
    pi_ref = np.array([0.2, 0.2, 0.2])
    p_text = np.array([0.8, 0.1, 0.9])
    p_lab = np.array([0.7, np.nan, 0.6])

    d_t = compute_residual_log_odds(p_text, pi_ref)
    d_l = compute_residual_log_odds(np.array([0.7, 0.5, 0.6]), pi_ref)
    expected_0 = expit(0.5 + 0.30 * d_t[0] + 0.25 * d_l[0])
    expected_1 = expit(-1.0 + 0.30 * d_t[1] + 0.25 * d_l[1])

    fused = fuse_neural_residuals(eta, pi_ref, p_text=p_text, p_lab=p_lab, w_text=0.30, w_lab=0.25)
    assert math.isclose(float(fused[0]), float(expected_0), rel_tol=1e-12)
    assert math.isclose(float(fused[1]), float(expected_1), rel_tol=1e-12)
    assert np.isnan(fused[2])

    # Extreme probabilities are clipped to [-6, 6] residual bounds
    d_ext = compute_residual_log_odds(np.array([1.0, 0.0]), np.array([0.5, 0.5]))
    assert np.allclose(d_ext, [6.0, -6.0])


def test_cli_demo_score_triage_targets_and_mask(tmp_path: Path) -> None:
    demo_dir = tmp_path / "demo"
    assert cli_main(["demo", "--n-patients", "30", "--language", "en", "--out", str(demo_dir)]) == 0
    for fn in ("synthetic_cohort.csv", "priors.csv", "scores.csv", "targets.csv", "triage.csv"):
        assert (demo_dir / fn).is_file()

    # Chain explicit CLI subcommands on the generated synthetic CSV
    scores_out = tmp_path / "cli_scores.csv"
    priors_out = tmp_path / "cli_priors.csv"
    triage_out = tmp_path / "cli_triage.csv"
    targets_out = tmp_path / "cli_targets.csv"
    masked_out = tmp_path / "cli_masked.csv"

    assert cli_main([
        "score",
        "--input", str(demo_dir / "synthetic_cohort.csv"),
        "--output", str(scores_out),
        "--priors-output", str(priors_out),
        "--stratum-col", "site",
    ]) == 0
    assert cli_main([
        "triage",
        "--input", str(scores_out),
        "--output", str(triage_out),
        "--stratum-col", "site",
    ]) == 0
    assert cli_main([
        "targets",
        "--input", str(scores_out),
        "--output", str(targets_out),
    ]) == 0
    assert cli_main([
        "mask",
        "--input", str(demo_dir / "synthetic_cohort.csv"),
        "--output", str(masked_out),
        "--columns", "cc,pmh",
    ]) == 0

    df_s = pd.read_csv(scores_out)
    df_t = pd.read_csv(triage_out)
    df_g = pd.read_csv(targets_out)
    assert len(df_s) == len(df_g) > 0
    assert "P" in df_s.columns and "confidence" in df_s.columns
    assert "review_rank" in df_t.columns and len(df_t) > 0
    assert "target" in df_g.columns and "weight" in df_g.columns


def test_hybrid_rejects_bad_probabilities_and_accidental_outer_products() -> None:
    eta = np.array([0, np.nan])
    for p in (-0.1, 1.1, np.inf, -np.inf):
        with pytest.raises(ValueError):
            fuse_neural_residuals(eta, 0.4, p_lab=np.array([p, 0.4]))
    for kwargs in ({"prob_eps": 0.5}, {"prob_eps": 0}, {"clip_bound": -1},
                   {"clip_bound": np.inf}, {"missing_prob_fill": np.nan}, {"w_lab": np.inf},
                   {"p_text": np.ones((2, 1))}):
        with pytest.raises(ValueError):
            fuse_neural_residuals(eta, 0.4, **kwargs)
    for pi in (np.nan, 0, 1, np.full((2, 1), 0.2)):
        with pytest.raises(ValueError):
            compute_residual_log_odds(eta, pi)
    assert np.isnan(compute_residual_log_odds(eta, 0.4)[1])
    with pytest.raises(ValueError):
        fuse_neural_residuals(eta, 0.5, p_text=np.ones(2), w_text=1e308)
    assert fuse_neural_residuals(np.array([]), 0.4).size == 0
    assert np.allclose(fuse_neural_residuals(eta, 0.4), [0.5, np.nan], equal_nan=True)


def test_synthetic_reproducibility_and_partitioning() -> None:
    sites = tuple(f"Site{i}" for i in range(10))
    df = generate_synthetic_cohort(20, sites=sites, language="zh")
    pd.testing.assert_frame_equal(df, generate_synthetic_cohort(20, sites=sites, language="zh"))
    assert set(df.loc[df["split"] == "train", "site"]) == set(sites)
    assert df.groupby("patient_id")["split"].nunique().eq(1).all()
    assert df["encounter_id"].is_unique
    for kwargs in ({"sites": ()}, {"sites": (" A ",)}, {"sites": "Site"}, {"sites": ("A", "A")},
                   {"sites": sites, "n_patients": 10}, {"n_patients": 9}, {"n_patients": 10.5},
                   {"language": "xx"}, {"seed": None}):
        with pytest.raises(ValueError):
            generate_synthetic_cohort(**kwargs)


def test_csv_identifier_preservation_and_mask_failures(tmp_path: Path) -> None:
    path, out = tmp_path / "stays.csv", tmp_path / "output.csv"
    original = "stay,split,site,cc,a1c_first\n001,train,NA,No diabetes.,5\n01,test,NA,Metformin 500 mg,7\n"
    path.write_text(original, encoding="utf-8")
    args = ["--input", str(path), "--output", str(out)]
    assert cli_main(["score", *args, "--id-col", "stay", "--stratum-col", "site",
                     "--phenotypes", "anemia, diabetes"]) == 0
    df = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert df["stay"].tolist() == ["001", "01", "001", "01"]
    assert df["site"].eq("NA").all()
    assert "cc" not in df
    assert cli_main(["mask", *args, "--columns", "cc"]) == 0
    masked = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert masked["stay"].tolist() == ["001", "01"]
    assert "metformin" not in masked["cc"][1].lower() and "500" not in masked["cc"][1]
    assert masked["a1c_first"][1] == "7"
    for columns in ("", " , ", "cc,cc", "missing"):
        with pytest.raises(ValueError):
            cli_main(["mask", *args, "--columns", columns])
    with pytest.raises(ValueError):
        cli_main(["mask", "--input", str(path), "--output", str(path), "--columns", "cc"])
    with pytest.raises(ValueError):
        cli_main(["score", *args, "--priors-output", str(out)])
    assert path.read_text(encoding="utf-8") == original
    path.write_text('cc\n""\n"    "\n"No fever.\nAnemia."\n', encoding="utf-8")
    assert cli_main(["mask", *args, "--columns", "cc"]) == 0
    assert pd.read_csv(out, keep_default_na=False)["cc"].tolist() == ["", "", "No fever.\nAnemia."]
    for csv in ("cc,cc\nA,B\n", "cc,id\nA,B\nC\n", "cc,id\nA,B,C\n"):
        path.write_text(csv, encoding="utf-8")
        with pytest.raises(ValueError):
            cli_main(["mask", *args, "--columns", "cc"])


def test_parquet_round_trip(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    cohort = generate_synthetic_cohort(20, language="zh")
    cohort["cc"] = cohort["cc"].astype("category")
    path, scores = tmp_path / "cohort.parquet", tmp_path / "scores.parquet"
    cohort.to_parquet(path, index=False)
    assert cli_main(["score", "--input", str(path), "--output", str(scores)]) == 0
    count = len(cohort) * 8
    assert len(pd.read_parquet(scores)) == count
    for cmd, source, extra in (("mask", path, ["--columns", "cc"]), ("targets", scores, []),
                               ("triage", scores, [])):
        out = tmp_path / f"{cmd}.parquet"
        assert cli_main([cmd, "--input", str(source), "--output", str(out), *extra]) == 0
        expected = {"targets": count, "mask": len(cohort), "triage": cohort["split"].eq("test").sum() * 8}
        assert len(pd.read_parquet(out)) == expected[cmd]
