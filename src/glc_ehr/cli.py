"""Command-line interface for GLC-EHR v2.1."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Sequence

import pandas as pd

from glc_ehr.parser import mask_clinical_text
from glc_ehr.phenotypes import ALL_PHENOTYPES, SHARED_PHENOTYPES
from glc_ehr.scoring import score_cohort
from glc_ehr.synthetic import generate_synthetic_cohort
from glc_ehr.targets import build_glc_soft_targets
from glc_ehr.triage import fit_triage_reference, rank_for_review


def _read_table(path: Path, *, scores: bool = False) -> pd.DataFrame:
    suf = path.suffix.lower()
    if suf == ".parquet":
        df = pd.read_parquet(path)
        if not df.columns.is_unique:
            raise ValueError("Table must have distinct column names")
        return df
    if suf == ".csv":
        # Reject ambiguous headers before pandas silently renames duplicate columns.
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream, strict=True)
            header = next(rows, [])
            if not header or not all(c.strip() for c in header) or len(set(header)) != len(header):
                raise ValueError("CSV requires a header with non-blank, distinct column names")
            def records():
                for row in rows:
                    if len(row) != len(header):
                        raise ValueError("CSV header and row fields do not align")
                    yield row

            # Preserve leading zeroes, literal NA labels, and unselected prose verbatim.
            # Only score fields are numeric. Measurement conversion happens in phenotypes.
            df = pd.DataFrame.from_records(records(), columns=header)
        if scores:
            numeric = {
                "lab_available", "lab_positive", "margin", "q", "s", "y", "negated",
                "log_lr", "text_term", "eta", "P", "confidence", "prior_eff",
            }
            for col in numeric.intersection(header):
                try:
                    df[col] = df[col].mask(df[col] == "").astype(float)
                except (ValueError, TypeError):
                    raise ValueError(f"Invalid numeric scores in {col!r}") from None
        return df
    raise ValueError(f"Unsupported input format {suf!r}; use .csv or .parquet")


def _write_table(df: pd.DataFrame, path: Path) -> None:
    suf = path.suffix.lower()
    path.parent.mkdir(parents=True, exist_ok=True)
    if suf == ".parquet":
        df.to_parquet(path, index=False)
    elif suf == ".csv":
        df.to_csv(path, index=False)
    else:
        raise ValueError(f"Unsupported output format {suf!r}; use .csv or .parquet")


def _cmd_score(args: argparse.Namespace) -> int:
    df = _read_table(Path(args.input))
    phenos = tuple(p.strip() for p in args.phenotypes.split(",")) if args.phenotypes else SHARED_PHENOTYPES
    for p in phenos:
        if p not in ALL_PHENOTYPES:
            raise ValueError(f"Unknown phenotype {p!r}; valid options: {ALL_PHENOTYPES}")
    scores, priors = score_cohort(
        df,
        phenotypes=phenos,
        split_col=args.split_col,
        train_label=args.train_label,
        id_col=args.id_col,
        stratum_col=args.stratum_col or None,
        value_suffix=args.value_suffix,
        apply_persistence=not args.no_persistence,
    )
    out_path = Path(args.output)
    _write_table(scores, out_path)
    if args.priors_output:
        _write_table(priors, Path(args.priors_output))
    print(f"Scored {len(scores):,} admission-phenotype pairs -> {out_path}")
    return 0


def _cmd_triage(args: argparse.Namespace) -> int:
    scores = _read_table(Path(args.input), scores=True)
    stratum_col = args.stratum_col or None
    if args.split_col not in scores:
        raise ValueError("Missing split column for triage")
    train_df = scores[scores[args.split_col].astype(str) == args.train_label]
    eval_df = scores[scores[args.split_col].astype(str) == args.eval_label] if args.eval_label else scores
    ref = fit_triage_reference(train_df, stratum_col=stratum_col)
    ranked = rank_for_review(eval_df, ref, id_col=args.id_col)
    _write_table(ranked, Path(args.output))
    print(f"Ranked {len(ranked):,} pairs for manual audit -> {args.output}")
    return 0


def _cmd_targets(args: argparse.Namespace) -> int:
    scores = _read_table(Path(args.input), scores=True)
    out = build_glc_soft_targets(scores, alpha=args.alpha)
    _write_table(out, Path(args.output))
    print(f"Generated GLC-Soft targets for {len(out):,} pairs -> {args.output}")
    return 0


def _cmd_mask(args: argparse.Namespace) -> int:
    df = _read_table(Path(args.input))
    cols = [c.strip() for c in args.columns.split(",")]
    if not all(cols) or len(set(cols)) != len(cols):
        raise ValueError("Provide distinct, non-blank text columns to mask")
    for col in cols:
        if col not in df.columns:
            raise ValueError(f"Column {col!r} not found in {args.input}")
        df[col] = df[col].astype("string").fillna("").map(mask_clinical_text)
    _write_table(df, Path(args.output))
    print(f"Masked columns {cols} across {len(df):,} rows -> {args.output}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cohort = generate_synthetic_cohort(
        n_patients=args.n_patients,
        seed=args.seed,
        language=args.language,
    )
    scores, priors = score_cohort(cohort, stratum_col="site")
    targets = build_glc_soft_targets(scores)
    ref = fit_triage_reference(scores[scores["split"] == "train"], stratum_col="site")
    triage = rank_for_review(scores[scores["split"] == "test"], ref)

    cohort.to_csv(out_dir / "synthetic_cohort.csv", index=False)
    priors.to_csv(out_dir / "priors.csv", index=False)
    scores.to_csv(out_dir / "scores.csv", index=False)
    targets.to_csv(out_dir / "targets.csv", index=False)
    triage.to_csv(out_dir / "triage.csv", index=False)
    print(
        f"Demo complete ({len(cohort)} synthetic stays, {len(scores)} scored pairs, "
        f"{len(triage)} ranked test pairs) -> {out_dir}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="glc-ehr",
        description=(
            "GLC-EHR v2.1: Guideline-anchored laboratory-narrative confidence scoring, "
            "soft-target supervision, and chart-review prioritization (research use only)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_score = sub.add_parser("score", help="Score a stay-level cohort CSV/Parquet.")
    p_score.add_argument("--input", required=True, help="Input stay-level .csv or .parquet file.")
    p_score.add_argument("--output", required=True, help="Output scored pairs .csv or .parquet file.")
    p_score.add_argument("--priors-output", default="", help="Optional output file for fitted training priors.")
    p_score.add_argument("--phenotypes", default="", help="Comma-separated phenotypes (default: 8 shared phenotypes).")
    p_score.add_argument("--split-col", default="split", help="Column identifying train/val/test split.")
    p_score.add_argument("--train-label", default="train", help="Value in --split-col denoting training stays.")
    p_score.add_argument("--id-col", default="encounter_id", help="Unique stay identifier column.")
    p_score.add_argument("--stratum-col", default="", help="Optional stratification column (e.g. site).")
    p_score.add_argument("--value-suffix", default="first", help="Suffix for analyte columns (default: first).")
    p_score.add_argument("--no-persistence", action="store_true", help="Disable repeat-measurement persistence scaling.")
    p_score.set_defaults(func=_cmd_score)

    p_triage = sub.add_parser("triage", help="Rank scored pairs for manual audit (GLC Triage v2.1).")
    p_triage.add_argument("--input", required=True, help="Input scored pairs .csv or .parquet file.")
    p_triage.add_argument("--output", required=True, help="Output ranked pairs .csv or .parquet file.")
    p_triage.add_argument("--split-col", default="split", help="Split column name.")
    p_triage.add_argument("--id-col", default="encounter_id", help="Stay identifier for breaking ties.")
    p_triage.add_argument("--train-label", default="train", help="Training partition label for ECDF fitting.")
    p_triage.add_argument("--eval-label", default="test", help="Partition to rank (empty = rank all rows).")
    p_triage.add_argument("--stratum-col", default="", help="Optional stratification column (e.g. site).")
    p_triage.set_defaults(func=_cmd_triage)

    p_targets = sub.add_parser("targets", help="Build GLC-Soft v2.1 training targets and weights.")
    p_targets.add_argument("--input", required=True, help="Input scored pairs .csv or .parquet file.")
    p_targets.add_argument("--output", required=True, help="Output table with target and weight columns.")
    p_targets.add_argument("--alpha", type=float, default=0.25, help="Soft target scaling for non-negated R3 (default: 0.25).")
    p_targets.set_defaults(func=_cmd_targets)

    p_mask = sub.add_parser("mask", help="Mask numeric labs and listed drugs. Output can still identify people.")
    p_mask.add_argument("--input", required=True, help="Input .csv or .parquet file.")
    p_mask.add_argument("--output", required=True, help="Output masked .csv or .parquet file.")
    p_mask.add_argument("--columns", required=True, help="Comma-separated text columns to mask.")
    p_mask.set_defaults(func=_cmd_mask)

    p_demo = sub.add_parser("demo", help="Run an end-to-end synthetic cohort demonstration.")
    p_demo.add_argument("--n-patients", type=int, default=60, help="Number of synthetic patients (default: 60).")
    p_demo.add_argument("--seed", type=int, default=20260101, help="Random seed.")
    p_demo.add_argument("--language", choices=["en", "zh"], default="en", help="Synthetic note language.")
    p_demo.add_argument("--out", required=True, help="Output directory for synthetic demo tables.")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command != "demo":
        paths = [Path(args.input), Path(args.output)]
        if getattr(args, "priors_output", ""):
            paths.append(Path(args.priors_output))
        for i, path in enumerate(paths):
            if path.suffix.lower() not in {".csv", ".parquet"}:
                raise ValueError("Use .csv or .parquet for every table")
            for other in paths[:i]:
                if path.resolve() == other.resolve() or (path.exists() and other.exists() and path.samefile(other)):
                    raise ValueError("Input and output tables must have distinct paths")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
