"""Quickstart example demonstrating GLC-EHR v2.1 on a 100% synthetic cohort."""

from __future__ import annotations

from glc_ehr import (
    build_glc_soft_targets,
    compute_softsym_weights,
    fit_triage_reference,
    generate_synthetic_cohort,
    rank_for_review,
    score_cohort,
)


def main() -> None:
    cohort = generate_synthetic_cohort(n_patients=80, seed=20260101, language="en")
    scores, priors = score_cohort(cohort, stratum_col="site")

    print("Fitted training priors (first 6 rows):")
    print(priors[["site", "phenotype", "prior_source", "pi_lab", "pi_union", "pi_eff"]].head(6).to_string(index=False))

    print("\nConcordance state counts:")
    print(scores["state"].value_counts().sort_index().to_string())

    targets = build_glc_soft_targets(scores)
    train_dm = targets[(targets["split"] == "train") & (targets["phenotype"] == "diabetes")]
    eff_w = compute_softsym_weights(train_dm["target"].to_numpy(), train_dm["weight"].to_numpy())
    print(f"\nGLC-Soft diabetes training pairs: {len(train_dm)}, mean SoftSym weight: {eff_w.mean():.4f}")

    ref = fit_triage_reference(scores[scores["split"] == "train"], stratum_col="site")
    ranked = rank_for_review(scores[scores["split"] == "test"], ref)
    print("\nTop 5 test pairs prioritized for manual audit:")
    cols = ["review_rank", "encounter_id", "site", "phenotype", "state", "P", "confidence", "triage_tier", "triage_priority"]
    print(ranked[cols].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
