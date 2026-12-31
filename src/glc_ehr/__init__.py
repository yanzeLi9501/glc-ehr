"""GLC-EHR v2.1: Guideline-anchored laboratory-narrative confidence scoring for EHRs.

Intended strictly for research data curation, audit prioritization, and machine learning
supervision; outputs must not be used to alter clinical records or guide patient care.
"""

from __future__ import annotations

from glc_ehr.hybrid import compute_residual_log_odds, fuse_neural_residuals
from glc_ehr.parser import (
    ADMISSION_SECTIONS,
    COURSE_SECTIONS,
    NarrativeParser,
    compute_documentation_quality,
    mask_clinical_text,
    parse_narrative_cohort,
    strip_headers,
)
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
from glc_ehr.scoring import (
    SCORE_VERSION,
    PriorEstimate,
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
from glc_ehr.targets import build_glc_soft_targets, compute_softsym_weights
from glc_ehr.triage import (
    TriageReference,
    fit_triage_reference,
    rank_for_review,
    weighted_disagreement,
)

__version__ = "2.1.0"

__all__ = [
    "ADMISSION_SECTIONS",
    "ALL_PHENOTYPES",
    "CHRONIC_PHENOTYPES",
    "COURSE_SECTIONS",
    "DEFAULT_ATTENUATION",
    "NarrativeParser",
    "PriorEstimate",
    "SCORE_VERSION",
    "SHARED_PHENOTYPES",
    "TriageReference",
    "__version__",
    "apply_glc_safe",
    "apply_symmetric_policy",
    "assign_concordance_state",
    "build_glc_soft_targets",
    "compute_ckd_epi_2021_egfr",
    "compute_documentation_quality",
    "compute_lab_log_lr",
    "compute_phenotype_margin",
    "compute_residual_log_odds",
    "compute_softsym_weights",
    "compute_text_term",
    "convert_analyte_unit",
    "fit_priors",
    "fit_triage_reference",
    "fuse_neural_residuals",
    "generate_synthetic_cohort",
    "mask_clinical_text",
    "parse_narrative_cohort",
    "persistence_multiplier",
    "rank_for_review",
    "score_cohort",
    "score_pairs",
    "strip_headers",
    "weighted_disagreement",
]
