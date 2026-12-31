# GLC-EHR (v2.1)

**Guideline-anchored laboratory–narrative confidence scoring, soft-target supervision, and chart-review prioritization for electronic health records (EHRs).**

> **Research use only.** All outputs produced by `glc-ehr` are uncalibrated research curation indices intended strictly for retrospective data auditing, chart-review prioritization, and machine learning supervision. Outputs must **not** be used to alter clinical records or guide patient care.

## Overview

Clinical narrative notes frequently disagree with structured screening measurements in two clinically distinct directions:

- **Omitted abnormalities (`R3`)**: a stay meets a clinical screening threshold, yet the narrative contains no affirmative mention of the phenotype.
- **Screen-negative documented diagnoses (`R4`)**: the narrative affirms a condition (commonly a treated chronic disease such as diabetes, dyslipidemia, hyperuricemia, or hypertension) while the initial screening measurement lies below cutoffs.

`glc-ehr` assigns every measured admission–phenotype pair a continuous positivity score $P \in (0, 1)$ by combining:

$$\eta = \operatorname{logit}(\pi) + T(q, s) + \log(\mathrm{LR}), \qquad P = \operatorname{expit}(\eta)$$

where $\pi$ is a training-only empirical prior (union prior for chronic phenotypes; measurement-only prior otherwise), $T(q, s)$ weights contextual narrative assertion strength $s$ by documentation quality $q \in [0, 1]$, and $\log(\mathrm{LR})$ quantifies bounded, chronic-attenuated screening evidence from the first qualifying measurement. Confidence in the recorded binary narrative label $y \in \{0, 1\}$ equals $P$ when $y = 1$ and $1 - P$ when $y = 0$. Pairs without an evaluable screen form state `R5` and remain strictly indeterminate (`NaN`).

### Included modules

| Module | Capability |
|---|---|
| `glc_ehr.phenotypes` | Ten guideline-anchored phenotypes (8 core + 2 extensions), 2021 race-free CKD-EPI eGFR, canonical unit conversions, and repeat-measurement persistence scaling |
| `glc_ehr.parser` | Header stripping, numeric lab and dictionary medication masking, deterministic Chinese/English contextual assertions, and a training-fitted Documentation Quality Index (`DQI`) |
| `glc_ehr.scoring` | Training-only prior fitting, continuous `P` and label confidence scoring, `R1–R5` partitioning, and asymmetric `GLC-Safe` v2.1 rules |
| `glc_ehr.targets` | `GLC-Soft` v2.1 soft-target & weight construction plus `SoftSym` class-balancing weights |
| `glc_ehr.triage` | `GLC Triage v2.1` (`Tiered-ECDF`) chart-review prioritization |
| `glc_ehr.hybrid` | Optional prior-centered log-odds residual fusion for out-of-fold neural scores |
| `glc_ehr.synthetic` | 100% synthetic cohort generator (zero real patient data) for testing and quickstart demos |
| `glc_ehr.cli` | Command-line interface (`glc-ehr`) for CSV/Parquet pipelines |

## Installation

Requires Python $\ge 3.10$ with `numpy`, `pandas`, and `scipy` (`pyarrow` optional for Parquet I/O).

```bash
pip install git+https://github.com/yanzeLi9501/glc-ehr.git
```

Or install locally in editable mode with development/test dependencies:

```bash
git clone https://github.com/yanzeLi9501/glc-ehr.git
cd glc-ehr
pip install -e ".[dev]"
pytest
```

## Quickstart (Python API)

```python
from glc_ehr import (
    build_glc_soft_targets,
    compute_softsym_weights,
    fit_triage_reference,
    generate_synthetic_cohort,
    rank_for_review,
    score_cohort,
)

# 1. Generate a synthetic demo cohort (replace with your own stay-level DataFrame)
cohort = generate_synthetic_cohort(n_patients=80, seed=20260101, language="en")

# 2. Fit training-only templates, length ranks, and priors; score all stays
scores, priors = score_cohort(cohort, stratum_col="site")

# 3. Build GLC-Soft v2.1 soft targets and SoftSym class-balancing weights
targets = build_glc_soft_targets(scores)
train_dm = targets[(targets["split"] == "train") & (targets["phenotype"] == "diabetes")]
loss_weights = compute_softsym_weights(
    train_dm["target"].to_numpy(),
    train_dm["weight"].to_numpy(),
)

# 4. Fit Tiered-ECDF reference on concordant training pairs and rank test pairs for review
ref = fit_triage_reference(scores[scores["split"] == "train"], stratum_col="site")
ranked = rank_for_review(scores[scores["split"] == "test"], ref)
print(ranked[["review_rank", "encounter_id", "phenotype", "state", "P", "confidence"]].head())
```

See [examples/quickstart.py](examples/quickstart.py) for a complete runnable script.

## Command-Line Interface

```bash
# Run an end-to-end synthetic demo
glc-ehr demo --n-patients 60 --language en --out ./demo_output

# Score a custom stay-level CSV or Parquet table
glc-ehr score --input stays.csv --output scores.csv --priors-output priors.csv --stratum-col site

# Rank test pairs for manual chart audit
glc-ehr triage --input scores.csv --output triage_ranked.csv --stratum-col site

# Construct targets and weights for every split. Select training rows before fitting a model.
glc-ehr targets --input scores.csv --output glc_soft_targets.csv

# Mask selected text features. The output still includes all other columns.
glc-ehr mask --input stays.csv --output stays_masked.csv --columns cc,hpi,pmh,exam
```

## Expected Input Schema

For `score_cohort()` or `glc-ehr score`, provide one row per adult admission. Use unique column names and distinct input and output files. CSV input must be rectangular UTF-8 with a header. Quote multiline fields and use empty fields for missing values. Identifier strings retain leading zeros.

- **Identifiers and partition** require a unique `encounter_id` and patient-disjoint `split` values (`train` / `val` / `test`). Supply optional `patient_id` to check patient separation automatically. Each stratum (e.g. `site`) needs at least one training stay. Use nonblank keys without surrounding spaces.
- **Demographics**: `age_years` (adult $\ge 18$), `sex_female` (`1` female, `0` male).
- **Narrative text** requires at least one of `cc`, `hpi`, `pmh`, or `exam`. If present, `course` and `discharge` also contribute to retrospective labels and quality. Omit them for admission-only analyses.
- **Canonical stay-level measurements** (any subset; missing analytes yield state `R5` indeterminate): `hb_first` (g/L), `cr_first` ($\mu$mol/L), `a1c_first` (%), `fpg_first` (mmol/L), `glu_first` (mmol/L), `tc_first` / `ldl_first` / `tg_first` / `hdl_first` (mmol/L), `ua_first` ($\mu$mol/L), `alt_first` / `ast_first` (U/L), `tbil_first` ($\mu$mol/L), `alb_first` (g/L), `plt_first` ($10^9$/L), `k_first` (mmol/L), `sbp_first` / `dbp_first` (mmHg), plus optional `<analyte>_n` and `<analyte>_abn` counts for repeat-measurement persistence scaling. Use `convert_analyte_unit()` to convert US/SI units before scoring.

### Input checks and output interpretation

* Scoring uses the eight core phenotypes by default. Pass `phenotypes=ALL_PHENOTYPES` for all ten. The CLI accepts an explicit comma-separated list via `--phenotypes`. A boolean `train_mask` must agree with the training split when both are present. Fit any precomputed narrative features on the same training partition.
* Nonnumeric, nonfinite, and out-of-range measurements are treated as missing per analyte. See `PLAUSIBILITY_BOUNDS` in [phenotypes.py](src/glc_ehr/phenotypes.py). A valid component can still determine a composite screen. Anemia requires a valid sex code. eGFR also requires adult age. Missing or inconsistent counts do not scale evidence.
* The parser distinguishes affirmation, uncertainty, negation, and family history. Keep the `negated` flag when exporting scores. A hedge can take precedence in `s` while an explicit negation still protects R3 against positive proposals and softening. GLC-Safe never flags chronic R4 as negative.
* R5 has missing laboratory evidence, `eta`, `P`, confidence, and review priority. Its action is `indeterminate`. The separate GLC-Soft training rule retains the narrative label with default weight 0.5. SoftSym normalizes each nonzero training task to mean weight one, leaving all-zero tasks at zero.
* Fit the triage reference on training rows only, including at least one measured concordant pair. R3/R4 rank first by prior-free disagreement. R1/R2 follow by their right-inclusive empirical percentile (zero for an unseen stratum and phenotype combination). R5 comes last. Ties use lexical encounter ID, phenotype, then input order. Without an ID column, tied rows retain input order.
* Hybrid fusion skips absent modalities and fills missing probabilities within a supplied modality with 0.5 by default. This can contribute nonzero evidence when the reference prior differs from 0.5.

## Supported Built-in Phenotypes

| Phenotype key | Screening criteria (canonical units) | Chronic | Default attenuation $c$ |
|---|---|---:|---:|
| `anemia` | Hb $< 130$ g/L (male) or $< 120$ g/L (female) | No | 0.05 |
| `diabetes` | HbA1c $\ge 6.5\%$, FPG $\ge 7.0$ mmol/L, or glucose $\ge 11.1$ mmol/L | Yes | 0.40 |
| `renal_impairment` | 2021 CKD-EPI eGFR $< 60$ mL/min/1.73 m$^2$ | No | 0.05 |
| `dyslipidemia` | TC $\ge 6.2$, LDL $\ge 4.1$, TG $\ge 2.3$, or HDL $< 1.0$ mmol/L | Yes | 0.40 |
| `hyperuricemia` | Urate $> 420$ $\mu$mol/L | Yes | 0.30 |
| `hepatic_injury` | ALT $\ge 80$ U/L, TBIL $\ge 34.2$ $\mu$mol/L, or AST $\ge 80$ U/L with ALT $\ge 40$ U/L | No | 0.10 |
| `hypoalbuminemia` | Albumin $< 35$ g/L | No | 0.05 |
| `thrombocytopenia` | Platelets $< 100 \times 10^9$/L | No | 0.05 |
| `hypokalemia` *(ext.)* | Potassium $< 3.5$ mmol/L | No | 0.05 |
| `hypertension_bp` *(ext.)* | SBP $\ge 140$ or DBP $\ge 90$ mmHg | Yes | 0.55 |

## Data Governance & Privacy Notice

This repository contains **software code and synthetic test fixtures only**. No patient records, institutional datasets, model weights, or private credentials are included.

**Masking does not de-identify records.** The rule-based mask removes selected numeric values, units, headings, and dictionary drug names. It can miss unfamiliar wording and preserves unrelated prose, identifiers, and unselected columns. The parser can misinterpret ambiguous mentions. Review local performance before research use.

Keep inputs and generated outputs in approved private storage. Scores retain encounter keys and may retain site and split labels. Targets and triage preserve their input columns. Treat CSV text as untrusted data when importing it into spreadsheets. Never commit real inputs, outputs, or logs.

## License

Released under the [MIT License](LICENSE).

## Citation

If you use `glc-ehr` in academic work, please cite:

> Li, Y., Tao, C., Yin, X., Chen, K., Zheng, Y., Zhang, H., Liang, M., & Yang, K. *Guideline-based scoring of phenotype labels in hospital notes* (2026). Software repository: https://github.com/yanzeLi9501/glc-ehr
