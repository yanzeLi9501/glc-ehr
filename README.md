# GLC-EHR

**Guideline-anchored confidence scoring, soft-target supervision, and chart-review prioritization for electronic health records.**

`glc-ehr` is a lightweight, hospital-agnostic Python toolkit that combines routine clinical screening measurements, contextual narrative assertions, documentation quality, and chronic-aware priors into an interpretable continuous confidence score $P \in (0, 1)$ for every measured admission–phenotype pair — with zero manual annotation.

## Key Multicenter Findings

Evaluated across **139,897 adult admissions (88,025 patients)** from three tertiary hospitals alongside a fourth-hospital structured-diagnosis cohort of **180,720 oncology stays**:

| Evaluation | Baseline | Baseline Mean | GLC-EHR | Improvement |
|---|---|---:|---:|---|
| **Direct record-level phenotyping** (36 held-out tasks, AUROC) | Contextual narrative labels (`Raw-Narrative y`) | 0.657 | **0.820** | **+0.163** (95% CI 0.154–0.173; 26/36 tasks ≥ +0.10) |
| **Direct record-level phenotyping** (36 held-out tasks, AUROC) | Keyword matching (`Naive-Keyword`) | 0.636 | **0.820** | **+0.184** (95% CI 0.175–0.193; 29/36 tasks ≥ +0.10) |
| **Direct record-level phenotyping** (36 held-out tasks, AUROC) | Fine-tuned text-only ERNIE | 0.739 | **0.820** | **+0.080** (30/36 wins; ERNIE + lab-network hybrid: **0.841**) |
| **Direct record-level phenotyping** (36 held-out tasks, AP) | Contextual narrative labels (`Raw-Narrative y`) | 0.301 | **0.438** | **+0.138** (95% CI 0.121–0.154) |
| **Masked admission-note classifiers** (72 tasks, text-only AUROC) | `Raw-Narrative` (pooled / cross-hospital) | 0.720 / 0.691 | **0.739 / 0.702** | **+0.018** pooled / **+0.011** transfer (+0.040 vs keywords) |
| **Chart-review prioritization** (50% disagreement resolution) | Binary disagreement / Random review | — | **GLC triage** | **8.9–18.3%** fewer reviews vs binary (**33.5–62.9%** vs random) |
| **Single-core CPU throughput** | 1,109,867 measured pairs | — | **0.22 s** | Deterministic vectorized scoring on standard hospital CPUs |

## Framework Overview

Hospital narratives and routine screening laboratories diverge in two asymmetric directions:

- **Omitted laboratory abnormalities (`R3`)**: a stay meets a clinical screening criterion while clinical prose lacks an affirmative mention.
- **Screen-negative chronic diagnoses (`R4`)**: clinical prose affirms a controlled chronic condition (such as diabetes, dyslipidemia, hyperuricemia, or hypertension) while initial admission tests fall below screening cutoffs.

For every measured admission–phenotype pair, `glc-ehr` computes:

$$\eta = \operatorname{logit}(\pi) + T(q, s) + \log(\mathrm{LR}), \qquad P = \operatorname{expit}(\eta)$$

where $\pi$ is a hospital training prior (chronic union prior for chronic phenotypes; measurement-positive prior otherwise), $T(q, s)$ weights contextual narrative assertion strength $s$ by the Documentation Quality Index $q \in [0, 1]$, and $\log(\mathrm{LR})$ encodes bounded, chronic-attenuated screening evidence from initial laboratory values (with optional within-stay repeat persistence). Label confidence equals $P$ when $y = 1$ and $1 - P$ when $y = 0$, while unmeasured pairs (`R5`) remain indeterminate (`NaN`).

### Included Modules

| Module | Capability |
|---|---|
| `glc_ehr.phenotypes` | Ten guideline-anchored phenotypes (8 core + 2 extensions), 2021 race-free CKD-EPI eGFR, canonical unit conversions, and repeat-measurement persistence |
| `glc_ehr.parser` | Header stripping, numeric laboratory/drug masking, bilingual (Chinese/English) contextual assertion parsing, and Documentation Quality Index (`DQI`) |
| `glc_ehr.scoring` | Training prior estimation, continuous `P` and label confidence scoring, `R1–R5` partitioning, and `GLC-Safe` reference tiers |
| `glc_ehr.targets` | `GLC-Soft` confidence-weighted training targets and symmetric soft-target class balancing |
| `glc_ehr.triage` | Two-tier empirical prioritization (`GLC triage`) for chart-review queues |
| `glc_ehr.hybrid` | Optional prior-centered log-odds residual fusion for out-of-fold neural models |
| `glc_ehr.synthetic` | Synthetic inpatient cohort generator for unit tests and quickstart demos |
| `glc_ehr.cli` | Command-line interface (`glc-ehr`) for CSV and Parquet datasets |

## Installation

Requires Python $\ge 3.10$ with `numpy`, `pandas`, and `scipy` (`pyarrow` optional for Parquet I/O).

```bash
pip install git+https://github.com/yanzeLi9501/glc-ehr.git
```

For local development and tests:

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

# 1. Generate a synthetic demo cohort (or load your own stay-level DataFrame)
cohort = generate_synthetic_cohort(n_patients=80, seed=20260101, language="en")

# 2. Fit training priors and documentation quality; compute continuous scores P and label confidence
scores, priors = score_cohort(cohort, stratum_col="site")

# 3. Build confidence-weighted soft targets and balanced training weights
targets = build_glc_soft_targets(scores)
train_dm = targets[(targets["split"] == "train") & (targets["phenotype"] == "diabetes")]
loss_weights = compute_softsym_weights(
    train_dm["target"].to_numpy(),
    train_dm["weight"].to_numpy(),
)

# 4. Prioritize test pairs for chart review
ref = fit_triage_reference(scores[scores["split"] == "train"], stratum_col="site")
ranked = rank_for_review(scores[scores["split"] == "test"], ref)
print(ranked[["review_rank", "encounter_id", "phenotype", "state", "P", "confidence"]].head())
```

See [examples/quickstart.py](examples/quickstart.py) for a complete runnable script.

## Command-Line Interface

```bash
# End-to-end synthetic demonstration
glc-ehr demo --n-patients 60 --language en --out ./demo_output

# Score a stay-level CSV or Parquet cohort
glc-ehr score --input stays.csv --output scores.csv --priors-output priors.csv --stratum-col site

# Prioritize scored test pairs for chart review
glc-ehr triage --input scores.csv --output triage_ranked.csv --stratum-col site

# Build confidence-weighted training targets and weights
glc-ehr targets --input scores.csv --output glc_soft_targets.csv

# Mask numeric laboratory values and listed medications in selected prose columns
glc-ehr mask --input stays.csv --output stays_masked.csv --columns cc,hpi,pmh,exam
```

## Input Schema

Provide one row per adult admission for `score_cohort()` or `glc-ehr score`:

- **Identifiers & split**: unique `encounter_id`, `split` (`train` / `val` / `test`), optional `patient_id` (verified patient-disjoint across splits), and optional `site` stratum.
- **Demographics**: `age_years` ($\ge 18$), `sex_female` (`1` female, `0` male).
- **Clinical prose**: one or more admission sections (`cc`, `hpi`, `pmh`, `exam`) and optional `course` and `discharge` sections.
- **Canonical laboratory values** (any available subset; missing analytes stay indeterminate `R5`): `hb_first` (g/L), `cr_first` ($\mu$mol/L), `a1c_first` (%), `fpg_first` (mmol/L), `glu_first` (mmol/L), `tc_first` / `ldl_first` / `tg_first` / `hdl_first` (mmol/L), `ua_first` ($\mu$mol/L), `alt_first` / `ast_first` (U/L), `tbil_first` ($\mu$mol/L), `alb_first` (g/L), `plt_first` ($10^9$/L), `k_first` (mmol/L), `sbp_first` / `dbp_first` (mmHg), plus optional `<analyte>_n` and `<analyte>_abn` repeat counts. Use `convert_analyte_unit()` for unit conversion.

## Supported Phenotypes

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

## Scope & License

This repository contains software code and synthetic test fixtures with no real patient data, released under the [MIT License](LICENSE) for research data curation and clinical machine learning.

## Citation

If you use `glc-ehr` in academic work, please cite:

> Li, Y., Tao, C., Yin, X., Chen, K., Zheng, Y., Zhang, H., Liang, M., & Yang, K. *Guideline-anchored confidence scoring for asymmetric laboratory–narrative discordance in hospital records* (2026). Software repository: https://github.com/yanzeLi9501/glc-ehr
