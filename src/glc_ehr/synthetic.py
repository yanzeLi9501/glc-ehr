"""Deterministic 100% synthetic EHR cohort generator for demos and automated testing.

Contains zero real patient data, zero hospital identifiers, and zero real clinical prose.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_cohort(
    n_patients: int = 80,
    *,
    seed: int = 20260101,
    sites: tuple[str, ...] = ("SiteA", "SiteB"),
    language: str = "en",
) -> pd.DataFrame:
    """Generate a synthetic stay-level cohort with patient-disjoint train/val/test splits.

    Each synthetic stay contains demographics, canonical laboratory first values and counts,
    admission blood pressure, and synthetic clinical prose sections exhibiting concordant
    (R1/R2), omitted-abnormality (R3), screen-negative-chronic (R4), and unmeasured (R5) patterns.
    """
    if not isinstance(n_patients, (int, np.integer)) or n_patients < 10:
        raise ValueError("n_patients must be at least 10 to form non-empty train/val/test splits")
    if language not in ("en", "zh"):
        raise ValueError(f"language must be 'en' or 'zh', got {language!r}")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if (not isinstance(sites, (tuple, list)) or not sites
            or any(not isinstance(site, str) or not site or site.strip() != site for site in sites)
            or len(set(sites)) != len(sites)):
        raise ValueError("sites must be a non-empty sequence of distinct non-blank site names")
    n_train = 6 * (n_patients // 10) + min(6, n_patients % 10)
    if len(sites) > n_train:
        raise ValueError("Each site requires at least one training patient")

    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    enc_counter = 1
    split_counts = dict.fromkeys(("train", "val", "test"), 0)
    for p_idx in range(n_patients):
        pid = f"SYN_P{p_idx + 1:05d}"
        u = p_idx % 10
        split = "train" if u < 6 else ("val" if u < 8 else "test")
        site = sites[split_counts[split] % len(sites)]
        split_counts[split] += 1
        age = float(rng.integers(25, 85))
        sex_female = float(rng.integers(0, 2))
        n_stays = 1 if rng.random() < 0.7 else 2

        # Latent synthetic phenotype tendencies per patient
        has_dm = rng.random() < 0.28
        has_anemia = rng.random() < 0.22
        has_ckd = rng.random() < 0.18
        has_dyslip = rng.random() < 0.26
        has_hua = rng.random() < 0.16
        has_liver = rng.random() < 0.12
        has_alb = rng.random() < 0.15
        has_plt = rng.random() < 0.10

        for stay_k in range(n_stays):
            eid = f"SYN_E{enc_counter:06d}"
            enc_counter += 1

            # Synthetic laboratory values with realistic missingness (~12% R5)
            hb = np.nan if rng.random() < 0.10 else float(rng.normal(104.0 if has_anemia else 138.0, 12.0))
            cr = np.nan if rng.random() < 0.10 else float(np.clip(rng.normal(155.0 if has_ckd else 72.0, 25.0), 35.0, 600.0))
            # Simulate treated diabetes (normal admission glucose despite history -> R4)
            treated_dm = has_dm and (rng.random() < 0.35)
            a1c = np.nan if rng.random() < 0.35 else float(np.clip(rng.normal(7.6 if (has_dm and not treated_dm) else 5.6, 0.7), 4.0, 13.0))
            fpg = np.nan if rng.random() < 0.25 else float(np.clip(rng.normal(8.8 if (has_dm and not treated_dm) else 5.4, 1.3), 3.0, 20.0))
            glu = np.nan if rng.random() < 0.15 else float(np.clip(rng.normal(12.8 if (has_dm and not treated_dm) else 6.5, 2.2), 3.2, 26.0))
            tc = np.nan if rng.random() < 0.20 else float(np.clip(rng.normal(6.8 if has_dyslip else 4.5, 0.9), 2.0, 12.0))
            ldl = np.nan if rng.random() < 0.20 else float(np.clip(rng.normal(4.5 if has_dyslip else 2.6, 0.7), 0.8, 8.0))
            tg = np.nan if rng.random() < 0.20 else float(np.clip(rng.normal(2.9 if has_dyslip else 1.4, 0.6), 0.4, 10.0))
            hdl = np.nan if rng.random() < 0.20 else float(np.clip(rng.normal(0.9 if has_dyslip else 1.3, 0.2), 0.4, 2.8))
            ua = np.nan if rng.random() < 0.18 else float(np.clip(rng.normal(485.0 if has_hua else 310.0, 65.0), 120.0, 850.0))
            alt = np.nan if rng.random() < 0.15 else float(np.clip(rng.normal(115.0 if has_liver else 24.0, 28.0), 5.0, 500.0))
            ast = np.nan if rng.random() < 0.15 else float(np.clip(rng.normal(95.0 if has_liver else 22.0, 22.0), 5.0, 450.0))
            tbil = np.nan if rng.random() < 0.15 else float(np.clip(rng.normal(42.0 if has_liver else 12.0, 9.0), 2.0, 180.0))
            alb = np.nan if rng.random() < 0.15 else float(np.clip(rng.normal(30.5 if has_alb else 41.0, 3.2), 18.0, 52.0))
            plt = np.nan if rng.random() < 0.12 else float(np.clip(rng.normal(74.0 if has_plt else 215.0, 35.0), 18.0, 500.0))
            k = np.nan if rng.random() < 0.12 else float(np.clip(rng.normal(3.9, 0.4), 2.4, 5.8))
            sbp = float(np.clip(rng.normal(132.0, 18.0), 85.0, 210.0))
            dbp = float(np.clip(rng.normal(80.0, 11.0), 50.0, 125.0))

            # Construct synthetic prose with intentional omissions (R3), negations, and chronic mentions (R4)
            cc_parts, hpi_parts, pmh_parts, course_parts = [], [], [], []
            if language == "en":
                cc_parts.append("Admitted for routine evaluation.")
                if has_dm and rng.random() < 0.65:
                    pmh_parts.append("History of diabetes mellitus.")
                    course_parts.append("Monitored diabetes during admission.")
                elif has_dm and rng.random() < 0.15:
                    pmh_parts.append("Denies diabetes.")
                if has_anemia and rng.random() < 0.35:
                    hpi_parts.append("Known anemia noted on evaluation.")
                if has_ckd and rng.random() < 0.40:
                    pmh_parts.append("Chronic kidney disease in history.")
                if has_dyslip and rng.random() < 0.35:
                    pmh_parts.append("History of dyslipidemia.")
                if has_hua and rng.random() < 0.30:
                    pmh_parts.append("History of gout and hyperuricemia.")
                if has_liver and rng.random() < 0.30:
                    course_parts.append("Transaminitis and liver injury documented.")
                if has_alb and rng.random() < 0.25:
                    course_parts.append("Hypoalbuminemia noted.")
                if has_plt and rng.random() < 0.25:
                    course_parts.append("Thrombocytopenia observed.")
                exam_txt = "Physical examination unremarkable."
                disch_txt = "Discharged in stable condition."
            else:
                cc_parts.append("因常规评估入院。")
                if has_dm and rng.random() < 0.65:
                    pmh_parts.append("既往糖尿病病史。")
                    course_parts.append("住院期间监测糖尿病情况。")
                elif has_dm and rng.random() < 0.15:
                    pmh_parts.append("否认糖尿病。")
                if has_anemia and rng.random() < 0.35:
                    hpi_parts.append("病史提示贫血。")
                if has_ckd and rng.random() < 0.40:
                    pmh_parts.append("既往慢性肾脏病史。")
                if has_dyslip and rng.random() < 0.35:
                    pmh_parts.append("既往高脂血症。")
                if has_hua and rng.random() < 0.30:
                    pmh_parts.append("既往高尿酸及痛风史。")
                if has_liver and rng.random() < 0.30:
                    course_parts.append("病程记录肝功能异常。")
                if has_alb and rng.random() < 0.25:
                    course_parts.append("提示低白蛋白血症。")
                if has_plt and rng.random() < 0.25:
                    course_parts.append("提示血小板减少。")
                exam_txt = "体格检查未见明显异常。"
                disch_txt = "病情平稳出院。"

            rows.append(
                {
                    "encounter_id": eid,
                    "patient_id": pid,
                    "site": site,
                    "split": split,
                    "stay_index": stay_k + 1,
                    "age_years": age,
                    "sex_female": sex_female,
                    "hb_first": hb,
                    "hb_n": 2 if np.isfinite(hb) else 0,
                    "hb_abn": int(np.isfinite(hb) and hb < (120.0 if sex_female == 1.0 else 130.0)),
                    "cr_first": cr,
                    "a1c_first": a1c,
                    "fpg_first": fpg,
                    "glu_first": glu,
                    "tc_first": tc,
                    "ldl_first": ldl,
                    "tg_first": tg,
                    "hdl_first": hdl,
                    "ua_first": ua,
                    "alt_first": alt,
                    "ast_first": ast,
                    "tbil_first": tbil,
                    "alb_first": alb,
                    "plt_first": plt,
                    "k_first": k,
                    "sbp_first": sbp,
                    "dbp_first": dbp,
                    "cc": " ".join(cc_parts),
                    "hpi": " ".join(hpi_parts),
                    "pmh": " ".join(pmh_parts),
                    "exam": exam_txt,
                    "course": " ".join(course_parts),
                    "discharge": disch_txt,
                }
            )

    return pd.DataFrame(rows)
