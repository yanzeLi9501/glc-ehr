"""Unit tests for clinical note masking, contextual assertion parsing, and DQI."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from glc_ehr.parser import (
    NarrativeParser,
    assertion_strength_from_section_flags,
    compute_documentation_quality,
    mask_clinical_text,
    parse_narrative_cohort,
    split_clauses,
)


def test_mask_clinical_text_removes_digits_labs_drugs_and_headers() -> None:
    note_zh = "入院诊断：2型糖尿病。主诉：既往糖尿病史，空腹血糖12.5 mmol/L偏高，口服二甲双胍，胰岛素治疗。"
    masked_zh = mask_clinical_text(note_zh)
    assert "12.5" not in masked_zh
    assert "mmol/L" not in masked_zh
    assert "偏高" not in masked_zh
    assert "二甲双胍" not in masked_zh
    assert "胰岛素" not in masked_zh
    assert "入院诊断" not in masked_zh
    assert "糖尿病" in masked_zh

    note_en = "Admission Diagnosis: Diabetes. Admitted in April with glucose 240 mg/dL, on metformin and atorvastatin."
    masked_en = mask_clinical_text(note_en)
    assert "240" not in masked_en
    assert "metformin" not in masked_en.lower()
    assert "atorvastatin" not in masked_en.lower()
    assert "April" in masked_en


def test_bilingual_contextual_parser_precedence_and_enumeration() -> None:
    parser = NarrativeParser(phenotypes=("diabetes", "hypertension_bp", "anemia"))

    # Chinese enumerated negation across ideographic comma '、'
    f_neg_zh = parser.observe("否认高血压、糖尿病病史。")
    assert f_neg_zh == [4, 4, 0]

    # Chinese family history without self-reference
    f_fam_zh = parser.observe("其父患高血压、糖尿病。")
    assert f_fam_zh == [8, 8, 0]

    # Chinese hedged mention
    f_hedge_zh = parser.observe("贫血待排，糖尿病不除外。")
    assert f_hedge_zh == [2, 0, 2]

    # English affirmation, negation, hedge, and possessive family history
    assert parser.observe("Patient has history of diabetes mellitus.") == [1, 0, 0]
    assert parser.observe("Patient denies diabetes and hypertension.") == [4, 4, 0]
    assert parser.observe("Possible anemia, cannot exclude diabetes.") == [2, 0, 2]
    assert parser.observe("Patient's father had diabetes.") == [8, 0, 0]


def test_assertion_strength_precedence() -> None:
    # Two sections per stay:
    # Stay 0: multi-section affirmative -> s = 1.0, y = 1
    # Stay 1: single-section affirmative + negated -> affirmation wins -> s = 0.75, y = 1
    # Stay 2: hedged + negated -> hedge wins -> s = 0.25, y = 0
    # Stay 3: negated only -> s = -0.5, y = 0
    # Stay 4: family-history only -> s = 0.0, y = 0
    flags = np.array([[1, 1], [1, 4], [2, 4], [4, 0], [8, 0]], dtype=np.uint8)
    s, y, _ = assertion_strength_from_section_flags(flags)
    assert np.allclose(s, [1.0, 0.75, 0.25, -0.5, 0.0])
    assert list(y) == [1, 1, 0, 0, 0]


def test_documentation_quality_training_only_and_bounds() -> None:
    df = pd.DataFrame(
        {
            "encounter_id": ["E1", "E2", "E3", "E4"],
            "cc": ["Routine visit.", "Diabetes history.", "", "Anemia evaluated."],
            "hpi": ["Detailed presenting illness history.", "Short.", "", "History of anemia and diabetes."],
            "pmh": ["History of diabetes and anemia.", "Denies diabetes.", "", "Known anemia."],
            "exam": ["Normal exam.", "Exam normal.", "", "Unremarkable exam."],
            "course": ["Monitored anemia.", "Stable.", "", "Monitored diabetes and anemia."],
            "discharge": ["Discharged home.", "Stable.", "", "Discharged home."],
        }
    )
    train_mask = np.array([True, True, False, False])
    base, _, per_pheno = compute_documentation_quality(
        df, train_mask=train_mask, phenotypes=("anemia", "diabetes")
    )
    for key in ("q_complete", "q_len", "q_nonboiler", "q_spec", "q_no_loo"):
        assert np.all((base[key] >= 0.0) & (base[key] <= 1.0))
    # Empty stay E3 has q == 0.0
    assert base["q_no_loo"][2] == 0.0
    assert per_pheno["diabetes"]["q"][2] == 0.0
    # Non-empty concordant stay E4 has finite LOO concordance
    assert np.isfinite(per_pheno["diabetes"]["q_loo"][3])


def test_masks_bilingual_values_drug_names_and_decimal_headers() -> None:
    assert mask_clinical_text("服用metformin500mg，HbA1c7.4%") == "服用 ，"
    assert mask_clinical_text("Hb A1c 6.5%") == ""
    assert mask_clinical_text("glucose 240 mg/dL eGFR 49 mL/min/1.73 m² PLT 85×10^9/L") == ""
    assert mask_clinical_text("metoprolol 25mg linagliptin vildagliptin benazepril") == ""
    assert mask_clinical_text("Admission Diagnosis: HbA1c 7.5, diabetes. Known anemia.") == "Known anemia."
    assert mask_clinical_text("诊断：血糖7.5，糖尿病。既往贫血。") == "既往贫血。"
    assert mask_clinical_text("Diagnosis: diabetes.", remove_headers=False) == "Diagnosis: diabetes."


def test_context_survives_masking_and_distinguishes_competing_cues() -> None:
    parser = NarrativeParser(("anemia", "diabetes", "hypertension_bp"))
    for text, expected in [
        ("No history of anemia or diabetes mellitus or hypertension.", [4, 4, 4]),
        ("Denies anemia, diabetes, and hypertension.", [4, 4, 4]),
        ("Denies anemia, diabetes and hypertension.", [4, 4, 4]),
        ("Denies anemia, diabetes is present.", [4, 1, 0]),
        ("Denies anemia, patient has diabetes.", [4, 1, 0]),
        ("Denies anemia\nDiabetes documented.", [4, 1, 0]),
        ("Patient denies anemia but has diabetes.", [4, 1, 0]),
        ("Patient denies anemia and has diabetes.", [4, 1, 0]),
        ("Diabetes present with possible anemia.", [2, 1, 0]),
        ("No complications of diabetes.", [0, 1, 0]),
        ("Possible anemia and no diabetes.", [2, 4, 0]),
        ("Diabetes cannot be ruled out. Anemia ruled out.", [4, 2, 0]),
        ("Patient’s father had diabetes.", [0, 8, 0]),
        ("患者父亲患糖尿病，但患者无高血压。", [0, 8, 4]),
        ("高血压10年，高血糖五年。", [0, 1, 1]),
        ("否认糖尿病并有高血压。", [0, 4, 1]),
        ("糖尿病家族史。贫血已排除。", [4, 8, 0]),
        ("不排除糖尿病。", [0, 2, 0]),
    ]:
        assert parser.observe(mask_clinical_text(text)) == expected, text
    assert NarrativeParser(("diabetes",)).observe("Denies anemia, diabetes, and hypertension.") == [4]


def test_qualitative_platelet_mention_survives_numeric_mask() -> None:
    parser = NarrativeParser(("thrombocytopenia",))
    assert parser.observe(mask_clinical_text("血小板偏低。")) == [1]
    for text in ("血小板90偏低", "血小板偏低为90", "血小板 90×10^9/L 偏低"):
        assert mask_clinical_text(text) == ""


def test_english_spelling_and_context_sensitive_custom_patterns() -> None:
    parser = NarrativeParser(("diabetes", "dyslipidemia", "hyperuricemia", "hypoalbuminemia", "hypokalemia"))
    assert parser.observe("Hyperglycaemia, dyslipidaemia, hyperuricaemia, hypoalbuminaemia, hypokalaemia") == [1] * 5
    parser = NarrativeParser(("a", "b"), {"a": r"(?<=first )term", "b": r"(?<=second )term"})
    assert parser.observe("first term. second term.") == [1, 1]
    with pytest.raises(ValueError, match="non-empty"):
        NarrativeParser(("a",), {"a": ""})


def test_dqi_clause_protection_training_isolation_and_ties() -> None:
    assert split_clauses("Known anemia. Normal exam.\nRoutine visit.") == ["Known anemia", "Normal exam", "Routine visit"]
    df = pd.DataFrame({"cc": pd.Categorical(["Known anemia. Routine visit.", "Known anemia.", None, "New text."])})
    train = [True, True, False, False]
    base, _, records = compute_documentation_quality(df, train, phenotypes=("anemia",))
    assert base["substantive_len"].tolist() == [11, 11, 0, 7]
    assert base["q_len"].tolist() == [0.5, 0.5, 0.0, 0.0]
    assert records["anemia"]["q"][2] == 0.0
    assert np.isnan(records["anemia"]["q_loo"]).all()
    df["cc"] = ["Known anemia. Routine visit.", "Known anemia.", "Different.", "Known anemia and diabetes."]
    updated, _, _ = compute_documentation_quality(df, train, phenotypes=("anemia",))
    for axis in base:
        np.testing.assert_array_equal(base[axis][:2], updated[axis][:2])


def test_dqi_leave_one_out_counts_other_phenotypes_only() -> None:
    df = pd.DataFrame({
        "cc": ["Diabetes and anemia."],
        "pmh": ["Diabetes."],
        "course": ["Diabetes."],
    })
    _, _, records = compute_documentation_quality(df, [True], phenotypes=("anemia", "diabetes"))
    assert records["anemia"]["q_loo"][0] == 0.5
    assert records["diabetes"]["q_loo"][0] == 0.0


def test_invalid_parser_inputs_fail_without_silent_coercion() -> None:
    for flags in ([[np.nan]], [[0.5]], [[-1]], [[16]], [1, 2]):
        with pytest.raises(ValueError, match="section_flags"):
            assertion_strength_from_section_flags(np.asarray(flags))
    for names in ((), ("anemia", "anemia")):
        with pytest.raises(ValueError, match="phenotypes"):
            NarrativeParser(names)
    df = pd.DataFrame({"cc": ["Known anemia.", None]})
    for train in ([True, np.nan], ["train", "test"], [True], [[True], [False]], [False, False], True):
        with pytest.raises(ValueError, match="train_mask"):
            compute_documentation_quality(df, train)
    with pytest.raises(ValueError, match="train_mask"):
        compute_documentation_quality(df.iloc[:0], [])
    with pytest.raises(ValueError, match="distinct"):
        compute_documentation_quality(df, [True, False], course_sections=("cc",))
    with pytest.raises(ValueError, match="admission_sections"):
        compute_documentation_quality(df.rename(columns={"cc": "course"}), [True, False])
    for ids in (["a", None], ["a", "a"], ["a", " "]):
        with pytest.raises(ValueError, match="identifier"):
            parse_narrative_cohort(df.assign(encounter_id=ids), [True, False])
