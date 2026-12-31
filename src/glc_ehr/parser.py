"""Deterministic clinical narrative masking, contextual assertion parsing, and DQI.

Implements:
- Header stripping and numeric laboratory/drug masking firewall (for masked text streams)
- NegEx/ConText-inspired bilingual (Chinese + English) clause-scoped assertion parser
  distinguishing patient affirmation, hedging, explicit negation, and family history
- Documentation Quality Index (DQI, q in [0, 1]) fitted strictly on training admissions
"""

from __future__ import annotations

import collections
import re
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from glc_ehr.phenotypes import ALL_PHENOTYPES, SHARED_PHENOTYPES

ADMISSION_SECTIONS: tuple[str, ...] = ("cc", "hpi", "pmh", "exam")
COURSE_SECTIONS: tuple[str, ...] = ("course", "discharge")

HEADING_PATTERN = re.compile(
    r"(?:(?:入院|门诊|初步|术前|术后|出院|最终|鉴别|主要|其他|临床|病理|疾病)诊断|"
    r"诊断依据|出院医嘱|辅助检查|(?:^|(?<=[。.;；\r\n]))[ \t]*家族史|(?:家族史|诊断)\s*[:：]|"
    r"(?<![a-z])(?:(?:(?:admission|discharge|preliminary|final|differential|primary)\s+)?"
    r"diagnos(?:is|es)|family\s+history|discharge\s+instructions)\s*[:：])"
    r"(?:[^。\n\r.]|\.(?=\d))*[。.]?",
    re.IGNORECASE,
)

DRUG_PATTERN_STR = (
    r"(?:重组人|精蛋白|门冬|甘精|德谷|赖脯|地特|诺和|谷赖|预混|短效|长效|中效)?胰岛素|"
    r"二甲双胍|格列(?:苯脲|齐特|美脲|吡嗪|喹酮|本脲)|(?:瑞|那|米替)格列奈|"
    r"(?:西|沙|利|维|阿|曲|替|洛)格列汀|(?:吡|罗)格列酮|(?:达|恩|卡|艾|恒)格列净|"
    r"贝那鲁肽|利司那肽|洛塞那肽|司美格鲁肽|别嘌呤醇|普罗布考|非诺贝特|可乐定|"
    r"(?:阿托伐|瑞舒伐|辛伐|普伐|氟伐|洛伐|匹伐)他汀|(?:缬|氯|厄贝|替米|奥美|坎地)沙坦|"
    r"(?:氨氯|硝苯|非洛|尼莫|乐卡尼|拉西)地平|(?:比索|美托|阿替|普萘)洛尔|"
    r"(?:贝那|培哚|依那|卡托|福辛|雷米)普利|优泌[乐林]|优思灵|安达唐|诺和[锐灵平达益]|"
    r"来得时|甘舒霖|万苏平|捷诺维|倍欣|格华止|拜唐苹|卡博平|美迪康|糖适平|达美康|唐力|"
    r"诺和龙|欧唐静|怡可安|艾汀|文迪雅|利拉鲁肽|格列[本吡齐美喹波奈脲酮]|列净|格列汀|"
    r"列汀|列酮|列奈|格鲁肽|度拉糖肽|塞那肽|司美格鲁|艾塞那|阿卡波糖|伏格列波糖|米格列醇|"
    r"双胍|糖脉康|消渴丸|降糖(?:药|片)|达格|恩格|卡格|非布司他|非布索坦|别嘌[醇呤]|苯溴马隆|"
    r"立加利仙|优立通|菲布力|痛风定|秋水仙碱|丙磺舒|尿酸酶|氯化钾|氯化鉀|补达秀|枸橼酸钾|"
    r"门冬氨酸钾镁|果糖二磷酸钾|钾缓释片|补钾|补充.{0,2}钾|他汀|血脂康|依折麦布|贝特|脂必妥|"
    r"依洛尤单抗|阿利西尤单抗|立普妥|可定|舒降之|洛伐他汀|降脂药|沙坦|普利|地平|洛尔|唑嗪|"
    r"氢氯噻嗪|螺内酯|吲达帕胺|倍他乐克|拜新同|络活喜|降压药|多烯磷脂酰胆碱|谷胱甘肽|"
    r"甘草酸|水飞蓟|护肝片|双环醇|联苯双酯|熊去氧胆酸|肾康注射液|尿毒清|海昆肾喜|"
    r"促红细胞生成素|促红素|重组人血小板生成素|艾曲泊帕|海曲泊帕|血小板生成素|升血小板胶囊|"
    r"蔗糖铁|硫酸亚铁|琥珀酸亚铁|多糖铁|右旋糖酐铁|人(?:血|血清)?白蛋白|输注.{0,3}白蛋白|"
    r"补充.{0,3}白蛋白|"
    r"(?i:(?<![a-z])(?:insulin|metformin|glipizide|glyburide|glimepiride|acarbose|sitagliptin|"
    r"empagliflozin|dapagliflozin|canagliflozin|liraglutide|semaglutide|pioglitazone|"
    r"kcl|potassium\s+chloride|febuxostat|allopurinol|benzbromarone|atorvastatin|"
    r"rosuvastatin|simvastatin|pravastatin|fluvastatin|lovastatin|pitavastatin|ezetimibe|"
    r"epo|epoetin|[a-z]*(?:gliptin|glinide|gliflozin|glutide|glitazone)|"
    r"sglt(?:\s*[-‐]?2)?|glp\s*[-‐]?1|dpp\s*[-‐]?4|"
    r"(?:lo|val|irbe|telmi|olme|cande|azil)sartan|"
    r"(?:capto|enala|lisino|rami|benaze|fosino|perindo|quina)pril|"
    r"(?:amlo|nife|felo|nimo|nicar|laci|lercani)dipine|"
    r"(?:metopro|bisopro|ateno|proprano|carvedi|labeta|nebivo|esmo)lol)(?![a-z]))"
)

ANALYTE_TOKEN_STR = (
    # Avoid erasing a disease suffix before a duration, e.g. the 血压 in 高血压10年.
    r"(?<![高低])(?:血红蛋白|血色素|糖化血红蛋白|血糖|葡萄糖|肌酐|肌肝|血小板|[白清]蛋白|尿酸|"
    r"甘油三[酯脂]|胆固醇|[高低]密度脂蛋白|转氨酶|氨基转移酶|胆红素|血钾|收缩压|舒张压|血压)|"
    r"(?i:(?<![a-z])(?:(?:hb\s*)?a1c|hb|hgb|egfr|scr|cr|glu|fbg|fpg|rpg|alt|ast|tbil|alb|plt|sua|ua|tc|tg|ldl|hdl|bp|"
    r"ha?emoglobin|creatinine|glucose|platelets?|albumin|uric\s+acid|cholesterol|potassium|blood\s+pressure)(?![a-z])|k\+)"
)

CN_NUM = "零〇一二两三四五六七八九十百千点"

MASK_PATTERN = re.compile(
    DRUG_PATTERN_STR
    + r"|(?:"
    + ANALYTE_TOKEN_STR
    + r")\s*(?:偏低|偏高)?\s*(?:测得|测定|为|约|达|是|升高至|降低至|结果)?[\s:：=<>~＜＞＋+\-—]*["
    + CN_NUM
    + r"\d]+(?:[.．]\d+)?|"
    + r"(?i:ml\s*/\s*min(?:\s*/\s*1\.73\s*m[²2])?|"
    + r"(?:[μµum]?mol|[μµum]?g|iu|u|ml|min|mm|ng)\s*[/／·]\s*(?:mol|ml|dl|l|升|分钟)|"
    + r"mmhg|[×x*]?\s*10\s*(?:[×x*^~]\s*9|⁹)\s*/\s*l|"
    + r"(?<![a-z])(?:mg|[μµu]g|ml|iu)(?![a-z])|毫摩尔每升|克每升|微摩尔每升|毫摩尔/升|微摩尔/升|克/升)|"
    + r"\d+(?:[.．]\d+)?|[%％↑↓⇧⇩↗↘⇑⇓]|偏高|(?<!血小板)偏低|危急值"
)

DEFAULT_PHENOTYPE_PATTERNS: dict[str, str] = {
    "anemia": r"贫血|(?i:(?<![a-z])ana?emia(?![a-z]))",
    "diabetes": (
        r"糖尿病|高血糖|血糖升高|糖尿病足|血糖增高|"
        r"(?i:(?<![a-z])(?:t[12]?dm|dm|diabetes(?:\s+mellitus)?|hyperglyca?emia)(?![a-z]))"
    ),
    "renal_impairment": (
        r"肾功能(?:不全|损害|异常|衰竭)|肾衰|肾损伤|慢性肾[脏]?病|尿毒症|"
        r"肾功(?:异常|不全|衰竭)|肾功能减退|"
        r"(?i:(?<![a-z])(?:ckd|aki|chronic\s+kidney\s+disease|renal\s+(?:impairment|insufficiency|failure))(?![a-z]))"
    ),
    "dyslipidemia": (
        r"高脂血症|高血脂|血脂异常|高胆固醇|高甘油三|脂代谢紊乱|血脂紊乱|血脂升高|高脂症|"
        r"(?i:(?<![a-z])(?:dyslipida?emia|hyperlipida?emia|hypercholesterola?emia)(?![a-z]))"
    ),
    "hyperuricemia": (
        r"高尿酸|痛风|尿酸升高|尿酸增高|"
        r"(?i:(?<![a-z])(?:hyperurica?emia|gout)(?![a-z]))"
    ),
    "hepatic_injury": (
        r"肝功能(?:异常|不全|损害|衰竭)|肝损[伤害]|转氨酶升高|高胆红素|"
        r"肝功异常|肝功不全|肝酶升高|肝衰竭|"
        r"(?i:(?<![a-z])(?:hepatic\s+injury|liver\s+(?:injury|dysfunction|failure)|transaminitis)(?![a-z]))"
    ),
    "hypoalbuminemia": (
        r"低白蛋白|低蛋白血症|低清蛋白|白蛋白降低|白蛋白减少|"
        r"(?i:(?<![a-z])hypoalbumina?emia(?![a-z]))"
    ),
    "thrombocytopenia": (
        r"血小板(?:减少|降低|偏低|下降)|(?i:(?<![a-z])thrombocytopenia(?![a-z]))"
    ),
    "hypokalemia": (
        r"低[血]?钾|血钾降低|血钾下降|(?i:(?<![a-z])hypokala?emia(?![a-z]))"
    ),
    "hypertension_bp": (
        r"高血压|血压升高|血压增高|(?i:(?<![a-z])(?:htn|hypertension)(?![a-z]))"
    ),
}

NEG_PATTERN = re.compile(
    r"否认|未患|没[有患]|未见|未发现|不伴|排除|除外|无(?!法|论|明显诱因|诱因|故|症状|痛性|规律)|"
    r"(?i:\b(?:denies|denied|denying|no(?!\s+(?:change\s+in|complications?\s+of))|not\s+have|"
    r"absence\s+of|without|rules\s+out|ruled\s+out|negative\s+for)\b)"
)
POST_NEG_PATTERN = re.compile(
    r"\s*(?:已?排除|已?除外|病史阴性|(?i:(?:(?:was|is|has\s+been)\s+)?(?:ruled\s+out|excluded|denied|absent)\b))"
)
REL_PATTERN = re.compile(
    r"父|母|兄|弟|姐|妹|子女|儿子|女儿|家族|亲属|"
    r"(?i:\b(?:(?:grand)?(?:father|mother|parents?)|brother|sister|siblings?|son|daughter|family\s+history)\b)"
)
SELF_PATTERN = re.compile(r"本人|患者|自己|病人|(?i:\b(?:patient(?!['’]s)|self)\b)")
HEDGE_PATTERN = re.compile(
    r"待排|待查|待定|不除外|不排除|无法排除|未能排除|可疑|疑似|可能[性]?|考虑[?？]|[？?]|"
    r"(?i:\b(?:possible|probable|suspected|rule\s+out|cannot\s+(?:exclude|be\s+(?:excluded|ruled\s+out))|"
    r"not\s+(?:excluded|ruled\s+out)|likely|questionable)\b)"
)
# Match compound hedges before their embedded negation (e.g. 不排除).
CUE_PATTERN = re.compile(
    f"(?P<hedge>{HEDGE_PATTERN.pattern})|(?P<negation>{NEG_PATTERN.pattern})|"
    r"(?P<affirmation>并有|(?<!不)伴有|(?i:\band\s+(?:has|reports)\b))"
)
POST_HEDGE_PATTERN = re.compile(
    r"\s*(?:病?史|(?i:is|was|has\s+been)\s+)?[（(]?\s*(?:" + HEDGE_PATTERN.pattern + r")"
)
SEP_PATTERN = re.compile(r"[。；;！？!?，,\r\n|.]|但|(?i:\b(?:but|however|yet)\b)")
TRAIL_PATTERN = re.compile(r"[。；;！!，,、\r\n|.]|但|以及|(?i:\b(?:and|or|but|however|yet)\b)")
# Recognize adjacent list items even when only a subset of phenotypes was requested.
PRECEDING_ITEM = re.compile(
    r"(?=[a-zA-Z])(?:" + "|".join(DEFAULT_PHENOTYPE_PATTERNS.values())
    + r")(?i:\s*,\s*(?:(?:and|or|nor)\s+)?|\s+(?:and|or|nor)\s+)\Z"
)
NEW_PREDICATE = re.compile(
    r"\s*(?:is|was|has|had|present|confirmed|diagnosed|documented|noted|controlled|treated)\b", re.IGNORECASE
)
ROS_PATTERN = re.compile(
    r"否认|未见|未闻|无明显|^无|未及|未触|[阴（(]性|正常|(?i:\b(?:denies|unremarkable|normal|negative)\b)"
)
MISSING_PATTERN = re.compile(
    r"具体不详|不详|未详|空缺|不清楚|不明确|未提供|未问及|未填写|不知名|未记录|未获得|未知|截断|[？?]+|"
    r"(?i:\b(?:unknown|not\s+documented|not\s+available|unclear|unreported)\b)"
)
CLINICAL_HEDGE_PATTERN = re.compile(
    r"待排|待查|不除外|不排除|可疑|疑似|(?i:\b(?:suspected|rule\s+out|cannot\s+exclude)\b)"
)
CLAUSE_PATTERN = re.compile(r"[。；;！？!?，,、\n\r|.]+")
STRIP_PATTERN = re.compile(r'[\s\[\]{}"“”《》〈〉<>★☆…#@*\\/\-：:~_．+]+')


def strip_headers(text: str) -> str:
    """Remove structured diagnosis headings, discharge instructions, and family-history headers."""
    if not isinstance(text, str) or not text:
        return ""
    return HEADING_PATTERN.sub("", text)


def mask_clinical_text(text: str, *, remove_headers: bool = True) -> str:
    """Mask numeric labs, units, directional tokens and dictionary drugs.

    This feature mask does not de-identify text. Line breaks delimit assertion contexts.
    """
    if not isinstance(text, str) or not text:
        return ""
    cleaned = strip_headers(text) if remove_headers else text
    lines = (MASK_PATTERN.sub(" ", " ".join(line.split())) for line in cleaned.splitlines())
    return "\n".join(" ".join(line.split()) for line in lines).strip()


def split_clauses(text: str) -> list[str]:
    """Split masked clinical prose into normalized non-empty clauses."""
    if not isinstance(text, str) or not text:
        return []
    parts = (STRIP_PATTERN.sub(" ", part).strip() for part in CLAUSE_PATTERN.split(text))
    return [part for part in parts if part]


class NarrativeParser:
    """Deterministic contextual parser mapping clinical text to phenotype assertion flags.

    Bit flags returned per phenotype:
    - 1: patient affirmation
    - 2: hedged / uncertain mention
    - 4: explicit negation
    - 8: family-history-only mention
    """

    def __init__(
        self,
        phenotypes: Sequence[str] = ALL_PHENOTYPES,
        patterns: Mapping[str, str] | None = None,
    ) -> None:
        self.phenotypes = tuple(phenotypes)
        if not self.phenotypes or len(set(self.phenotypes)) != len(self.phenotypes):
            raise ValueError("phenotypes must be non-empty and unique")
        merged = dict(DEFAULT_PHENOTYPE_PATTERNS)
        if patterns:
            merged.update(patterns)
        self._compiled: list[re.Pattern[str]] = []
        for p in self.phenotypes:
            if p not in merged:
                raise ValueError(f"No regex pattern defined for phenotype {p!r}")
            pattern = re.compile(merged[p])
            if pattern.search("") is not None:
                raise ValueError(f"Pattern for {p!r} must match a non-empty mention")
            self._compiled.append(pattern)

    def observe(self, text: str) -> list[int]:
        """Return bit flags for each phenotype in ``text``."""
        flags = [0] * len(self.phenotypes)
        if not isinstance(text, str) or not text:
            return flags

        # Match directly in context. Re-matching isolated tokens breaks custom
        # lookarounds and can assign overlapping mentions to the wrong phenotype.
        matches = ((i, m) for i, pat in enumerate(self._compiled) for m in pat.finditer(text))
        for d_idx, match in matches:
            if match.start() == match.end():
                raise ValueError("A phenotype pattern matched an empty mention")
            left_raw = text[max(0, match.start() - 128) : match.start()]
            right_raw = text[match.end() : match.end() + 32]
            right = TRAIL_PATTERN.split(right_raw, 1)[0]
            if "," in left_raw and not NEW_PREDICATE.match(right):
                while previous := PRECEDING_ITEM.search(left_raw):
                    left_raw = left_raw[:previous.start()]
            left = SEP_PATTERN.split(left_raw)[-1]
            relatives = list(REL_PATTERN.finditer(left))
            cues = list(CUE_PATTERN.finditer(left))
            if (relatives and not SELF_PATTERN.search(left, relatives[-1].end())) or re.match(r"\s*家族史", right):
                flag = 8
            elif POST_HEDGE_PATTERN.match(right) or (
                match.start() > 0 and text[match.start() - 1] in ("?", "？")
            ):
                flag = 2
            elif POST_NEG_PATTERN.match(right):
                flag = 4
            elif cues and cues[-1].lastgroup != "affirmation":
                flag = 2 if cues[-1].lastgroup == "hedge" else 4
            else:
                flag = 1
            flags[d_idx] |= flag
        return flags


def assertion_strength_from_section_flags(section_flags: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert ``(n_stays, n_sections)`` bit flags into assertion strength ``s`` and binary ``y``.

    Precedence across sections:
    - >=2 affirmative sections -> s = 1.0, y = 1
    - 1 affirmative section -> s = 0.75, y = 1
    - hedged (no affirmation) -> s = 0.25, y = 0
    - explicitly negated (no affirmation or hedge) -> s = -0.5, y = 0
    - absent or family history only -> s = 0.0, y = 0
    """
    raw = np.asarray(section_flags)
    if (
        raw.ndim != 2
        or raw.dtype.kind not in "biuf"
        or not np.isin(raw, np.arange(16)).all()
    ):
        raise ValueError("section_flags must be a two-dimensional array of integer bit masks in [0, 15]")
    arr = raw.astype(np.uint8, copy=False)
    bits = np.bitwise_or.reduce(arr, axis=1)
    yes = (arr & 1).sum(axis=1)
    hedged = (yes == 0) & ((bits & 2) > 0)
    negated = (bits & 4) > 0
    s = np.select([yes >= 2, yes > 0, hedged, negated], [1.0, 0.75, 0.25, -0.5], default=0.0)
    y = (yes > 0).astype(np.int8)
    return s.astype(np.float64), y, bits


def compute_documentation_quality(
    df: pd.DataFrame,
    train_mask: np.ndarray | Sequence[bool],
    *,
    admission_sections: Sequence[str] = ADMISSION_SECTIONS,
    course_sections: Sequence[str] = COURSE_SECTIONS,
    phenotypes: Sequence[str] = ALL_PHENOTYPES,
    parser: NarrativeParser | None = None,
    apply_mask: bool = True,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, dict[str, np.ndarray]]]:
    """Compute base Documentation Quality Index (DQI) axes and per-phenotype assertion outputs.

    Templates and substantive-length empirical percentiles are fitted strictly on
    ``train_mask`` rows to prevent validation/test leakage.
    """
    n = len(df)
    train = np.asarray(train_mask)
    if train.shape != (n,) or train.dtype != bool or not np.any(train):
        raise ValueError("train_mask must be a non-empty boolean mask matching len(df)")

    if not df.columns.is_unique:
        raise ValueError("DataFrame columns must be unique")
    adm_cols = [c for c in admission_sections if c in df.columns]
    crs_cols = [c for c in course_sections if c in df.columns]
    if not adm_cols:
        raise ValueError(f"None of admission_sections {list(admission_sections)} found in DataFrame")
    keys = adm_cols + crs_cols
    if len(set(keys)) != len(keys):
        raise ValueError("Admission and course sections must be distinct")

    active_parser = parser or NarrativeParser(phenotypes=phenotypes)
    cleaned: dict[str, list[str]] = {}
    for col in keys:
        vals = df[col].astype("string").fillna("").tolist()
        cleaned[col] = [mask_clinical_text(v) if apply_mask else strip_headers(v) for v in vals]

    # Learn boilerplate clauses (>=5% prevalence in training stays, protecting ROS and disease mentions)
    counts: collections.Counter[str] = collections.Counter()
    for i in np.flatnonzero(train):
        joined = "。".join(cleaned[c][i] for c in keys)
        counts.update(set(split_clauses(joined)))
    threshold = 0.05 * float(train.sum())
    templates = {
        clause
        for clause, freq in counts.items()
        if freq >= threshold
        and not ROS_PATTERN.search(clause)
        and not any(pattern.search(clause) for pattern in active_parser._compiled)
    }

    n_sec = len(keys)
    n_adm = len(adm_cols)
    n_pheno = len(active_parser.phenotypes)
    flags = np.zeros((n, n_sec, n_pheno), dtype=np.uint8)
    metrics = np.zeros((n, n_sec, 7), dtype=np.int32)

    for i in range(n):
        for j, col in enumerate(keys):
            text = cleaned[col][i]
            if not text:
                continue
            flags[i, j] = active_parser.observe(text)
            parts = split_clauses(text)
            char_cnt = 0
            removed = 0
            n_templ = 0
            n_ros = 0
            for part in parts:
                # Retain word boundaries for matching, omit spaces from lengths.
                length = len(part) - part.count(" ")
                char_cnt += length
                if part in templates:
                    removed += length
                    n_templ += 1
                elif ROS_PATTERN.search(part):
                    n_ros += 1
            n_miss = len(MISSING_PATTERN.findall(text))
            n_hedge = len(CLINICAL_HEDGE_PATTERN.findall(text))
            metrics[i, j] = (char_cnt, removed, n_templ, n_ros, n_miss, n_hedge, len(parts))

    totals = metrics.sum(axis=1)
    prose_len = totals[:, 0].astype(np.float64)
    removed_len = totals[:, 1].astype(np.float64)
    n_miss_tot = totals[:, 4].astype(np.float64)
    n_parts_tot = totals[:, 6].astype(np.float64)

    substantive_len = prose_len - removed_len
    q_complete = (metrics[:, :, 0] > 0).mean(axis=1).astype(np.float64)

    ref = np.sort(substantive_len[train & (substantive_len > 0)])
    q_len = np.zeros(n, dtype=np.float64)
    if len(ref) > 0:
        q_len = (
            np.searchsorted(ref, substantive_len, side="left")
            + np.searchsorted(ref, substantive_len, side="right")
        ) / (2.0 * len(ref))
        q_len = np.where(substantive_len > 0, q_len, 0.0)

    q_nonboiler = substantive_len / np.maximum(prose_len, 1.0)
    q_spec = np.where(prose_len > 0, np.exp(-10.0 * n_miss_tot / np.maximum(1.0, n_parts_tot)), 0.0)
    q_no_loo = 0.25 * (q_complete + q_len + q_nonboiler + q_spec)

    has_adm = metrics[:, :n_adm, 0].sum(axis=1) > 0
    has_course = metrics[:, n_adm:, 0].sum(axis=1) > 0 if crs_cols else np.zeros(n, dtype=bool)

    base = {
        "q_complete": q_complete,
        "q_len": q_len,
        "q_nonboiler": q_nonboiler,
        "q_spec": q_spec,
        "q_no_loo": q_no_loo,
        "substantive_len": substantive_len,
        "prose_len": prose_len,
        "has_adm": has_adm,
        "has_course": has_course,
    }

    # Per-phenotype leave-one-phenotype-out admission-course concordance + assertion summaries
    shared_indices = [i for i, p in enumerate(active_parser.phenotypes) if p in SHARED_PHENOTYPES]
    per_phenotype: dict[str, dict[str, np.ndarray]] = {}
    for d_idx, pheno in enumerate(active_parser.phenotypes):
        s, y, bits = assertion_strength_from_section_flags(flags[:, :, d_idx])
        keep = [i for i in shared_indices if i != d_idx]
        if crs_cols and keep:
            a = (flags[:, :n_adm, keep] & 1).sum(axis=1)
            b = (flags[:, n_adm:, keep] & 1).sum(axis=1)
            num = np.minimum(a, b).sum(axis=1).astype(np.float64)
            den = np.where(has_adm & has_course, np.maximum(a, b).sum(axis=1), 0).astype(np.float64)
        else:
            num = np.zeros(n, dtype=np.float64)
            den = np.zeros(n, dtype=np.float64)
        q_loo = np.divide(num, den, out=np.full(n, np.nan, dtype=np.float64), where=den > 0)
        axes = 4.0 + (den > 0).astype(np.float64)
        q = (4.0 * q_no_loo + np.nan_to_num(q_loo, nan=0.0)) / axes
        per_phenotype[pheno] = {
            "s": s,
            "y": y,
            "q": q,
            "q_loo": q_loo,
            "flags": bits,
            "negated": ((bits & 4) > 0).astype(np.int8),
            "hedged": ((y == 0) & ((bits & 2) > 0)).astype(np.int8),
            "family_only": (bits == 8).astype(np.int8),
        }

    return base, flags, per_phenotype


def parse_narrative_cohort(
    df: pd.DataFrame,
    train_mask: np.ndarray | Sequence[bool],
    *,
    phenotypes: Iterable[str] = SHARED_PHENOTYPES,
    admission_sections: Sequence[str] = ADMISSION_SECTIONS,
    course_sections: Sequence[str] = COURSE_SECTIONS,
    id_col: str = "encounter_id",
) -> pd.DataFrame:
    """Parse a stay-level EHR table into a long ``(encounter_id, phenotype, s, y, q)`` table."""
    pheno_tuple = tuple(phenotypes)
    if id_col not in df.columns:
        raise ValueError(f"Missing required identifier column {id_col!r}")
    if id_col in {"phenotype", "s", "y", "q", "q_loo", "negated", "hedged", "family_only"}:
        raise ValueError("Identifier column conflicts with a narrative output column")
    if (
        not df.columns.is_unique
        or df[id_col].duplicated().any()
        or df[id_col].astype("string").fillna("").str.strip().eq("").any()
    ):
        raise ValueError("Column names and encounter identifiers must be unique, with no missing identifiers")
    _, _, per_pheno = compute_documentation_quality(
        df,
        train_mask=train_mask,
        admission_sections=admission_sections,
        course_sections=course_sections,
        phenotypes=pheno_tuple,
    )
    frames = []
    ids = df[id_col].to_numpy()
    for p in pheno_tuple:
        rec = per_pheno[p]
        frames.append(
            pd.DataFrame(
                {
                    id_col: ids,
                    "phenotype": p,
                    "s": rec["s"],
                    "y": rec["y"],
                    "q": rec["q"],
                    "q_loo": rec["q_loo"],
                    "negated": rec["negated"],
                    "hedged": rec["hedged"],
                    "family_only": rec["family_only"],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
