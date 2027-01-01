"""Repository hygiene check ensuring no patient data files or credentials are committed."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_EXTENSIONS = {".csv", ".tsv", ".parquet", ".xlsx", ".xls", ".pt", ".pth", ".pkl", ".env"}
SECRET_PATTERN = re.compile(
    r"(?:gh[pousr]_[A-Za-z0-9]{10,}|github_pat_[A-Za-z0-9_]{10,}|sk-[A-Za-z0-9]{20,}|BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY)"
)


def test_repo_contains_no_data_files_or_secrets() -> None:
    checked = 0
    for path in REPO_ROOT.rglob("*"):
        rel = path.relative_to(REPO_ROOT)
        if any(
            part in {".git", "__pycache__", ".pytest_cache", "build", "dist", ".venv", "venv"}
            or part.endswith(".egg-info")
            for part in rel.parts
        ):
            continue
        if not path.is_file():
            continue
        assert path.suffix.lower() not in DATA_EXTENSIONS, f"Unexpected data file in repo: {rel}"
        text = path.read_text(encoding="utf-8")
        assert not SECRET_PATTERN.search(text), f"Potential credential detected in {rel}"
        checked += 1
    assert checked >= 12

