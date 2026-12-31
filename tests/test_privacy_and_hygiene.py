"""Repository hygiene, privacy, and zero-credential/zero-raw-data guard tests."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_CONTENT_PATTERNS = [
    # Hardcoded local workstation paths
    re.compile(r"(?i)(?:(?<!\?)\b[a-z]:[\\/][a-z0-9_.-]+[\\/]|/(?:users|home|root|tmp|mnt|opt|srv|var)/[\w.-]+)"),
    re.compile(r"(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b"),
    re.compile(r"(?im)^\s*(?:host(?:name)?|identityfile|proxycommand)\s+\S+|"
               r"\b(?:ssh|sftp|socks5h?)://|(?:ssh-(?:rsa|ed25519)|ecdsa-sha2-[\w-]+)[ \t]+[a-z0-9+/]{16,}"),
    re.compile(r"""(?i)\b(?:api[_-]?key|password|access[_-]?token|client[_-]?secret|(?:http|https|all)_proxy)"""
               r"""\s*["']?\s*[:=]\s*["']?[^\s"']{4,}"""),
    # Private IPs, localhost proxies, SSH/private keys, and API/VCS tokens
    re.compile(
        r"(?:\b(?:127\.0\.0\.1|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)\b|"
        r"gh[pousr]_[A-Za-z0-9]{10,}|github_pat_[A-Za-z0-9_]{10,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|"
        r"BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY|\b(?:\d{1,3}\.){3}\d{1,3}\b)",
        re.I,
    ),
    # Direct personal identifiers (mobile phone numbers or 18-digit national IDs)
    re.compile(r"(?<![\d.])(?:1[3-9]\d{9}|\d{6}(?:19|20)\d{2}(?:0[1-9]|1[012])[0-3]\d{4}[0-9Xx])(?!\d)"),
]

FORBIDDEN_EXTENSIONS = {
    ".csv",
    ".tsv",
    ".parquet",
    ".feather",
    ".xlsx",
    ".xls",
    ".npy",
    ".npz",
    ".pt",
    ".pth",
    ".bin",
    ".safetensors",
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".env",
    ".pdf",
    ".docx",
    ".db",
    ".sqlite",
    ".gz", ".tar", ".zip", ".7z", ".whl", ".onnx", ".ckpt", ".h5", ".joblib", ".pkl",
    ".pickle", ".json", ".jsonl", ".dta", ".sav", ".arrow", ".xlsm", ".dcm", ".nii",
    ".log", ".crt", ".ppk", ".sqlite3", ".ipynb", ".xml",
}


def test_repo_contains_zero_data_files_or_sensitive_strings() -> None:
    checked = 0
    for path in REPO_ROOT.rglob("*"):
        rel = path.relative_to(REPO_ROOT)
        if any(
            part in {".git", "__pycache__", ".pytest_cache", "build", "dist", ".venv", "venv"}
            or part.endswith(".egg-info")
            for part in rel.parts
        ):
            continue
        assert not path.is_symlink(), f"Unexpected symlink: {rel}"
        if not path.is_file():
            continue
        assert not path.name.lower().startswith(".env")
        assert path.suffix.lower() not in FORBIDDEN_EXTENSIONS, f"Disallowed file type in repo: {rel}"
        text = path.read_text(encoding="utf-8")
        assert "\x00" not in text, f"Unexpected binary content in {rel}"
        checked += 1
        for pat in FORBIDDEN_CONTENT_PATTERNS:
            if pat.search(text):
                # Do not echo a potential secret into CI logs.
                raise AssertionError(f"Forbidden pattern detected in {rel}")
    assert checked >= 12
