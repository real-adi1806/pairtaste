"""Guards for every text file that would be pushed: no em or en dashes, no private details."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "data", ".pytest_cache", "__pycache__", ".ruff_cache", "runs"}
TEXT_SUFFIXES = {".py", ".md", ".json", ".toml", ".html", ".txt", ".csv", ".cfg", ".yml", ".yaml"}
AMP = "&"  # entities are built from parts so this file does not trip its own check
BANNED = [chr(0x2014), chr(0x2013)] + [AMP + e for e in
                                        ("mdash;", "ndash;", "#8212;", "#8211;", "#x2014;", "#x2013;")]
# The user name of whoever runs the tests (their home folder), read at run time so no name is
# written into this file. Short generic account names such as "root" or "runner" are skipped.
HOME_NAME = Path.home().name
PRIVATE = [re.compile(p) for p in (
    "/" + "Users/",                                       # home paths
    "/" + "home/",
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.(com|org|net|uk|io|ai)\b",  # email addresses
    r"(sk-|hf_|ghp_)[A-Za-z0-9]{16,}",                     # API keys
)] + ([re.compile(re.escape(HOME_NAME), re.IGNORECASE)] if len(HOME_NAME) >= 8 else [])


def text_files():
    for path in ROOT.rglob("*"):
        if any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts):
            continue
        if path.is_file() and (path.suffix in TEXT_SUFFIXES or path.name in ("LICENSE", ".gitignore")):
            yield path


def test_there_are_files_to_check():
    names = {p.name for p in text_files()}
    assert {"README.md", "LICENSE", "cli.py", "picker.html", "results.json"} <= names


def test_no_em_or_en_dashes():
    offenders = [f"{p.relative_to(ROOT)}: {b!r}" for p in text_files()
                 for b in BANNED if b in p.read_text(encoding="utf-8")]
    assert not offenders, offenders


def _without_repo_url(text):
    """The public repo URL legitimately carries the author's GitHub handle, which may equal the
    home folder name of the machine running the tests; every other use of it still fails."""
    return text.replace(f"github.com/{HOME_NAME}/", "github.com/OWNER/")


def test_no_private_details():
    offenders = [f"{p.relative_to(ROOT)}: {rx.pattern}" for p in text_files()
                 for rx in PRIVATE if rx.search(_without_repo_url(p.read_text(encoding="utf-8")))]
    assert not offenders, offenders


def test_licence_holder():
    assert "Copyright (c) 2026 pairtaste contributors" in (ROOT / "LICENSE").read_text()
