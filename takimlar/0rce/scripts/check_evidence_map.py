#!/usr/bin/env python3
"""Check the README criterion -> evidence table: every number must appear byte-for-byte in a file cited in its row.

    python3 scripts/check_evidence_map.py                     # checks README.md of the team folder
    python3 scripts/check_evidence_map.py --official page.md  # also checks the quoted criterion text

Rules (one table row at a time):
  * The table is the first Markdown table under the heading ``## Değerlendirme ölçütlerine göre kanıt``.
  * Column 1 quotes the organiser's evaluation page. It is not checked against repo files; with ``--official``
    every double-quoted fragment of it (split on "…") must appear in that page (whitespace and "> " markers
    normalised).
  * Cited files are the relative Markdown link targets anywhere in the row; each must exist.
  * Links (label and target) are removed, then every number token in columns 2..n (e.g. ``0.949904``, ``2812``,
    ``2,4``) must occur in at least one cited file, not as part of a longer number.
Exit code 0 when every number is found, 1 otherwise. Standard library only.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import List, Tuple

SECTION = "## Değerlendirme ölçütlerine göre kanıt"
LINK = re.compile(r"\[([^\]]*)\]\(([^)\s]+)\)")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def section_rows(readme_text: str) -> List[List[str]]:
    """Return the data rows (cells) of the first table under SECTION."""
    lines = readme_text.splitlines()
    try:
        start = next(i for i, ln in enumerate(lines) if ln.strip() == SECTION)
    except StopIteration:
        raise SystemExit(f"section not found: {SECTION!r}")
    rows: List[List[str]] = []
    in_table = False
    for ln in lines[start + 1:]:
        if ln.startswith("## "):
            break
        if ln.startswith("|"):
            in_table = True
            cells = [c.strip() for c in re.split(r"(?<!\\)\|", ln.strip())[1:-1]]
            if all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                continue
            rows.append(cells)
        elif in_table:
            break
    if len(rows) < 2:
        raise SystemExit("evidence table not found or empty")
    return rows[1:]  # drop the header row


def number_in(token: str, text: str) -> bool:
    pat = r"(?<![\d.,])" + re.escape(token) + r"(?![\d]|[.,]\d)"
    return re.search(pat, text) is not None


def check_row(cells: List[str], base: Path) -> Tuple[List[str], List[str]]:
    """Return (problems, checked_numbers) for one row."""
    problems: List[str] = []
    row = " | ".join(cells)
    targets = [t.split("#", 1)[0] for _, t in LINK.findall(row) if "://" not in t]
    texts = []
    for t in dict.fromkeys(targets):
        p = (base / t)
        if not p.is_file():
            problems.append(f"cited file missing: {t}")
            continue
        texts.append(p.read_text(encoding="utf-8", errors="replace"))
    if not texts:
        problems.append("no cited repo file in row")
    checked: List[str] = []
    for cell in cells[1:]:
        for tok in NUMBER.findall(LINK.sub(" ", cell)):
            checked.append(tok)
            if texts and not any(number_in(tok, tx) for tx in texts):
                problems.append(f"number {tok!r} not found in cited files {sorted(set(targets))}")
    return problems, checked


def check_quotes(cells: List[str], official: str) -> List[str]:
    # drop Markdown blockquote markers so a sentence wrapped inside a "> " block still matches
    norm = " ".join(re.sub(r"(?m)^\s*(?:>\s?)+", "", official).split())
    out = []
    for frag in re.findall(r'"([^"]+)"', cells[0]):
        for part in (p.strip() for p in frag.split("…")):
            if part and " ".join(part.split()) not in norm:
                out.append(f"quote not in official page: {part!r}")
    return out


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--readme", default=str(Path(__file__).resolve().parent.parent / "README.md"))
    ap.add_argument("--official", help="saved copy of the organiser's evaluation page (Markdown or text)")
    a = ap.parse_args(argv)
    readme = Path(a.readme)
    rows = section_rows(readme.read_text(encoding="utf-8"))
    official = Path(a.official).read_text(encoding="utf-8") if a.official else None
    bad = 0
    total = 0
    for i, cells in enumerate(rows, 1):
        problems, checked = check_row(cells, readme.parent)
        if official is not None:
            problems += check_quotes(cells, official)
        total += len(checked)
        for p in problems:
            print(f"row {i}: {p}")
        bad += len(problems)
    print(f"{len(rows)} rows, {total} numbers checked, {bad} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
