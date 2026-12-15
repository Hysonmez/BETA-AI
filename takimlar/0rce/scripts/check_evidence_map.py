#!/usr/bin/env python3
"""Check the README criterion -> evidence table: every number must appear byte-for-byte in a file cited in its row.

    python3 scripts/check_evidence_map.py                     # checks README.md of the team folder
    python3 scripts/check_evidence_map.py --official docs/kaynaklar/degerlendirme_sayfasi_2026-12-15.md

Rules (one table row at a time):
  * The table is the first Markdown table under the heading ``## Değerlendirme ölçütlerine göre kanıt``.
  * Column 1 quotes the organiser's evaluation page. It is not checked against repo files; with ``--official``
    every double-quoted fragment of it (split on "…") must appear in that page (whitespace and "> " markers
    normalised). An archived copy of the page is in docs/kaynaklar/.
  * Cited files are the relative Markdown link targets in the ``Kaynak`` column only (found by header name);
    links in other columns (e.g. the ``Sınır`` column's LIMITATIONS items) are narrative, not evidence, and do
    not count. Every cited file must exist; ``.gz`` files are read decompressed.
  * Links (label and target) are removed, then every number token in columns 2..n (e.g. ``0.949904``, ``2812``,
    ``2,4``) must occur in at least one cited file, not as part of a longer number. Digits that are part of an
    identifier are not number tokens: a digit run directly preceded by a letter, digit, ``_`` or ``-`` or
    directly followed by a letter (``O1``, ``p99``, ``SHA256``, ``ICM-20948``, ``0rce``) is skipped.
  * Single-digit tokens (``0``, ``1``) are checked too but almost always match; the summary counts them
    separately so the total is not read as more than it is.
  * Only numbers are checked. Qualitative words next to a number (e.g. "iki koşuda da") are not; they are
    checked by hand and their source must still be cited in the row.
Exit code 0 when every number is found, 1 otherwise. Standard library only.
"""
from __future__ import annotations

import argparse
import gzip
import re
import sys
from pathlib import Path
from typing import List, Tuple

SECTION = "## Değerlendirme ölçütlerine göre kanıt"
LINK = re.compile(r"\[([^\]]*)\]\(([^)\s]+)\)")
NUMBER = re.compile(r"(?<![A-Za-z\d_.,-])\d+(?:[.,]\d+)*(?![A-Za-z\d])")
SOURCE_HEADER = "Kaynak"


def section_table(readme_text: str) -> Tuple[List[str], List[List[str]]]:
    """Return (header cells, data rows) of the first table under SECTION."""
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
    return rows[0], rows[1:]


def section_rows(readme_text: str) -> List[List[str]]:
    """Return the data rows (cells) of the first table under SECTION."""
    return section_table(readme_text)[1]


def source_column(header: List[str]) -> int:
    for i, h in enumerate(header):
        if h.strip().lower() == SOURCE_HEADER.lower():
            return i
    raise SystemExit(f"evidence table has no {SOURCE_HEADER!r} column")


def read_cited(p: Path) -> str:
    data = p.read_bytes()
    if p.suffix == ".gz":
        data = gzip.decompress(data)
    return data.decode("utf-8", errors="replace")


def number_in(token: str, text: str) -> bool:
    pat = r"(?<![\d.,])" + re.escape(token) + r"(?![\d]|[.,]\d)"
    return re.search(pat, text) is not None


def check_row(cells: List[str], base: Path, src_col: int = 3) -> Tuple[List[str], List[str]]:
    """Return (problems, checked_numbers) for one row; only links in column ``src_col`` are sources."""
    problems: List[str] = []
    src = cells[src_col] if src_col < len(cells) else ""
    targets = [t.split("#", 1)[0] for _, t in LINK.findall(src) if "://" not in t]
    texts = []
    for t in dict.fromkeys(targets):
        p = (base / t)
        if not p.is_file():
            problems.append(f"cited file missing: {t}")
            continue
        texts.append(read_cited(p))
    if not texts:
        problems.append(f"no cited repo file in the {SOURCE_HEADER!r} column")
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
    header, rows = section_table(readme.read_text(encoding="utf-8"))
    src_col = source_column(header)
    official = Path(a.official).read_text(encoding="utf-8") if a.official else None
    bad = 0
    total = 0
    weak = 0
    for i, cells in enumerate(rows, 1):
        problems, checked = check_row(cells, readme.parent, src_col)
        if official is not None:
            problems += check_quotes(cells, official)
        total += len(checked)
        weak += sum(len(c) == 1 for c in checked)
        for p in problems:
            print(f"row {i}: {p}")
        bad += len(problems)
    print(f"{len(rows)} rows, {total} numbers checked ({weak} of them single-digit), {bad} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
