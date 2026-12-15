"""README criterion -> evidence table: every number must appear in a file cited in the same row."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_evidence_map", ROOT / "scripts" / "check_evidence_map.py")
cem = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cem)  # type: ignore[union-attr]


def _readme(tmp_path: Path, row: str) -> Path:
    (tmp_path / "src.json").write_text('{"f1": 0.949904, "n": 480, "rate": "2,4"}', encoding="utf-8")
    text = (f"# x\n\n{cem.SECTION}\n\nintro\n\n| Ölçüt | Kanıt | Sayı | Kaynak |\n|---|---|---|---|\n{row}\n\n"
            "## Next\n")
    p = tmp_path / "README.md"
    p.write_text(text, encoding="utf-8")
    return p


def test_real_readme_table_passes():
    assert cem.main(["--readme", str(ROOT / "README.md")]) == 0


def test_real_readme_has_one_row_per_quoted_criterion():
    rows = cem.section_rows((ROOT / "README.md").read_text(encoding="utf-8"))
    assert len(rows) >= 6
    assert all(r[0].startswith('"') for r in rows)


def test_number_found_passes(tmp_path):
    p = _readme(tmp_path, '| "q 30" | ok | `0.949904`, `480`, %2,4 | [s](src.json) |')
    assert cem.main(["--readme", str(p)]) == 0  # "30" in column 1 is not checked


def test_number_missing_fails(tmp_path, capsys):
    p = _readme(tmp_path, '| "q" | ok | `0.95` | [s](src.json) |')
    assert cem.main(["--readme", str(p)]) == 1
    assert "0.95" in capsys.readouterr().out


def test_prefix_of_longer_number_does_not_count(tmp_path):
    p = _readme(tmp_path, '| "q" | ok | `0.9499` | [s](src.json) |')
    assert cem.main(["--readme", str(p)]) == 1


def test_missing_cited_file_fails(tmp_path):
    p = _readme(tmp_path, '| "q" | ok | `480` | [s](nope.json) |')
    assert cem.main(["--readme", str(p)]) == 1


def test_link_labels_and_urls_are_not_numbers(tmp_path):
    p = _readme(tmp_path, '| "q" | [v 2026](https://example.org/9) | `480` | [md. 77](src.json) |')
    assert cem.main(["--readme", str(p)]) == 0


def test_official_quotes_checked(tmp_path):
    p = _readme(tmp_path, '| "aynı sonuçları verebilir" … "yok böyle" | ok | `480` | [s](src.json) |')
    page = tmp_path / "page.md"
    page.write_text("> tekrar çalıştırılabilir ve aynı\n> sonuçları verebilir olması gerekir.\n", encoding="utf-8")
    assert cem.main(["--readme", str(p), "--official", str(page)]) == 1
    p2 = _readme(tmp_path, '| "aynı sonuçları verebilir" | ok | `480` | [s](src.json) |')
    assert cem.main(["--readme", str(p2), "--official", str(page)]) == 0


def test_real_readme_quotes_match_archived_official_page():
    page = ROOT / "docs" / "kaynaklar" / "degerlendirme_sayfasi_2026-12-15.md"
    assert cem.main(["--readme", str(ROOT / "README.md"), "--official", str(page)]) == 0


def _readme5(tmp_path: Path, row: str) -> Path:
    (tmp_path / "src.json").write_text('{"n": 480}', encoding="utf-8")
    (tmp_path / "LIM.md").write_text("narrative: 0.777 and 12\n", encoding="utf-8")
    text = (f"{cem.SECTION}\n\n| Ölçüt | Kanıt | Sayı | Kaynak | Sınır |\n|---|---|---|---|---|\n{row}\n")
    p = tmp_path / "README.md"
    p.write_text(text, encoding="utf-8")
    return p


def test_number_only_in_limit_column_file_fails(tmp_path, capsys):
    # LIM.md is linked in the Sınır column; it is narrative, not a source, so 0.777 is unbacked
    p = _readme5(tmp_path, '| "q" | ok | `480`, `0.777` | [s](src.json) | yok ([md. 1](LIM.md)) |')
    assert cem.main(["--readme", str(p)]) == 1
    assert "0.777" in capsys.readouterr().out


def test_row_without_source_column_link_fails(tmp_path):
    p = _readme5(tmp_path, '| "q" | ok | `480` | (yok) | [md. 1](src.json) |')
    assert cem.main(["--readme", str(p)]) == 1


def test_identifier_digits_are_not_numbers():
    toks = cem.NUMBER.findall("O1 kartı, p99 ve p50, SHA256, ICM-20948, 0rce, 2026-12-14; `480` ve %2,4 ile 8 Hz")
    assert toks == ["2026", "480", "2,4", "8"]  # a date keeps only its year as a checked number


def test_gz_source_is_read_decompressed(tmp_path):
    import gzip
    (tmp_path / "log.jsonl.gz").write_bytes(gzip.compress(b'{"invalid": 609}\n'))
    p = _readme5(tmp_path, '| "q" | ok | `609` | [g](log.jsonl.gz) | - |')
    assert cem.main(["--readme", str(p)]) == 0
