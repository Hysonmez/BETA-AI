"""The organiser's remote-access board host name must not appear in tracked files of the team folder.

Archived board outputs replace ``ortam.makine`` with ``<kaldirildi>`` (scripts/board_session.sh); the
2026-12-11 archive was redacted the same way afterwards (benchmarks/o1_2026-12-11/README.md, "Gizlilik").
Gzipped logs are checked after decompression.
"""
from __future__ import annotations

import gzip
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# lab board names are "o1", a hyphen and a short number; the package name "t3-gem-o1-edgeai" must not match
HOST = re.compile(rb"(?<![A-Za-z0-9-])o1-\d{1,3}(?![A-Za-z0-9-])", re.IGNORECASE)
SKIP_SUFFIXES = {".onnx", ".bin", ".pdf", ".png", ".jpg", ".npz", ".npy"}


def _tracked() -> list[Path]:
    try:
        out = subprocess.run(["git", "ls-files", "-z", "--", "."], cwd=ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [ROOT / f for f in out.decode().split("\0") if f]


def test_pattern_matches_host_but_not_package_name():
    sample = b'"makine": "' + b"o1" + b"-02" + b'"'  # assembled so this file itself stays clean
    assert HOST.search(sample)
    assert not HOST.search(b"t3-gem-o1-edgeai 11.0-3")
    assert not HOST.search(b"O1 2026-12-11")


def test_no_board_hostname_in_tracked_files():
    hits = []
    for p in _tracked():
        if p.suffix in SKIP_SUFFIXES or not p.is_file():
            continue
        data = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
        if HOST.search(data):
            hits.append(str(p.relative_to(ROOT)))
    assert hits == []


@pytest.mark.parametrize("rel", ["benchmarks/o1_2026-12-11/resmi_calistir/ozet.json",
                                 "benchmarks/o1_2026-12-11/oturum_olcumleri_r2/calistir/ozet.json",
                                 "benchmarks/o1_2026-12-14/resmi_calistir_temiz/ozet.json",
                                 "benchmarks/o1_2026-12-17/resmi_calistir/ozet.json"])
def test_archived_official_run_has_redacted_machine(rel):
    assert json.loads((ROOT / rel).read_text(encoding="utf-8"))["ortam"]["makine"] == "<kaldirildi>"
