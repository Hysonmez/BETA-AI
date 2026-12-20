#!/usr/bin/env bash
# KulakNöbet evaluation script, run by olcum/calistir.py (offline, as root, team venv active).
# All logic is in src/degerlendir.py, which ALWAYS writes $CIKTI_DIZINI/sonuc.json (even on errors).
# No `set -e`: a failing step must not stop the Python side from writing sonuc.json.
set -uo pipefail
cd "${TAKIM_DIZINI:-$(dirname "$0")}"
python3 src/degerlendir.py --test-seti "${TEST_SETI:-test-seti}" --cikti "${CIKTI_DIZINI:-cikti}"
