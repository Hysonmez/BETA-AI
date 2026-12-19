#!/usr/bin/env bash
# Official evaluation entry (called by olcum/calistir.py under `unshare --net`).
# Inputs from the runner: TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI. Exit codes: docs/mimari.md.
set -euo pipefail
: "${TAKIM_DIZINI:?}" "${TEST_SETI:?}" "${CIKTI_DIZINI:?}"
echo "[degerlendir] python=$(command -v python3) $(python3 -V 2>&1)"
echo "[degerlendir] takim=$TAKIM_DIZINI test=$TEST_SETI cikti=$CIKTI_DIZINI"
export PYTHONPATH="$TAKIM_DIZINI/src${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m devregoz.evaluate \
  --test-seti "$TEST_SETI" \
  --manifest "$TAKIM_DIZINI/model/manifest.json" \
  --sonuc "$CIKTI_DIZINI/sonuc.json" \
  --mod tidl
