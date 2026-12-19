#!/usr/bin/env bash
# Değerlendirme (internetsiz, root). Öğrenci modeli + src/degerlendir.py.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
exec python3 src/degerlendir.py --model model --test-seti "$TEST_SETI" --cikti "$CIKTI_DIZINI"
