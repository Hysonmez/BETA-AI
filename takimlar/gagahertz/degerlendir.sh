#!/usr/bin/env bash
# Değerlendirme (internetsiz, root). Öğrenci modeli + src/degerlendir.py.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ ! -f src/degerlendir.py ]]; then
    echo "Geçiş aşaması: öğrenci modeli ve src/degerlendir.py henüz hazır değil." >&2
    exit 1
fi
exec python3 src/degerlendir.py --model model --test-seti "$TEST_SETI" --cikti "$CIKTI_DIZINI"
