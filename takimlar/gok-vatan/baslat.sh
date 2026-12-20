#!/usr/bin/env bash
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ORTAM="${PLAKA_ORTAMI:-$HOME/.cache/plakaoku-ortam}"
UYGULAMA=canli
case "${1:-}" in
    canli|goruntu|degerlendir|ek_olcum|ortam) UYGULAMA="$1"; shift ;;
esac

if [ ! -f "$ORTAM/.kuruldu" ]; then
    rm -rf "$ORTAM"
    python3 -m venv --system-site-packages --without-pip "$ORTAM"
    "$ORTAM/bin/python" -m pip install --disable-pip-version-check --no-input -r requirements.txt
    touch "$ORTAM/.kuruldu"
fi

if [ -f /opt/t3-edgeai-env ]; then
    set +u
    source /opt/t3-edgeai-env >/dev/null
    set -u
fi

export PATH="$ORTAM/bin:$PATH"
exec python3 "src/$UYGULAMA.py" "$@"
