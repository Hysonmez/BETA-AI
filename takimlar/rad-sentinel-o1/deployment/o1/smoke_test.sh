#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
# Linux ve Git Bash etkin ortamın Python'unu PATH üzerinden seçer.
case "$OSTYPE" in
    msys*|cygwin*) interpreter=python ;;
    *) interpreter=python3 ;;
esac
exec "$interpreter" -B -m runtime health --format jsonl "$@"
