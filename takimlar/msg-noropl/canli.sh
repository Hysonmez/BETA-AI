#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS
source src/env.sh
exec python3 -Bu noropl.py --canli
