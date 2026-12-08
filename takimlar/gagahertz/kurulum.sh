#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
exec python3 src/modeli_hazirla.py --arsiv model/perch-v2-cpu-1.tar.gz --hedef model/perch-v2
