#!/usr/bin/env bash
set -euo pipefail

cd "${TAKIM_DIZINI:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
python3 src/ortam.py
