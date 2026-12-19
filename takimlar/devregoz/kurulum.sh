#!/usr/bin/env bash
# Setup step (olcum/calistir.py runs it with internet, before the offline evaluation).
# Verifies the manifest and every model file against model/SHA256SUMS; nothing is downloaded here
# because the model is stored in the repository.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python3 -m devregoz.verify --manifest model/manifest.json
