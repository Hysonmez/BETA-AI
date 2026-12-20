#!/usr/bin/env bash
set -euo pipefail

team=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
make -C "$team" camera
export PYTHONPATH="$team/src${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m youthx.gui "$@"
