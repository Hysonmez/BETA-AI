#!/bin/bash
set -eu
cd "$(dirname "$0")"
for py in .venv/bin/python3 python3; do
  if "$py" -c 'import numpy, onnxruntime' 2>/dev/null; then
    exec "$py" -B src/server.py --open --ida
  fi
done
echo "Önce README.md içindeki Python kurulum adımlarını uygula."
exit 1
