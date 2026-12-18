#!/bin/bash
set -eu
cd "$(dirname "$0")"
for py in .venv/bin/python3 python3; do
  if "$py" -c 'import numpy, onnxruntime' 2>/dev/null; then
    echo "Kırpılmış panel kareleri ve alarm kayıtları panel-kayitlari altında saklanacak."
    exec "$py" -B src/server.py --open --kaydet panel-kayitlari
  fi
done
echo "Önce README.md içindeki Python kurulum adımlarını uygula."
exit 1
