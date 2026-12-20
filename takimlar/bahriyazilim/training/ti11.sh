#!/bin/bash
set -eu
: "${PYTHON:=python3}"
mkdir -p run
d=$(mktemp -d "$PWD/run/compile11.XXXXXX")
echo "$d"
cp training/ti11.py model/quality11.onnx run/cal11.npy "$d/"
"$PYTHON" -B - "$d" "$@" <<'PY'
import numpy as np,sys
from training.score11 import tensors
from pathlib import Path
for group in sys.argv[2:]:
    np.save(Path(sys.argv[1])/f'probe-{group}.npy',tensors(group))
PY
for b in 8 16; do
  if ! docker run --rm --network none --platform linux/amd64 -v "$d:/work" bahrirota-tidl:11.0 bash -ec "python3 ti11.py $b compile && python3 ti11.py $b compare" > "$d/compiler$b.log" 2>&1; then
    tail -15 "$d/compiler$b.log"
    exit 1
  fi
  grep -Ei 'Emulator |Offloaded Nodes|Providers' "$d/compiler$b.log" | tail -6
  mkdir -p "model/quality-tidl$b"
  cp -R "$d/quality-tidl$b/." "model/quality-tidl$b/"
  cp "$d"/sim"$b"-*.npy run/
done
