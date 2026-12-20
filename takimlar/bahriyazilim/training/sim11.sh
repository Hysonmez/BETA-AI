#!/bin/bash
# Existing frozen artifacts. No compilation or calibration here.
set -eu
: "${PYTHON:=python3}"
d=$(mktemp -d "$PWD/run/simulation11.XXXXXX")
echo "$d"
cp training/ti11.py model/quality11.onnx "$d/"
"$PYTHON" -B - "$d" "$@" <<'PY'
import numpy as np,sys
from pathlib import Path
from training.score11 import tensors
for group in sys.argv[2:]:
    np.save(Path(sys.argv[1])/f'probe-{group}.npy',tensors(group))
PY
for b in 8 16; do
  mkdir "$d/quality-tidl$b"
  cp model/quality-tidl"$b"/*.bin model/quality-tidl"$b"/*.txt "$d/quality-tidl$b/"
  if ! docker run --rm --network none --platform linux/amd64 -v "$d:/work" bahrirota-tidl:11.0 python3 ti11.py "$b" compare > "$d/simulation$b.log" 2>&1; then
    tail -14 "$d/simulation$b.log"
    exit 1
  fi
  grep -Ei 'Emulator |Offloaded Nodes|Providers' "$d/simulation$b.log" | tail -6
  cp "$d"/sim"$b"-*.npy run/
done
