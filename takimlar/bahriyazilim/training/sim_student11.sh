#!/bin/bash
set -eu
: "${PYTHON:=python3}"
d=$(mktemp -d "$PWD/run/simulation-student.XXXXXX")
echo "$d"
mkdir "$d/model"
cp -R src "$d/"
cp training/sim_student11.py "$d/"
cp model/{student09.onnx,choice09.json} "$d/model/"
"$PYTHON" -B - "$d" <<'PY'
import numpy as np,sys
from pathlib import Path
from src.evaluate10 import COUNTS, UNSEEN, ROOT, load, segment
base=ROOT/'test-seti'
streams=[load(base,k) for k in COUNTS]+[segment(base,k) for k in UNSEEN]
np.save(Path(sys.argv[1])/'history.npy',np.concatenate([s[2] for s in streams]))
PY
for b in 16 8; do
  mkdir "$d/model/student-tidl$b"
  cp model/student-tidl"$b"/*.bin model/student-tidl"$b"/*.txt "$d/model/student-tidl$b/"
  if ! docker run --rm --network none --platform linux/amd64 -v "$d:/work" bahrirota-tidl:11.0 python3 -B sim_student11.py "tidl$b" > "$d/simulation$b.log" 2>&1; then
    tail -15 "$d/simulation$b.log"
    exit 1
  fi
  grep -Ei 'verified|Offloaded Nodes' "$d/simulation$b.log" | tail -5
  cp "$d/emulated-tidl$b.json" run/
done
