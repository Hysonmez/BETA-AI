#!/bin/bash
set -eu
for b in 8 16;do
 d=$(mktemp -d "$PWD/run/student-$b.XXXXX")
 echo "$d"
 cp model/student09.onnx "$d/decision08.onnx"; cp training/compilewide08.py "$d"
 cp run/student-cal.npy "$d/calib.npy"
 cp run/student-val.npy "$d/validation.npy"
 if docker run --rm --network none --platform linux/amd64 -v "$d:/work" bahrirota-tidl:11.0 bash -ec "python3 compilewide08.py tidl$b compile $b && python3 compilewide08.py tidl$b compare" > "$d/compiler.log" 2>&1;then
  grep -E 'Emulator windows|Offloaded Nodes' "$d/compiler.log"|tail -2
  mkdir -p model/student-tidl$b
  cp -R "$d/tidl$b/." model/student-tidl$b/
  cp "$d/tidl$b-pred.npy" "run/student$b-pred.npy"
 else tail -8 "$d/compiler.log";exit 1;fi
done
