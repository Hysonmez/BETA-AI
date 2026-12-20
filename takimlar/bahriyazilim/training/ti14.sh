#!/bin/bash
set -eu
mkdir -p run
d=$(mktemp -d "$PWD/run/compile14.XXXXXX")
cp model/wave14.onnx run/cal14.npy training/ti14.py "$d/"
cp run/probe14.npy "$d/probe-validation.npy"
echo "$d"
for b in 16 8; do
    test ! -e "model/wave14-tidl$b"
    docker run --rm --network none --platform linux/amd64 -v "$d:/work" bahrirota-tidl:11.0 bash -ec "python3 ti14.py $b compile && python3 ti14.py $b compare" > "$d/compiler$b.log" 2>&1 || { tail -20 "$d/compiler$b.log";exit 1; }
    tail -4 "$d/compiler$b.log"
    mkdir "model/wave14-tidl$b"
    cp "$d/wave14-tidl$b/"*.bin "$d/wave14-tidl$b/"*.txt "model/wave14-tidl$b/"
done
