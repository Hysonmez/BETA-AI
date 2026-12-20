#!/bin/bash
set -eu
mkdir -p run
d=$(mktemp -d "$PWD/run/compileborder14.XXXXXX")
cp model/border14.onnx run/calborder14.npy training/tiborder14.py "$d/"
cp run/probeborder14.npy "$d/probe-validation.npy"
echo "$d"
for b in 16 8; do
    test ! -e "model/border14-tidl$b"
    docker run --rm --network none --platform linux/amd64 -v "$d:/work" bahrirota-tidl:11.0 bash -ec "python3 tiborder14.py $b compile && python3 tiborder14.py $b compare" > "$d/compiler$b.log" 2>&1 || { tail -20 "$d/compiler$b.log";exit 1; }
    tail -4 "$d/compiler$b.log"
    mkdir "model/border14-tidl$b"
    cp "$d/border14-tidl$b/"*.bin "$d/border14-tidl$b/"*.txt "model/border14-tidl$b/"
done
