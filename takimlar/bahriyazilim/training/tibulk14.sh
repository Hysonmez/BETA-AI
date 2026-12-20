#!/bin/bash
set -eu
mkdir -p run
d=$(mktemp -d "$PWD/run/compilebulk14.XXXXXX")
cp model/bulk14.onnx run/calbulk14.npy training/tibulk14.py "$d/"
cp run/probebulk14.npy "$d/probe-validation.npy"
echo "$d"
for b in 16 8; do
    test ! -e "model/bulk14-tidl$b"
    docker run --rm --network none --platform linux/amd64 -v "$d:/work" bahrirota-tidl:11.0 bash -ec "python3 tibulk14.py $b compile && python3 tibulk14.py $b compare" > "$d/compiler$b.log" 2>&1 || { tail -20 "$d/compiler$b.log";exit 1; }
    tail -4 "$d/compiler$b.log"
    mkdir "model/bulk14-tidl$b"
    cp "$d/bulk14-tidl$b/"*.bin "$d/bulk14-tidl$b/"*.txt "model/bulk14-tidl$b/"
done
