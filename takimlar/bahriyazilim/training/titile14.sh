#!/bin/bash
set -eu
mkdir -p run
d=$(mktemp -d "$PWD/run/compiletiles14.XXXXXX")
cp model/tile14.onnx run/caltile14.npy training/titile14.py "$d/"
cp run/probetile14.npy "$d/probe-validation.npy"
echo "$d"
for b in 16 8; do
    test ! -e "model/tile14-tidl$b"
    docker run --rm --network none --platform linux/amd64 -v "$d:/work" bahrirota-tidl:11.0 bash -ec "python3 titile14.py $b compile && python3 titile14.py $b compare" > "$d/compiler$b.log" 2>&1 || { tail -20 "$d/compiler$b.log";exit 1; }
    tail -4 "$d/compiler$b.log"
    mkdir "model/tile14-tidl$b"
    cp "$d/tile14-tidl$b/"*.bin "$d/tile14-tidl$b/"*.txt "model/tile14-tidl$b/"
done
