#!/bin/sh
# Run in the team folder. All generated work lives inside a fresh output directory.
set -eu
: "${PYTHON:=python3}"
: "${TI_IMAGE:=bahrirota-tidl:11.0}"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [ "$#" -ne 1 ] || [ -e "$1" ]; then
    echo 'Specify one new output directory'
    exit 2
fi
docs=docs/v16/ti
tool="$docs/arsiv"
"$PYTHON" -B "$docs/build_ti16.py" "$1"
root=$(cd "$1" && pwd -P)
"$PYTHON" -B "$tool/cal_ti16.py" "$root" --prepare
docker run --rm --network none --platform linux/amd64 -v "$root/accuracy:/work" -w /work "$TI_IMAGE" sh -ec '
for name in original1 original2 original4 extreme1 extreme2 extreme4; do
    timeout -k 3 120 python3 -B compile_ti16.py "$name" 16 --accuracy 9 > "$name/compile.log" 2>&1
    timeout -k 3 120 python3 -B cal_ti16.py . --execute "$name" > "$name/test.log" 2>&1
done
'
"$PYTHON" -B "$tool/cal_ti16.py" "$root/accuracy" --select "$root/kalibrasyon.csv"
if [ "$(sed -n '2p' "$root/kalibrasyon.csv" | cut -d, -f1)" != original2 ]; then
    echo 'Selection changed, inspect the calibration results before comparing.'
    exit 1
fi
"$PYTHON" -B "$tool/build_archive_ti16.py" "$root" --csvfile "$root/kalibrasyon.csv"
mkdir -p "$root/archive/range4/a1/tidl16"
cp "$root/accuracy/original4/model.onnx" "$root/archive/range4/a1/"
cp "$root/accuracy/original4/tidl16/"*.bin "$root/accuracy/original4/tidl16/"*.txt "$root/archive/range4/a1/tidl16/"
cp "$tool/sequential_ti16.py" "$root/archive/"
docker run --rm --network none --platform linux/amd64 -v "$root/archive:/work" -w /work "$TI_IMAGE" sh -ec '
for b in 16 32 96; do
    timeout -k 3 240 python3 -B compile_ti16.py "a$b" 16 --accuracy 9 > "a$b/compile16.log" 2>&1
done
for b in 1 16 32 96; do
    timeout -k 3 300 python3 -B archive_ti16.py --engine tidl16 --b "$b" --host --out emu > "a$b/emu16.log" 2>&1
done
timeout -k 3 180 python3 -B archive_ti16.py --engine tidl16 --b 1 --host --work range4 --out emu4 > range4/a1/emu16.log 2>&1
'
"$PYTHON" -B "$tool/package_ti16.py" "$root/archive" "$root/ti16-archive.tgz"
