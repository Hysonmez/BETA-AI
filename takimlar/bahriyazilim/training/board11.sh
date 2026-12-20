#!/usr/bin/env bash
# Run from the team folder in an active T3 Edge AI 11.0 environment.
# No installation, network access, or privilege change in this script.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out="run/board11-$(date +%Y%m%d-%H%M%S)"
mkdir -p run
mkdir "$out"
echo "Output $out"
sha256sum -c dosyalar.sha256 > "$out/manifest.log"
if [[ -f engines11.sha256 ]]; then sha256sum -c engines11.sha256 > "$out/ti-manifest.log"; fi
python3 -m unittest discover -s tests > "$out/tests.log" 2>&1
tail -4 "$out/tests.log"
python3 -m training.guard11 > "$out/guard.log"
python3 -m training.audit11 > "$out/audit.log"
cp run/guard11.json run/oof11.json "$out/"
python3 -m training.archive11 prior dev confirm
cp run/archive11-*.json "$out/"
engines=(cpu)
if [[ "${1:-}" != "--cpu-only" ]]; then engines+=(tidl16 tidl8); fi
for engine in "${engines[@]}"; do
    python3 -m training.score11 confirm --engine "$engine" --out "$out" > "$out/quality-$engine.log" 2>&1
    for model in quality student; do
        python3 -m training.bench11 "$model" "$engine" --out "$out" > "$out/$model-$engine-bench.log" 2>&1
    done
done
python3 -m training.compare11 "$out" "${engines[@]}"
