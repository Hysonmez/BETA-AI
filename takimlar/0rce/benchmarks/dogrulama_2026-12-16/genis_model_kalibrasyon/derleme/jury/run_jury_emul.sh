#!/usr/bin/env bash
# ADR-0028 jury-model emulation (information only), re-run for provenance with archived command and logs.
# Usage: TIDL_HOST=<ssh-alias> run_jury_emul.sh <team dir> <sets/jury dir> <local out dir>
set -euo pipefail
: "${TIDL_HOST:?}"
TEAM=${1:?}; SETS=${2:?}; OUT=${3:?}
TAG=tiny-aero-tidl:11_00_06_00-93142dc542b6
R=tiny-aero-work/adr28_jury_rerun
mkdir -p "$OUT"
echo "start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee "$OUT/times.txt"
ssh "$TIDL_HOST" "rm -rf $R && mkdir -p $R/models $R/out/jury/artifacts $R/tidl" < /dev/null
scp -q "$TEAM/training/tidl/emulate_compare.py" "$TIDL_HOST:$R/tidl/"
scp -q "$TEAM/model/tinymotionnet.onnx" "$TIDL_HOST:$R/out/jury/model.onnx"
scp -q "$TEAM"/model/tidl/* "$TIDL_HOST:$R/out/jury/artifacts/"
scp -q "$SETS/s1.npy" "$SETS/s2.npy" "$TIDL_HOST:$R/models/"
ssh "$TIDL_HOST" bash -s <<REMOTE
set -euo pipefail
cd ~/$R
docker run --rm --cpus=4 --memory=6g --shm-size=1g --network=none -u \$(id -u):\$(id -g) -e HOME=/work/out -w /work/out \
  -v \$PWD/models:/work/models:ro -v \$PWD/out:/work/out -v \$PWD/tidl:/work/tidl:ro $TAG \
  bash -c "date -u +%Y-%m-%dT%H:%M:%SZ; python3 /work/tidl/emulate_compare.py --out-dir /work/out/jury --inputs-npy /work/models/s1.npy --save-outputs s1 \
        && date -u +%Y-%m-%dT%H:%M:%SZ && python3 /work/tidl/emulate_compare.py --out-dir /work/out/jury --inputs-npy /work/models/s2.npy --save-outputs s2 --report-name emulate_s2_report.json; date -u +%Y-%m-%dT%H:%M:%SZ" \
  2>&1 | tee out/jury.run.log | tail -n 5
REMOTE
scp -q "$TIDL_HOST:$R/out/jury.run.log" "$TIDL_HOST:$R/out/jury/*.json" "$TIDL_HOST:$R/out/jury/*.log" "$TIDL_HOST:$R/out/jury/*.npy" "$OUT/"
ssh "$TIDL_HOST" "rm -rf $R" < /dev/null
echo "end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$OUT/times.txt"
