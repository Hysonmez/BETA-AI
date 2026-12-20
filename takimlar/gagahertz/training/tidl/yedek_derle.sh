#!/usr/bin/env bash
# model/ogrenci.onnx'i birden çok TIDL sürümü için derler (yalnız PC, Docker). model/ DEĞİŞMEZ; çıktı:
#   ~/.cache/gagahertz/tidl/artifact/<sürüm>/{ogrenci.onnx,ogrenci-tidl/,ogrenci-tidl.tar}
# Karta uygun sürümü model/ altına koymak: training/tidl/surum_sec.sh <sürüm>
# Kullanım: training/tidl/yedek_derle.sh [sürüm ...]     (varsayılan 11_00_06_00 11_00_07_00 11_00_08_00)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
kok="${GAGAHERTZ_TIDL:-$HOME/.cache/gagahertz/tidl}/artifact"
veri="${GAGAHERTZ_VERI:-$HOME/.cache/gagahertz/veri}/ogrenci"
[[ $# -gt 0 ]] || set -- 11_00_06_00 11_00_07_00 11_00_08_00
for s in "$@"; do
    echo "== $s"
    docker build -q --build-arg REL="$s" -t "gagahertz-tidl:$s" training/tidl
    mkdir -p "$kok/$s"
    cp model/ogrenci.onnx "$kok/$s/"
    ek=()
    [[ "$s" == 11_00_08_00 ]] && ek=(--c7x-surumu "$s")      # TI: bu sürüm yamalı C7x yazılımıyla kullanılır
    docker run --rm --cpus "${CPU:-6}" -u "$(id -u):$(id -g)" -v "$PWD:/is:ro" -v "$veri:/veri:ro" \
        -v "$kok/$s:/cikti" -w /tmp --shm-size 1g "gagahertz-tidl:$s" python3 /is/training/tidl/derle.py derle \
        --kalibrasyon /veri/kalibrasyon.npy --model-dizini /cikti "${ek[@]}" > "$kok/$s/derleme.log" 2>&1 \
        || { tail -20 "$kok/$s/derleme.log"; exit 1; }
    tail -1 "$kok/$s/derleme.log"
done
