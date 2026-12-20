#!/usr/bin/env bash
# Yedek TIDL derlemesini model/ altına koyar: training/tidl/surum_sec.sh 11_00_08_00
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
s="${1:?kullanım: surum_sec.sh <sürüm>}"
d="${GAGAHERTZ_TIDL:-$HOME/.cache/gagahertz/tidl}/artifact/$s"
[[ -f "$d/ogrenci-tidl.tar" ]] || { echo "Derleme yok: $d (önce yedek_derle.sh $s)" >&2; exit 1; }
cmp -s "$d/ogrenci.onnx" model/ogrenci.onnx || { echo "Yedek başka bir ogrenci.onnx'ten; önce yedek_derle.sh $s" >&2; exit 1; }
cp "$d/ogrenci-tidl.tar" model/ogrenci-tidl.tar
bash kurulum.sh
echo "Seçilen TIDL sürümü: $s (README ve model/README.md'deki sürümü de güncelleyin)"
