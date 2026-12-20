#!/usr/bin/env bash
# Ek kurulum: model/ altındaki arşivleri (TIDL derleme klasörleri) açar.
# model/<ad>.tar | <ad>.tar.gz | <ad>.tar.xz -> model/<ad>/ (içinde efficientad_s.onnx, varsa efficientad_s.json ve tidl/).
# Parçalı arşiv (<ad>.tar.xz.00, .01, ...) önce sırayla birleştirilir. tar xz açamazsa Python tarfile (lzma) kullanılır.
set -euo pipefail
cd "$(dirname "$0")/model"
shopt -s nullglob
for ilk in *.tar.xz.00 *.tar.gz.00 *.tar.00; do
  hedef="${ilk%.00}"
  [ -e "$hedef" ] || { cat "$hedef".[0-9][0-9] > "$hedef"; echo "birleştirildi: model/$hedef"; }
done
for arsiv in *.tar *.tar.gz *.tar.xz; do
  ad="${arsiv%.gz}"; ad="${ad%.xz}"; ad="${ad%.tar}"
  rm -rf "$ad"; mkdir -p "$ad"
  tar -xf "$arsiv" -C "$ad" 2>/dev/null || python3 -c 'import sys, tarfile; tarfile.open(sys.argv[1]).extractall(sys.argv[2])' "$arsiv" "$ad"
  echo "açıldı: model/$ad"
done
