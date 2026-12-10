#!/usr/bin/env bash
# Kurulum (internet açık): model/ altındaki TIDL artifact arşivini açar.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
arsiv=model/ogrenci-tidl.tar
if [[ -f "$arsiv" ]]; then
    rm -rf model/ogrenci-tidl
    mkdir -p model/ogrenci-tidl
    tar -xf "$arsiv" -C model/ogrenci-tidl --no-same-owner
    echo "TIDL artifact açıldı: model/ogrenci-tidl"
else
    echo "UYARI: $arsiv yok; değerlendirme yalnız CPU ile yapılabilir." >&2
fi
