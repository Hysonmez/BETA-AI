#!/usr/bin/env bash
# edgeai-modelmaker derleme çıktısını (ya da TI model zoo hazır derlenmiş paketini) model/ klasörüne açar.
# Kullanım: bash training/paketle.sh <derlenmis_paket.tar.gz | derleme_klasoru>
# Paket içeriği: *.onnx, artifacts/ (TIDL), param.yaml. src/tespit.py bunları model/ altında arar.
set -euo pipefail
KAYNAK="${1:?derlenmiş paket (.tar.gz) ya da klasör verin}"
HEDEF="$(cd "$(dirname "$0")/.." && pwd)/model"
rm -rf "$HEDEF"/yolox "$HEDEF"/paket
mkdir -p "$HEDEF/paket"
if [[ -f "$KAYNAK" ]]; then
    tar -xzf "$KAYNAK" -C "$HEDEF/paket"
else
    cp -r "$KAYNAK"/. "$HEDEF/paket/"
fi
echo "ONNX:      $(find "$HEDEF/paket" -name '*.onnx' -not -path '*/artifacts/*' | head -1)"
echo "artifacts: $(find "$HEDEF/paket" -type d -name artifacts | head -1)"
du -sh "$HEDEF/paket"
find "$HEDEF/paket" -type f -size +45M -exec echo "UYARI: 45 MB üstü dosya (GitHub için indir.txt gerekir): {}" \;
