#!/usr/bin/env bash
set -euo pipefail

TIDL_KOKU="${TIDL_KOKU:?edgeai-tidl-tools (etiket 11_00_06_00) klasörünü TIDL_KOKU ile verin}"
KALIBRASYON="${KALIBRASYON:?dedektör kalibrasyon görüntüleri klasörünü KALIBRASYON ile verin}"
OCR_VERISI="${OCR_VERISI:?karakter etiketli plaka kırpımı kümesini OCR_VERISI ile verin}"
TAKIM="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

cd "$TIDL_KOKU"
export SOC=am67a
source ./setup_env.sh "$SOC" >/dev/null
cd "$TAKIM"

python3 training/tidl/tidlPrep.py model/kaynak/tespit/plaka_relu_yolov8n.onnx model/tespit --height 288 --width 512 --uint8 --images "$KALIBRASYON"
python3 training/tidl/tidlCompile.py model/tespit "$KALIBRASYON" --bits 8 --frames 30 --iterations 15 --compile-only
python3 training/tidl/tidlCompile.py model/tespit "$KALIBRASYON" --verify-only

python3 training/tidl/tidlOcrPrep.py model/okuma
python3 training/tidl/tidlOcrCompile.py model/okuma --dataset "$OCR_VERISI" --bits 16 --frames 50 --iterations 1 --accuracy 0 --c7x-fw 11_00_00_00 --ort-opt all --compile-only
python3 training/tidl/tidlOcrCompile.py model/okuma --dataset "$OCR_VERISI" --verify-only --limit 20

python3 src/ortam.py --yaz
