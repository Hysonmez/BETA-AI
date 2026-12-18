#!/usr/bin/env bash
# İsteğe bağlı kurulum betiği.
# T3-GEM-O1 üzerinde TIDLCompilationProvider mevcutsa ve önceden derlenmiş
# model/tidl_artifacts/ yoksa, kalibrasyon yamalarını (test-seti dışı) kullanarak
# ONNX modelini TIDL 16-bit hızlandırıcısı için otomatik derler.
set -euo pipefail

MODEL_ONNX="model/student_geoloc.onnx"
ARTIFACTS_DIR="model/tidl_artifacts"
KALIBRASYON_DIR="model/kalibrasyon"

if [ ! -f "$MODEL_ONNX" ]; then
    echo "HATA: $MODEL_ONNX bulunamadı." >&2
    exit 1
fi

# Eğer derlenmiş TIDL artefaktları zaten mevcutsa yeniden derleme yapma
if [ -d "$ARTIFACTS_DIR" ] && [ -n "$(ls -A "$ARTIFACTS_DIR" 2>/dev/null)" ]; then
    echo "Hazır TIDL artefaktları bulundu: $ARTIFACTS_DIR"
    exit 0
fi

# TIDLCompilationProvider yalnızca x86_64 konak ortamında (edgeai-tidl-tools) çalışır
if [ "$(uname -m)" = "x86_64" ] && python3 -c "import onnxruntime as ort; assert 'TIDLCompilationProvider' in ort.get_available_providers()" 2>/dev/null; then
    echo "TIDLCompilationProvider algılandı; 16-bit TIDL derlemesi başlatılıyor..."
    python3 training/tidl_derle.py \
        --onnx "$MODEL_ONNX" \
        --kalibrasyon-dizini "$KALIBRASYON_DIR" \
        --artefakt-dizini "$ARTIFACTS_DIR" \
        --tensor-bits 16 \
        --kalibrasyon-kare 12
else
    echo "TIDLCompilationProvider bulunamadı; değerlendirme mevcut sağlayıcı ile (TIDL artefaktı varsa TIDLExecutionProvider, yoksa CPU) çalışacaktır."
fi
