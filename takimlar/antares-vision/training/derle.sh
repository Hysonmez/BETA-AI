#!/usr/bin/env bash
# TIDL derleme (x86 Ubuntu 22.04; edgeai-tidl-tools 11_00_06_00 kurulu, env.sh ile ortam hazir).
# Kullanim:  TIDL_KUR=/yol/tidl bash derle.sh model.onnx kalibrasyon_klasoru cikis_klasoru
#   TIDL_KUR : icinde env.sh, tidl_tools ve osrt_deps olan edgeai-tidl-tools kurulumu
#   kalibrasyon_klasoru: 640x640 .jpg/.png (BGR 0-255 olarak okunur, normalizasyon yok)
# Ayarlar derle.py icinde: 8 bit, c7x_firmware_version 11_00_00_00, 5 iterasyon, add_data_convert_ops 3.
set -uo pipefail
MODEL=$(realpath "$1"); KAL=$(realpath "$2"); CIKIS=$(realpath -m "$3")
: "${TIDL_KUR:?TIDL_KUR ayarla}"
BETIK=$(cd "$(dirname "$0")" && pwd)
IS=$(mktemp -d)   # her derleme kendi tidl_tools kopyasiyla calissin
cp -a "$TIDL_KUR/tidl_tools" "$IS/tidl_tools"
python3 -c "import onnx;from onnx import shape_inference as s;onnx.save(s.infer_shapes(onnx.load('$MODEL')),'$IS/model.onnx')"
source "$TIDL_KUR/env.sh"
export TIDL_TOOLS_PATH=$IS/tidl_tools
export LD_LIBRARY_PATH=$IS/tidl_tools:$TIDL_KUR/osrt_deps:$TIDL_KUR/osrt_deps/onnx_1.15.0_x86_u22
python -u "$BETIK/derle.py" "$IS/model.onnx" "$KAL" "$CIKIS" 2>&1 | tee "$CIKIS.log"
cp "$IS/model.onnx" "$CIKIS/" 2>/dev/null; rm -rf "$IS"
