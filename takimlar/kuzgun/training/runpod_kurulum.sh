#!/usr/bin/env bash
# TIDL derleme ortamı: x86_64 + Ubuntu 22.04 + Python 3.10 (TI'ın cp310 tekerlekleri bunu ister).
# RunPod şablonu: runpod/pytorch:2.1.0-py3.10-cuda11.8.0-devel-ubuntu22.04 (ya da eşdeğeri),
# kalıcı disk /workspace en az 150 GB (STEAD ~92 GB).
#
#   bash training/runpod_kurulum.sh          # bir kez (~10 dk)
#   source /workspace/tidl_ortam.sh          # her yeni terminalde, derlemeden önce
#
# edgeai-tidl-tools etiketi 11_00_06_00 olmalı: kartın C7x yazılımı (PSDK RTOS 11.00.00.06) yalnızca bu
# etiketle derlenen modelleri çalıştırır; 11_00_08_00 ile derlenen model kartta "Network version" hatası verir.
set -euo pipefail

IS=${IS:-/workspace}
TIDL_ETIKET=11_00_06_00

python3 - <<'EOF'
import platform, sys
assert platform.machine() == "x86_64", f"x86_64 gerekli, bu makine {platform.machine()}"
assert sys.version_info[:2] == (3, 10), f"Python 3.10 gerekli, bu {sys.version.split()[0]}"
EOF
grep -q 'VERSION_ID="22.04"' /etc/os-release || { echo "Ubuntu 22.04 gerekli"; exit 1; }

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git wget graphviz python3-venv >/dev/null

cd "$IS"
if [ ! -d edgeai-tidl-tools ]; then
    git clone --depth 1 --branch "$TIDL_ETIKET" https://github.com/TexasInstruments/edgeai-tidl-tools.git
fi
git -C edgeai-tidl-tools describe --tags --exact-match 2>/dev/null | grep -qx "$TIDL_ETIKET" \
    || echo "UYARI: edgeai-tidl-tools etiketi $TIDL_ETIKET değil"

# TIDL araçları eğitim ortamından ayrı bir sanal ortamda (numpy/onnx sürümleri TI'ın istediği gibi)
if [ ! -d "$IS/tidl-venv" ]; then
    python3 -m venv "$IS/tidl-venv"
fi
# shellcheck disable=SC1091
source "$IS/tidl-venv/bin/activate"
pip install -q --upgrade pip
pip install -q numpy==1.23.5 onnx==1.14.0 protobuf==3.20.3 pyyaml

cd "$IS/edgeai-tidl-tools"
export SOC=am67a
unset TIDL_TOOLS_PATH
set +eu   # TI'ın setup.sh betiği tanımsız değişken kullanıyor
# shellcheck disable=SC1091
source ./setup.sh --skip_cpp_deps --skip_arm_gcc_download --skip_model_optimizer --skip_x86_python_install
set -eu

cat > "$IS/tidl_ortam.sh" <<EOF
# KUZGUN-SİSMO TIDL derleme ortamı (training/runpod_kurulum.sh üretti)
export SOC=am67a
export TIDL_TOOLS_PATH=$IS/edgeai-tidl-tools/tools/AM67A/tidl_tools
export LD_LIBRARY_PATH=\$TIDL_TOOLS_PATH:\${LD_LIBRARY_PATH:-}
source $IS/tidl-venv/bin/activate
EOF

# shellcheck disable=SC1091
source "$IS/tidl_ortam.sh"
python3 -c "import onnxruntime as ort; p = ort.get_available_providers(); print('ORT', ort.__version__, p); \
assert 'TIDLCompilationProvider' in p, 'TIDLCompilationProvider yok'"
ls "$TIDL_TOOLS_PATH" | head -20
echo "TAMAM: TIDL $TIDL_ETIKET kuruldu. Derlemeden önce: source $IS/tidl_ortam.sh"
