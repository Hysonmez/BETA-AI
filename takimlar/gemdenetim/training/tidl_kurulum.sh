#!/usr/bin/env bash
# WSL2 / Ubuntu 22.04 (x86) üzerinde TI edgeai-tidl-tools kurulumu — T3-GEM-O1 (AM67A), t3-gem-o1-edgeai 11.0.
# Bir kez çalıştırılır:   bash training/tidl_kurulum.sh [etiket]
# Sonra her yeni terminalde:   source ~/tidl-ortam.sh
#
# [Doğrula] Etiket kartın SDK'sıyla aynı olmalı. Kartta kontrol:  dpkg -l | grep -E "tidl|onnxruntime|edgeai"
# master dalı SDK 11.2 içindir, KULLANMAYIN.
set -euo pipefail

ETIKET="${1:-11_00_08_00}"
KOK="${TIDL_KOK:-$HOME/edgeai-tidl-tools}"
VENV="${TIDL_VENV:-$HOME/tidl-venv}"

sudo apt-get update
sudo apt-get install -y git python3.10 python3.10-venv python3-pip libyaml-cpp-dev cmake build-essential wget

if [ ! -d "$KOK" ]; then
    git clone https://github.com/TexasInstruments/edgeai-tidl-tools.git "$KOK"
fi
git -C "$KOK" fetch --tags
git -C "$KOK" checkout "$ETIKET"

python3.10 -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
pip install --upgrade pip

cd "$KOK"
export SOC=am67a
# setup.sh TI'ın onnxruntime (TIDLCompilationProvider) tekerleğini ve tidl_tools'u indirir.
# shellcheck disable=SC1091
source ./setup.sh

# Proje betiklerinin ihtiyaçları (onnxruntime'ı TI sürümünün üzerine YAZMAYIN)
pip install pillow==10.4.0
python3 -c "import onnx" 2>/dev/null || pip install onnx==1.14.0

cat > "$HOME/tidl-ortam.sh" <<EOT
source "$VENV/bin/activate"
export SOC=am67a
export TIDL_TOOLS_PATH="$KOK/tidl_tools"
export LD_LIBRARY_PATH="\$TIDL_TOOLS_PATH:\${LD_LIBRARY_PATH:-}"
EOT
echo "Kurulum tamam. Kullanım: source ~/tidl-ortam.sh && python3 -c 'import onnxruntime as o; print(o.get_available_providers())'"
echo "Çıktıda TIDLCompilationProvider ve TIDLExecutionProvider görünmeli."
