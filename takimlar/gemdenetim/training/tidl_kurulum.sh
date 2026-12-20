#!/usr/bin/env bash
# WSL2 / Ubuntu 22.04 (x86) üzerinde TIDL derleme ortamı — T3-GEM-O1 (AM67A), t3-gem-o1-edgeai 11.0.
# Bir kez çalıştırılır:   bash training/tidl_kurulum.sh [etiket]
# Sonra her yeni terminalde:   source ~/tidl-ortam.sh
#
# TI'ın setup.sh betiği torch, timm, gluoncv, TVM, ARM GCC ve C7x derleyicisi gibi birkaç GB'lık
# paketler indirir; ONNX modelini TIDL ile derlemek için bunların hiçbiri gerekmez. Bu betik
# setup.sh'in yalnızca gerekli adımlarını uygular: onnxruntime_tidl tekerleği + AM67A tidl_tools.
#
# [Doğrula] Etiket kartın SDK'sıyla aynı olmalı. Kartta kontrol:  dpkg -l | grep -E "tidl|onnxruntime|edgeai"
# T3-GEM-O1 (t3-gem-o1-edgeai 11.0 / arm-tidl-j722s 11.0.0-2) C7x firmware'i netVersion 0x20250429
# bekler → 11_00_06_00 kullanın. 11_00_08_00 (0x20250630) ve master (11.2) kartta reddedilir.
set -euo pipefail

ETIKET="${1:-11_00_06_00}"
KOK="${TIDL_KOK:-$HOME/edgeai-tidl-tools}"
VENV="${TIDL_VENV:-$HOME/tidl-venv}"
SOC_UST=AM67A
TI_URL="https://software-dl.ti.com/jacinto7/esd/tidl-tools/$ETIKET"

eksik=()
for paket in git python3.10 python3.10-venv python3-pip wget; do
    dpkg -s "$paket" >/dev/null 2>&1 || eksik+=("$paket")
done
if [ ${#eksik[@]} -gt 0 ]; then
    sudo apt-get update
    sudo apt-get install -y "${eksik[@]}"
fi

if [ ! -d "$KOK" ]; then
    git clone --branch "$ETIKET" --depth 1 https://github.com/TexasInstruments/edgeai-tidl-tools.git "$KOK"
fi

python3.10 -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
pip install --upgrade pip
# Sürümler TI'ın requirements_pc.txt dosyasından (numpy/protobuf/onnx); onnxruntime'ı ayrıca KURMAYIN.
pip install numpy==1.23.0 protobuf==3.20.3 onnx==1.14.0 pillow==10.4.0 pyyaml
pip install "$TI_URL/OSRT_TOOLS/X86_64_LINUX/UBUNTU_22_04/onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl"

ARAC_DIZINI="$KOK/tools/$SOC_UST"
if [ ! -d "$ARAC_DIZINI/tidl_tools" ]; then
    mkdir -p "$ARAC_DIZINI"
    wget -q --show-progress -O "$ARAC_DIZINI/tidl_tools.tar.gz" "$TI_URL/TIDL_TOOLS/$SOC_UST/tidl_tools.tar.gz"
    tar -xzf "$ARAC_DIZINI/tidl_tools.tar.gz" -C "$ARAC_DIZINI"
    rm "$ARAC_DIZINI/tidl_tools.tar.gz"
fi
( cd "$ARAC_DIZINI/tidl_tools" && { [ -e libvx_tidl_rt.so.1.0 ] || ln -s libvx_tidl_rt.so libvx_tidl_rt.so.1.0; } )

cat > "$HOME/tidl-ortam.sh" <<EOT
source "$VENV/bin/activate"
export SOC=am67a
export TIDL_TOOLS_PATH="$ARAC_DIZINI/tidl_tools"
export LD_LIBRARY_PATH="\$TIDL_TOOLS_PATH:\${LD_LIBRARY_PATH:-}"
EOT
# shellcheck disable=SC1091
source "$HOME/tidl-ortam.sh"
python3 -c 'import onnxruntime as o; print(o.__version__, o.get_available_providers())'
echo "Kurulum tamam. Kullanım: source ~/tidl-ortam.sh"
echo "Çıktıda TIDLCompilationProvider ve TIDLExecutionProvider görünmeli."
