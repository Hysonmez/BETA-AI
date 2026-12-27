#!/usr/bin/env bash
# Windows PC -> WSL2 Ubuntu 22.04 (x86_64, Python 3.10) TI TIDL SDK 11.0 Kurulum Betigi
# Kullanim: bash training/setup_wsl_tidl.sh
set -euo pipefail

echo "=== 1/4: Sistem paketleri kontrol ediliyor ==="
sudo apt-get update
sudo apt-get install -y git curl wget build-essential python3.10 python3.10-venv python3-pip libgl1 libglib2.0-0 graphviz

WORKDIR="$HOME/tidl_ws"
mkdir -p "$WORKDIR"
cd "$WORKDIR"

echo "=== 2/4: TI edgeai-tidl-tools (rel_11_00 / 11_00_06_00) indiriliyor ==="
if [ ! -d "$WORKDIR/edgeai-tidl-tools" ]; then
  git clone -b 11_00_06_00 --depth 1 https://github.com/TexasInstruments/edgeai-tidl-tools.git
fi

cd "$WORKDIR/edgeai-tidl-tools"

echo "=== 3/4: Python 3.10 sanal ortami ve SOC=am67a (KUCUK HARF!) kurulumu ==="
python3.10 -m venv "$WORKDIR/venv_tidl"
# shellcheck disable=SC1091
source "$WORKDIR/venv_tidl/bin/activate"
pip install --upgrade pip wheel setuptools

# KRITIK: setup.sh buyuk/kucuk harf duyarlidir -> kucuk harf am67a kullan!
export SOC=am67a
source ./setup.sh

echo "=== 4/4: Kurulum dogrulaniyor ==="
python3 -c "import onnxruntime as ort; print('Providers:', ort.get_available_providers()); assert 'TIDLCompilationProvider' in ort.get_available_providers()"

echo ""
echo "BASARILI! Yeni terminalde derleme yapmadan once su 3 satiri calistir:"
echo "  source $WORKDIR/venv_tidl/bin/activate"
echo "  export SOC=am67a"
echo "  export TIDL_TOOLS_PATH=$WORKDIR/edgeai-tidl-tools/tidl_tools"
