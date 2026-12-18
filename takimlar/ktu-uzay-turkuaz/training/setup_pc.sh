#!/usr/bin/env bash
# PC setup for training and TIDL compilation. Ubuntu 22.04 (WSL2 is fine), Python 3.10, x86_64.
# Creates two separate virtual environments because TI's onnxruntime can clash with torch:
#   ~/gosterogret/venv-train   torch, training, ONNX export
#   ~/gosterogret/venv-tidl    edgeai-tidl-tools 11_00_06_00 (compilation, INT8 emulation)
# Usage: bash training/setup_pc.sh
set -euo pipefail
BASE="${BASE:-$HOME/gosterogret}"
TIDL_TAG="11_00_06_00"      # 11_00_08_00 produced networks the board rejected (plan section 2.2)
mkdir -p "$BASE"
sudo apt-get update
sudo apt-get install -y python3.10-venv python3-pip git wget libgl1 libglib2.0-0

python3 -m venv "$BASE/venv-train"
"$BASE/venv-train/bin/pip" install --upgrade pip
"$BASE/venv-train/bin/pip" install \
    torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
"$BASE/venv-train/bin/pip" install \
    onnx==1.16.2 onnxruntime==1.18.1 numpy==1.26.4 opencv-python-headless==4.10.0.84 \
    scikit-learn==1.5.2 pytest==8.3.3

python3 -m venv "$BASE/venv-tidl"
if [ ! -d "$BASE/edgeai-tidl-tools" ]; then
    git clone https://github.com/TexasInstruments/edgeai-tidl-tools "$BASE/edgeai-tidl-tools"
fi
cd "$BASE/edgeai-tidl-tools"
git checkout "$TIDL_TAG"
# shellcheck disable=SC1091
source "$BASE/venv-tidl/bin/activate"
export SOC=am67a
# TI's own setup.sh is not used: it fails under `set -u`, its model-optimizer step cannot build
# onnx-graphsurgeon (needs numpy at build time), and the rest only prepares C++ examples.
# Compilation from Python needs just TI's onnxruntime wheel and the tidl_tools bundle.
TI_URL="https://software-dl.ti.com/jacinto7/esd/tidl-tools/$TIDL_TAG"
pip install --upgrade pip wheel
pip install "$TI_URL/OSRT_TOOLS/X86_64_LINUX/UBUNTU_22_04/onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl"
TOOLS_DIR="$BASE/edgeai-tidl-tools/tools/AM67A"
if [ ! -f "$TOOLS_DIR/tidl_tools/tidl_model_import.out" ]; then
    rm -rf "$TOOLS_DIR"
    mkdir -p "$TOOLS_DIR"
    wget -O "$TOOLS_DIR/tidl_tools.tar.gz" "$TI_URL/TIDL_TOOLS/AM67A/tidl_tools.tar.gz"
    tar -xzf "$TOOLS_DIR/tidl_tools.tar.gz" -C "$TOOLS_DIR"
    rm "$TOOLS_DIR/tidl_tools.tar.gz"
fi
ln -sf libvx_tidl_rt.so "$TOOLS_DIR/tidl_tools/libvx_tidl_rt.so.1.0"
pip install onnx==1.16.2 opencv-python-headless==4.10.0.84 numpy==1.26.4
cat > "$BASE/tidl_env.sh" <<EOF
# source this before compiling: source $BASE/tidl_env.sh
source $BASE/venv-tidl/bin/activate
export SOC=am67a
export TIDL_TOOLS_PATH=$TOOLS_DIR/tidl_tools
export LD_LIBRARY_PATH="\${LD_LIBRARY_PATH:-}:$TOOLS_DIR/tidl_tools"
EOF
echo
echo "Done. In each new shell before compiling: source $BASE/tidl_env.sh"
