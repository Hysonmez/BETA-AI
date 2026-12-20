#!/usr/bin/env bash
# Yedek aday B: aday A (11_00_00_00, saf 8-bit, kod cozme ARM'da) + C2PSA dikkat zinciri ARM'da.
# docker run --rm --shm-size=2g -v <tidl-derleme>:/is -v <o1-aktarim>:/is/o1-aktarim:ro ... bash /emu/derle_b.sh
set -uo pipefail
REL=11_00_00_00
URL=https://software-dl.ti.com/jacinto7/esd/tidl-tools/$REL
IS=/is
AD=artifacts_v19_8bit_t110000_dikkatarm
LOG=$IS/cikti/derleme_6_${AD}.log
exec > >(tee -a "$LOG") 2>&1
date -Iseconds
pip3 install -q --force-reinstall --no-deps $URL/OSRT_TOOLS/X86_64_LINUX/UBUNTU_22_04/onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl 2>&1 | grep -v "Running pip as the 'root'"
export TIDL_TOOLS_PATH=$IS/tools_$REL/tidl_tools
export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH
export PYTHONDONTWRITEBYTECODE=1
cat $TIDL_TOOLS_PATH/version.txt
M=$IS/model_tidl/v19_best_sekilli.onnx
sha256sum $M
EK=$(python3 $IS/ret_listesi.py $M 8bit | python3 -c '
import json, sys
ek = json.load(sys.stdin)
dikkat = ["/model.10/m/m.0/attn/" + x for x in (
    "Reshape", "Split", "Reshape_2", "pe/conv/Conv", "Transpose", "MatMul", "Mul",
    "Softmax", "Transpose_1", "MatMul_1", "Reshape_1", "Add")]
ek["deny_list:layer_name"] = ek["deny_list:layer_name"] + "," + ",".join(dikkat)
print(json.dumps(ek))')
echo "ek=$EK"
rm -rf $IS/cikti/$AD
timeout 2400 python3 $IS/derle_v19.py --model $M --artifacts $IS/cikti/$AD --ek "$EK"
echo "cikis=$?"
find $IS/cikti/$AD -maxdepth 1 -type f -printf "%s %p\n" | sort -k2
date -Iseconds
