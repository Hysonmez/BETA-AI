#!/usr/bin/env bash
# docker run --rm --shm-size=2g -v <tidl-derleme>:/is -v <o1-aktarim>:/aktarim:ro
#   -v <kutu-test-seti>:/kutu-test-seti:ro -v <kart-paketi>:/paket:ro tidl-derle:11_00_06_00 bash /emu/emu.sh <mod> [artifacts]
# mod: cpu | tidl. Ham ciktilar /is/emulasyon altinda kalir (repo disi).
set -uo pipefail
REL=11_00_00_00
URL=https://software-dl.ti.com/jacinto7/esd/tidl-tools/$REL
MOD=$1
AD=${2:-}
pip3 install -q --force-reinstall --no-deps $URL/OSRT_TOOLS/X86_64_LINUX/UBUNTU_22_04/onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl 2>&1 | grep -v "Running pip as the 'root'"
export TIDL_TOOLS_PATH=/is/tools_$REL/tidl_tools
export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH
export PYTHONDONTWRITEBYTECODE=1
cat $TIDL_TOOLS_PATH/version.txt
python3 -c "import onnxruntime as o, numpy, cv2; print('ort', o.__version__, o.get_available_providers(), 'numpy', numpy.__version__, 'cv2', cv2.__version__)"
date -Iseconds
if [ "$MOD" = cpu ]; then
  E=/is/emulasyon/cpu
  rm -rf $E
  python3 /paket/v19_olc.py --aktarim /aktarim --mod cpu --model /aktarim/model/v19_best.onnx \
    --test-seti /aktarim/test-seti --test-seti /kutu-test-seti --cikti $E
else
  E=/is/emulasyon/$AD
  rm -rf $E && mkdir -p $E
  cp -r /is/cikti/$AD $E/artifacts
  (cd $E/artifacts && find . -maxdepth 1 -type f | sort | xargs sha256sum) > $E/artifacts_sha256.txt
  python3 /paket/v19_olc.py --aktarim /aktarim --mod tidl --model /is/model_tidl/v19_best_sekilli.onnx \
    --artifacts $E/artifacts --test-seti /aktarim/test-seti --test-seti /kutu-test-seti --cikti $E/tidl
fi
echo "cikis=$?"
date -Iseconds
