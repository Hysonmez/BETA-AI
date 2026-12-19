#!/bin/bash
# Compile an ONNX model to TIDL artifacts (TI AM67A / T3 Gemstone O1).
#
# Usage:
#   scripts/compile_tidl.sh <model.onnx> <outdir> [frames=2] [iterations=1] [calib_dir]
#
# Defaults are the fast probe settings (2 frames, 1 calibration iteration).
# For the final model use: frames=25 iterations=25  (~45 min on a 16-core laptop).
#
# Env overrides:
#   TIDL_TOOLS_ROOT (default: $HOME/edgeai-tidl-tools-11_00_06_00)
#   TIDL_VENV       (default: $HOME/tidl_venv)
#   TENSOR_BITS     (default: 8; use 16 for the higher-precision build, e.g.
#                    TENSOR_BITS=16 scripts/compile_tidl.sh ...)
set -euo pipefail
if [ $# -lt 2 ]; then
  echo "usage: $0 <model.onnx> <outdir> [frames=2] [iterations=1] [calib_dir]" >&2
  exit 2
fi
MODEL_IN="$(readlink -f "$1")"
OUTDIR="$2"
FRAMES="${3:-2}"
ITERS="${4:-1}"
CALIB="${5:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/models/calib_images}"
TOOLS="${TIDL_TOOLS_ROOT:-$HOME/edgeai-tidl-tools-11_00_06_00}"
VENV="${TIDL_VENV:-$HOME/tidl_venv}"
TENSOR_BITS="${TENSOR_BITS:-8}"
case "$TENSOR_BITS" in 8|16) ;; *) echo "TENSOR_BITS must be 8 or 16" >&2; exit 2;; esac
echo "compile: model=$MODEL_IN frames=$FRAMES iters=$ITERS tensor_bits=$TENSOR_BITS"

mkdir -p "$OUTDIR/tidl_artifacts"
ln -sfn "$MODEL_IN" "$OUTDIR/merged_best.onnx"
ln -sfn "$(readlink -f "$CALIB")" "$OUTDIR/calib_images"

cat > "$OUTDIR/compile_probe.py" <<PYEOF
import glob, os, shutil, cv2, numpy as np, onnxruntime as ort

model_path = 'merged_best.onnx'
artifacts_dir = './tidl_artifacts'
shutil.rmtree(artifacts_dir, ignore_errors=True)
os.makedirs(artifacts_dir)

images = sorted(glob.glob('calib_images/*.*'))[:${FRAMES}]
assert len(images) >= 1, 'Missing images in calib_images/'

compile_options = {
    'tidl_tools_path': os.environ['TIDL_TOOLS_PATH'],
    'artifacts_folder': artifacts_dir,
    'tensor_bits': ${TENSOR_BITS},
    'accuracy_level': 1,
    'advanced_options:calibration_frames': len(images),
    'advanced_options:calibration_iterations': ${ITERS},
    'debug_level': 1,
}

sess = ort.InferenceSession(model_path, providers=['TIDLCompilationProvider'], provider_options=[compile_options])
inp = sess.get_inputs()[0]
_, _, ih, iw = inp.shape

for idx, img_path in enumerate(images, 1):
    frame = cv2.imread(img_path)
    if frame is None:
        continue
    h, w = frame.shape[:2]
    scale = min(iw / w, ih / h)
    nw, nh = round(w * scale), round(h * scale)
    left, top = (iw - nw) // 2, (ih - nh) // 2
    canvas = np.full((ih, iw, 3), 114, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = cv2.resize(frame, (nw, nh))
    x = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    sess.run(None, {inp.name: x})
    print(f'Calibrated {idx}/{len(images)}: {img_path}')

print('Compilation complete!')
PYEOF

cd "$OUTDIR"
source "$VENV/bin/activate"
export TIDL_TOOLS_PATH="$TOOLS/tools/AM67A/tidl_tools"
export LD_LIBRARY_PATH="$TIDL_TOOLS_PATH:$TOOLS/tools/osrt_deps:$TOOLS/tools/osrt_deps/opencv_4.2.0_x86_u22/opencv:${LD_LIBRARY_PATH:-}"
exec python3 -u compile_probe.py
