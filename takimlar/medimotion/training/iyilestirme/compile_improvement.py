"""AM67A TIDL compilation; run in the separate TI Python 3.10 environment."""
import os
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import onnx
import onnxruntime as ort

root = Path('/tmp/medimotion-candidate')
out = root / 'compiled'
out.mkdir(exist_ok=False)
artifacts = out / 'artifacts'
artifacts.mkdir()
name = 'medimotion_yolox_nano_lite'
model = out / f'{name}.onnx'
proto = out / f'{name}.prototxt'
onnx.shape_inference.infer_shapes_path(str(root / model.name), str(model))
shutil.copy2(root / proto.name, proto)
images = sorted((root / 'kalibrasyon').glob('*.jpg'))
if len(images) < 30:
    raise ValueError('Expected at least 30 training calibration frames')
frames = []
for path in images:
    im = cv2.imread(str(path))
    frames.append((path, 'letterbox'))
    if im.shape[0] != im.shape[1]:
        frames.append((path, 'stretch'))
options = {
    'tidl_tools_path': os.environ['TIDL_TOOLS_PATH'],
    'artifacts_folder': str(artifacts),
    'platform': 'J7', 'version': '7.2', 'tensor_bits': 8,
    'accuracy_level': 1, 'debug_level': 0,
    'advanced_options:calibration_frames': len(frames),
    'advanced_options:calibration_iterations': 10,
    'object_detection:meta_arch_type': 6,
    'object_detection:meta_layers_names_list': str(proto),
}
session = ort.InferenceSession(str(model),
    providers=['TIDLCompilationProvider', 'CPUExecutionProvider'],
    provider_options=[options, {}])
print('TI session providers:', session.get_providers(), flush=True)
# TI 1.15 can report the compilation session under another provider name.
# Validate generated network artifacts after calibration; runtime execution is
# separately verified from the board's TI benchmark timestamps.
for i, (path, view) in enumerate(frames, 1):
    im = cv2.imread(str(path))
    h, w = im.shape[:2]
    if view == 'letterbox':
        ratio = 416 / max(h, w)
        canvas = np.full((416, 416, 3), 114, np.uint8)
        resized = cv2.resize(im, (int(w * ratio), int(h * ratio)))
        canvas[:resized.shape[0], :resized.shape[1]] = resized
    else:
        canvas = cv2.resize(im, (416, 416))
    tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32)
    session.run(None, {session.get_inputs()[0].name: tensor})
    print('Calibration', i, '/', len(frames), view, flush=True)
del session
if not list(artifacts.glob('*tidl_net.bin')):
    raise RuntimeError('No compiled TIDL network')
(out / 'calibration-manifest.json').write_text(json.dumps(
    {'training_images': len(images), 'views': [{'source': p.name, 'view': v} for p, v in frames]}, indent=2))
print('Compiled artifacts:', [p.name for p in artifacts.iterdir()], flush=True)
