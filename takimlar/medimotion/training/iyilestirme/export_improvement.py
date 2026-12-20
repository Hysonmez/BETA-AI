"""Export a candidate with matching ONNX and TIDL postprocessing settings."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import onnx

repo = Path('/tmp/medimotion-edgeai-yolox')
work = Path('/tmp/medimotion-work')
exp = work / 'checkout/takimlar/medimotion/training/yolox_kasis_exp.py'
baseline = '--baseline' in sys.argv
checkpoint = (work / 'training-source/export-paket/best_ckpt.pth' if baseline else
              Path('/tmp/medimotion-training-output/medimotion_kasis_v2/best_ckpt.pth'))
out = Path('/tmp/medimotion-baseline-reference' if baseline else '/tmp/medimotion-candidate')
out.mkdir(exist_ok=True)
shutil.copy2(checkpoint, out / 'best_ckpt.pth')
checkpoint = out / 'best_ckpt.pth'
model = out / 'medimotion_yolox_nano_lite.onnx'
code = (repo / 'tools/export_onnx.py').read_text()
sample = next(Path('/tmp/medimotion-data/improved-coco/train2017').glob('*.jpg'))
code = code.replace('cv2.imread("../edgeai-yolox/assets/dog.jpg")', f'cv2.imread({str(sample)!r})')
code = code.replace('import torch\n', 'import torch\ntorch.set_num_threads(1)\n')
old = 'PostprocessExport(conf_thre=0.25, nms_thre=0.45, num_classes=exp.num_classes)'
if code.count(old) != 1:
    raise RuntimeError('Upstream exporter changed; inspect postprocessing')
code = code.replace(old, 'PostprocessExport(conf_thre=0.01, nms_thre=0.65, num_classes=exp.num_classes)')
code = code.replace('torch.onnx._export(', 'torch.onnx.export(')
code = code.replace('opset_version=args.opset,', 'opset_version=args.opset, dynamo=False,')
code = code.replace('@logger.catch\n', '@logger.catch(reraise=True)\n')
script = repo / 'medimotion_export_onnx.py'
script.write_text(code)
env = os.environ.copy()
env.update(PYTHONPATH=str(repo), MM_DATA='/tmp/medimotion-data/improved-coco',
           MM_OUTPUT='/tmp/medimotion-training-output',
           OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
           PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python')
subprocess.run([sys.executable, str(script), '-f', str(exp), '-c', str(checkpoint),
                '--output-name', str(model), '--export-det'], cwd=repo, env=env, check=True)
onnx.checker.check_model(str(model))
shutil.copy2(exp, out / exp.name)
# Stratify calibration by class using only the current training partition.
dataset = Path(env['MM_DATA'])
ann = json.loads((dataset / 'annotations/instances_train2017.json').read_text())
images = {im['id']: im for im in ann['images']}
chosen = set()
for cat, count in ((0, 14), (1, 14), (2, 12)):
    ids = sorted({a['image_id'] for a in ann['annotations'] if a['category_id'] == cat})
    import random
    random.Random(42 + cat).shuffle(ids)
    chosen.update(ids[:count])
cal = out / 'kalibrasyon'
cal.mkdir(exist_ok=True)
for image_id in sorted(chosen):
    src = dataset / 'train2017' / images[image_id]['file_name']
    shutil.copy2(src, cal / src.name)
print('Exported', model, 'training calibration frames', len(chosen), flush=True)
