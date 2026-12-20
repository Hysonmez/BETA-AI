"""Run official TI tools with local NumPy/PyTorch compatibility fixes."""
import os
import json
from pathlib import Path
import re
import subprocess
import sys

repo = Path('/tmp/medimotion-edgeai-yolox')
work = Path('/tmp/medimotion-work')
exp = work / 'checkout/takimlar/medimotion/training/yolox_kasis_exp.py'
checkpoint = work / 'training-source/export-paket/best_ckpt.pth'
for path in (repo / 'yolox').rglob('*.py'):
    text = path.read_text()
    patched = re.sub(r'\bnp\.(float|int|bool)\b', lambda m: m[1], text)
    if patched != text:
        path.write_text(patched)
env = os.environ.copy()
env['PYTHONPATH'] = str(repo) + os.pathsep + env.get('PYTHONPATH', '')
env['MM_DATA'] = '/tmp/medimotion-data/improved-coco'
env['MM_OUTPUT'] = '/tmp/medimotion-training-output'
env['OMP_NUM_THREADS'] = '1'
env['MKL_NUM_THREADS'] = '1'
env['OPENBLAS_NUM_THREADS'] = '1'
env['MPLBACKEND'] = 'Agg'
mode = sys.argv[1] if len(sys.argv) > 1 else 'baseline'
if mode in ('train', 'resume'):
    if mode == 'resume':
        checkpoint = Path(env['MM_OUTPUT']) / 'medimotion_kasis_v2/latest_ckpt.pth'
        history = checkpoint.parent / 'development-metrics.jsonl'
        records = [json.loads(line) for line in history.read_text().splitlines()]
        env['MM_BEST_AP'] = str(max(r['COCO_AP'] for r in records[1:]))
        trainer = repo / 'yolox/core/trainer.py'
        code = trainer.read_text().replace('self.best_ap = 0', 'self.best_ap = float(os.environ.get("MM_BEST_AP", "0"))')
        trainer.write_text(code)
    args = ['tools/train.py', '-f', str(exp), '-d', '1', '-b', '64', '--fp16', '-c', str(checkpoint)]
    if mode == 'resume':
        args.append('--resume')
else:
    if mode == 'candidate':
        checkpoint = Path(env['MM_OUTPUT']) / 'medimotion_kasis_v2/best_ckpt.pth'
    args = ['tools/eval.py', '-f', str(exp), '-d', '1', '-b', '16', '--fp16',
            '-c', str(checkpoint), '--conf', '0.001']
launcher = repo / args[0]
code = launcher.read_text().replace('@logger.catch\n', '@logger.catch(reraise=True)\n')
code = code.replace('import torch\n', 'import torch\ntorch.set_num_threads(1)\n')
# The upstream CLI forces an 80-name table for custom COCO datasets.
code = code.replace('evaluator.per_class_mAP = True', 'evaluator.per_class_mAP = False')
patched_launcher = repo / f'medimotion_{Path(args[0]).name}'
patched_launcher.write_text(code)
subprocess.run([sys.executable, str(patched_launcher), *args[1:]], cwd=repo, env=env, check=True)
