"""Run inside a private Colab GPU session with the prepared YouthX zip."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zipfile import ZipFile

os.environ.update(YOLO_OFFLINE="false", WANDB_MODE="disabled", YOLO_VERBOSE="False",
                  COMET_MODE="DISABLED", YOLO_AUTOINSTALL="false", MPLBACKEND="Agg")


EXCLUDE = ['38c96e2d-ee3d-43f4-b9c4-a796d2b6be1f']


def train(source, expected, epochs):
    import torch
    assert torch.cuda.is_available(), "Select GPU in Colab"
    print('GPU', torch.cuda.get_device_name(), flush=True)
    root = Path.cwd() / ('YouthX-' + time.strftime('%Y%m%d-%H%M%S'))
    data, results = root / 'data', root / 'results'
    results.mkdir(parents=True)
    digest = sha256(source.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError("Checksum mismatch")
    with ZipFile(source) as z:
        z.extractall(data)
    # Exclude the unrelated crescent moon from the training negatives.
    for sid in EXCLUDE:
        for sub, ext in [('images','jpg'), ('labels','txt')]:
            (data / sub / 'train' / f'{sid}.{ext}').unlink()
    cfg = data / 'data.yaml'
    cfg.write_text(f'path: {data}\n' + cfg.read_text())
    report = json.loads((data / 'report.json').read_text())
    report['removed_training_backgrounds'] = EXCLUDE
    report['images']['train']['fabric'] -= len(EXCLUDE)
    print('Verified', digest, report['images'], flush=True)
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics==8.4.244',
                           'onnx>=1.17,<2', 'onnxruntime>=1.20,<2'])
    import ultralytics
    import onnxruntime as ort
    import numpy as np
    from ultralytics import YOLO, settings
    settings.update({k: False for k in ('sync','wandb','comet','clearml','mlflow','hub','neptune','raytune','dvc','tensorboard') if k in settings})
    print('Versions', torch.__version__, ultralytics.__version__, flush=True)

    def progress(trainer):
        if trainer.epoch%5==0: print(f'Epoch {trainer.epoch+1}/{epochs}', {k: round(float(v), 4) for k,v in trainer.metrics.items()
                                                  if 'mAP' in k}, flush=True)
    net = YOLO('yolo11s.pt')
    net.add_callback('on_fit_epoch_end', progress)
    common = dict(data=str(cfg), imgsz=576, batch=16, device=0, workers=2, project=str(root),
                  verbose=False, plots=False)
    net.train(**common, name='fit', epochs=epochs, patience=16, seed=42, cache='ram',
              optimizer='AdamW', lr0=0.00035, warmup_bias_lr=0.01, cos_lr=True, mosaic=0.16, close_mosaic=12,
              scale=0.30, translate=0.12, weight_decay=0.0006,
              degrees=8, flipud=0.5, fliplr=0.5, hsv_h=0.01, hsv_s=0.25, hsv_v=0.22)
    best = Path(net.trainer.best)
    shutil.copy2(best, results / 'best.pt')
    for name in ['results.csv', 'args.yaml']:
        shutil.copy2(best.parents[1] / name, results / name)
    detector = YOLO(str(best))
    # Choose alarm threshold on validation only. Do not tune on the test images.
    v = sorted((data/'images/val').glob('*.jpg'))
    labels = np.array([bool((data/'labels/val'/p.with_suffix('.txt').name).read_text().strip()) for p in v])
    pred = detector.predict(list(map(str,v)), conf=0.015, imgsz=576, rect=False, verbose=False)
    conf = np.array([float(r.boxes.conf.max()) if len(r.boxes) else 0.0 for r in pred])
    thresholds = np.arange(0.03,0.91,0.01)
    threshold = max(thresholds, key=lambda t: ((conf[labels]>=t).mean()+(conf[~labels]<t).mean(), -abs(t-0.25)))
    report['validation_alarm_threshold'] = round(float(threshold),2)
    report['val_clean_scores'] = conf[~labels].tolist()
    scores = detector.val(**common, split='test', name='test')
    report['test_metrics'] = {k: float(v) for k,v in scores.results_dict.items()}
    report['test_AP50'] = {detector.names[i]: float(v) for i,v in zip(scores.box.ap_class_index, scores.box.ap50)}
    clean = sorted(p for p in (data/'images/test').glob('*.jpg') if not (data/'labels/test'/p.with_suffix('.txt').name).read_text().strip())
    if clean:
        fp = sum(len(r.boxes)>0 for r in detector.predict(list(map(str,clean)),conf=0.25,imgsz=576,verbose=False))
        report['clean_test_at_0.25'] = dict(false_alarms=fp, total=len(clean))
    report.update(archive_sha256=digest, torch=torch.__version__, ultralytics=ultralytics.__version__)
    print(report['test_metrics'],report['test_AP50'],report.get('clean_test_at_0.25'),flush=True)
    (results / 'metrics.json').write_text(json.dumps(report,indent=2))
    shutil.copy2(__file__, results / 'train_v2.py')
    try:
        exported = detector.export(format='onnx', imgsz=576, opset=13, dynamic=False,
                                   simplify=False, nms=False, device='cpu')
        sess = ort.InferenceSession(str(exported), providers=['CPUExecutionProvider'])
        out = sess.run(None, {sess.get_inputs()[0].name: np.zeros((1,3,576,576),dtype=np.float32)})[0]
        assert out.shape[1] == 4+len(detector.names) and np.isfinite(out).all()
        shutil.copy2(exported, results / 'best.onnx')
        print('ONNX OK', out.shape, flush=True)
    finally:
        outzip = shutil.make_archive(str(root/'YouthX-v2'), 'zip', results)
        print('MODEL',outzip,sha256(Path(outzip).read_bytes()).hexdigest(),flush=True)
        from google.colab import files
        files.download(outzip)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('zip', type=Path)
    parser.add_argument('sha256')
    parser.add_argument('--epochs', type=int, default=52)
    args = parser.parse_args()
    train(args.zip, args.sha256, args.epochs)
