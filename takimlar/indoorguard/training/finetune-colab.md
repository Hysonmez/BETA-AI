# Merged fine-tune on Colab

Fine-tune the HomeObjects model on HomeObjects-3K **plus** the 176 corridor
frames, so `box` and `bag` exist alongside the 12 public classes.

> **Use the notebook, not this file:** upload `training/finetune-colab.ipynb` to
> [Colab](https://colab.research.google.com) (File → Upload notebook), set the
> runtime to T4 GPU, then **Runtime → Run all**. It finds your Drive files by
> itself. This document is the same thing as copy-paste cells, kept as reference.

There is no GPU on the laptop, so this runs on Colab. Expect **35–50 minutes** on
a T4 for 40 epochs.

## What to upload

`data/export/own_frames.zip` (18.7 MB, 176 images + 176 labels).

Upload it to Google Drive next to your runs folder, e.g.
`MyDrive/indoorguard/own_frames.zip`. Also put `best.pt` there, since the cell
below starts from it.

## Cell 1 — environment and data

```python
from google.colab import drive
drive.mount('/content/drive')

!pip install -q ultralytics

# Reuse the same HomeObjects-3K source you trained with before. If the dataset
# is not in Drive, re-download it here; the expected layout is
#   <root>/images/{train,val}  and  <root>/labels/{train,val}  plus data.yaml
```

## Cell 2 — find the dataset, merge ours in, write data.yaml

```python
import shutil, subprocess
from pathlib import Path
import yaml

# 1. unzip our frames
own = Path('/content/own_frames')
if own.exists():
    shutil.rmtree(own)
own.mkdir(parents=True)
subprocess.run(['unzip', '-q', '/content/drive/MyDrive/indoorguard/own_frames.zip',
                '-d', str(own)], check=True)
print('own images:', len(list((own / 'images').glob('*.jpg'))))

# 2. locate the HomeObjects dataset (any data.yaml with a train split)
candidates = [p for p in Path('/content').rglob('data.yaml')
              if 'merged' not in str(p) and 'drive' not in str(p)]
assert candidates, 'no data.yaml found -- download HomeObjects-3K first'
src_yaml = candidates[0]
root = src_yaml.parent
print('dataset root:', root)
print(sorted(p.name for p in root.iterdir()))

# 3. copy the dataset to a working folder so the original stays untouched
merged = Path('/content/merged')
if merged.exists():
    shutil.rmtree(merged)
shutil.copytree(root, merged)

# 4. append our frames to the train split (val stays pure HomeObjects)
img_dir = next(p for p in (merged / 'images').iterdir() if p.is_dir() and p.name.startswith('train'))
lbl_dir = merged / 'labels' / img_dir.name
for f in (own / 'images').glob('*.jpg'):
    shutil.copy2(f, img_dir / f.name)
for f in (own / 'labels').glob('*.txt'):
    shutil.copy2(f, lbl_dir / f.name)
print('train images after merge:', len(list(img_dir.glob('*.jpg'))))

# 5. rewrite the class list: 12 HomeObjects classes + box + bag
names = ['bed', 'sofa', 'chair', 'table', 'lamp', 'tv', 'laptop', 'wardrobe',
         'window', 'door', 'potted_plant', 'photo_frame', 'box', 'bag']

data = yaml.safe_load(src_yaml.read_text())
data['names'] = {i: n for i, n in enumerate(names)}
data['nc'] = len(names)
(merged / 'data.yaml').write_text(yaml.safe_dump(data, sort_keys=False))
print('class count:', data['nc'])
print(data['path'], data['train'], data['val'])
```

Sanity check before training — the printed `val` path must exist, and class count
must be **14**. If the dataset uses absolute paths in its yaml, leave `path` as-is;
if it breaks, overwrite `data['path'] = str(merged)`.

## Cell 3 — fine-tune

```python
from ultralytics import YOLO

model = YOLO('/content/drive/MyDrive/indoorguard/best.pt')

model.train(
    data='/content/merged/data.yaml',
    epochs=40,
    imgsz=640,
    batch=16,
    lr0=0.001,          # gentle: we are adapting, not restarting
    freeze=10,          # keep early backbone features
    patience=10,
    workers=2,
    project='/content/drive/MyDrive/indoorguard/runs',
    name='merged_v1',
    exist_ok=True,
)
```

`freeze=10` and the low learning rate are what stop the model forgetting the 12
public classes while it learns `box` and `bag`. Watch per-class mAP in
`results.csv` — the public classes should barely move.

## Cell 4 — verify and export for the board

```python
from ultralytics import YOLO

best = YOLO('/content/drive/MyDrive/indoorguard/runs/merged_v1/weights/best.pt')
print(len(best.names), best.names)

# our own frames are the only check that matters for box/bag
metrics = best.val(data='/content/merged/data.yaml', imgsz=640)
print('mAP50', metrics.box.map50, 'mAP50-95', metrics.box.map)

onnx_path = best.export(format='onnx', imgsz=640, dynamic=False, opset=12,
                        simplify=False, nms=False)
print(onnx_path)
```

Then download **both** `best.pt` and `best.onnx` from
`MyDrive/indoorguard/runs/merged_v1/weights/` into
`C:\Users\user\Documents\Default Project\yoloProject\models\merged_v1\weights\`.

## Locally afterwards

```powershell
python tools\check_labels.py
```

```powershell
python -c "import onnxruntime as o; s=o.InferenceSession('models/merged_v1/weights/best.onnx', providers=['CPUExecutionProvider']); print([i.shape for i in s.get_inputs()], [x.shape for x in s.get_outputs()])"
```

Expected `[1, 3, 640, 640]` and `[1, 18, 8400]` — 18 = 4 box values + 14 classes.

Then point the scene at it:

```yaml
model:
  path: models/merged_v1/weights/best.onnx
```

and re-run `python tools\smoke_runtime.py` with the new weights to see `box` and
`bag` actually detected.
