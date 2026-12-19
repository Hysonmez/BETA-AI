# AvioErmanics - Ay yuzeyi gecilebilirlik segmentasyonu: ILK EGITIM DENEMESI
# Hazir (ImageNet on-egitimli) MobileNetV2 kodlayicili UNet'i AI4Mars uzerinde ince ayar yapar,
# sonra TIDL'e derlemek uzere sabit boyutlu ONNX olarak disa aktarir.
#
# Colab (GPU acik) icin:
#   !pip -q install segmentation-models-pytorch datasets onnx onnxruntime
#   !python avioermanics_train.py --source ai4mars --n 3000 --epochs 10
#
# Sonra kendi maket verinle (images/*.png + masks/*.png, maske piksel degerleri 0,1,2 / 255=yoksay):
#   !python avioermanics_train.py --source folder --data_dir maket_verisi --epochs 15 --init best.pt
#
# Siniflar: 0=GUVENLI, 1=RISKLI, 2=ENGEL, 255=yoksay
# AI4Mars esleme: soil(0)->GUVENLI, bedrock(1)->GUVENLI, sand(2)->RISKLI, big rock(3)->ENGEL, 255->yoksay
import argparse, glob, os, random
import numpy as np
import torch, torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp

CLASSES = ["GUVENLI", "RISKLI", "ENGEL"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

AI4MARS_LUT = np.full(256, 255, dtype=np.uint8)
AI4MARS_LUT[0] = 0; AI4MARS_LUT[1] = 0; AI4MARS_LUT[2] = 1; AI4MARS_LUT[3] = 2


def load_pair(img, mask, size, lut=None):
    img = img.convert("RGB").resize((size, size), Image.BILINEAR)
    mask = mask.convert("L").resize((size, size), Image.NEAREST)
    m = np.array(mask, dtype=np.uint8)
    if lut is not None:
        m = lut[m]
    return np.array(img, dtype=np.uint8), m


def load_ai4mars(n, size):
    from datasets import load_dataset
    ds = load_dataset("hassanjbara/AI4MARS", streaming=True)
    split = ds["train"] if "train" in ds else next(iter(ds.values()))
    split = split.shuffle(seed=0, buffer_size=2000)
    X, Y = [], []
    for ex in split:
        if not ex.get("has_labels", True) or ex.get("label_mask") is None:
            continue
        x, y = load_pair(ex["image"], ex["label_mask"], size, AI4MARS_LUT)
        if (y != 255).mean() < 0.2:  # neredeyse etiketsiz kareleri atla
            continue
        X.append(x); Y.append(y)
        if len(X) >= n:
            break
    print(f"AI4Mars: {len(X)} kare yuklendi")
    return np.stack(X), np.stack(Y)


def load_folder(data_dir, size):
    X, Y = [], []
    for p in sorted(glob.glob(os.path.join(data_dir, "images", "*"))):
        name = os.path.splitext(os.path.basename(p))[0]
        mp = glob.glob(os.path.join(data_dir, "masks", name + ".*"))
        if not mp:
            continue
        x, y = load_pair(Image.open(p), Image.open(mp[0]), size)
        X.append(x); Y.append(y)
    print(f"Klasor: {len(X)} kare yuklendi")
    return np.stack(X), np.stack(Y)


class SegDS(Dataset):
    def __init__(self, X, Y, train):
        self.X, self.Y, self.train = X, Y, train

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x, y = self.X[i].copy(), self.Y[i].copy()
        if self.train:
            if random.random() < 0.5:
                x, y = x[:, ::-1].copy(), y[:, ::-1].copy()
            x = np.clip(x.astype(np.float32) * random.uniform(0.7, 1.3) + random.uniform(-20, 20), 0, 255)
        x = (x.astype(np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1)), torch.from_numpy(y.astype(np.int64))


@torch.no_grad()
def evaluate(model, loader, dev, nc):
    model.eval()
    cm = np.zeros((nc, nc), dtype=np.int64)
    for x, y in loader:
        p = model(x.to(dev)).argmax(1).cpu().numpy()
        y = y.numpy()
        k = y != 255
        cm += np.bincount(nc * y[k] + p[k], minlength=nc * nc).reshape(nc, nc)
    iou = np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1) - np.diag(cm), 1)
    rec = np.diag(cm) / np.maximum(cm.sum(1), 1)
    return iou, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["ai4mars", "folder"], default="ai4mars")
    ap.add_argument("--data_dir", default="maket_verisi")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--size", type=int, default=256)  # 32'nin kati olmali
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--init", default=None, help="onceki best.pt (ince ayar devami)")
    ap.add_argument("--no_pretrained", action="store_true", help="ImageNet agirliklarini indirme (test icin)")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    X, Y = load_ai4mars(a.n, a.size) if a.source == "ai4mars" else load_folder(a.data_dir, a.size)
    idx = np.random.permutation(len(X))
    nv = max(1, int(0.1 * len(X)))
    va, tr = idx[:nv], idx[nv:]
    tl = DataLoader(SegDS(X[tr], Y[tr], True), batch_size=a.bs, shuffle=True, num_workers=2, drop_last=True)
    vl = DataLoader(SegDS(X[va], Y[va], False), batch_size=a.bs, num_workers=2)

    nc = len(CLASSES)
    model = smp.Unet("mobilenet_v2", encoder_weights=None if a.no_pretrained else "imagenet", classes=nc).to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    lossf = nn.CrossEntropyLoss(ignore_index=255)
    best = -1.0
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = lossf(model(x), y)
            loss.backward(); opt.step()
            tot += loss.item()
        sched.step()
        iou, rec = evaluate(model, vl, dev, nc)
        miou = float(iou.mean())
        print(f"ep {ep+1}/{a.epochs} loss {tot/max(len(tl),1):.3f} mIoU {miou:.3f} "
              + " ".join(f"{c}:IoU{iou[i]:.2f}/R{rec[i]:.2f}" for i, c in enumerate(CLASSES)))
        if miou > best:
            best = miou
            torch.save(model.state_dict(), os.path.join(a.out, "best.pt"))

    # ONNX: sabit boyut (TIDL icin), opset 11. Normalizasyon (mean/std) kart tarafinda yapilir.
    model.load_state_dict(torch.load(os.path.join(a.out, "best.pt"), map_location=dev))
    model.eval().cpu()
    dummy = torch.zeros(1, 3, a.size, a.size)
    path = os.path.join(a.out, "model.onnx")
    kw = dict(opset_version=11, input_names=["input"], output_names=["logits"])
    try:  # eski (TorchScript) disa aktarici opset 11'e uyar, TIDL icin daha guvenli
        torch.onnx.export(model, dummy, path, dynamo=False, **kw)
    except TypeError:  # cok eski torch surumu: dynamo bayragi yok
        torch.onnx.export(model, dummy, path, **kw)
    print("En iyi mIoU:", round(best, 3), "| ONNX:", path)


if __name__ == "__main__":
    main()
