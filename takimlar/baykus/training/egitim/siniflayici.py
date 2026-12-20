"""İkinci aşama sınıflandırıcı (drone / kuş / diğer) — eğitim ve Mac'te uçtan uca ölçüm (29.11.2026, aday).

Tespit modelinin adaylarını (güven ≥ ALT) çevresiyle kırpıp (araclar/siniflayici_veri.py: kirp) küçük bir CNN'e
verir; yeni skor = tespit skoru × p(drone)^USS. Amaç kuş yanlış alarmını düşürmek, drone'u kaçırmamak.

Model TIDL dostu: yalnız 3×3 evrişim + BN + ReLU + 2×2 maxpool, ortalama havuzlama, 1×1 evrişim çıkışı
(softmax ana işlemcide). Giriş 48×48 BGR 0–255 (tespit modeliyle aynı ölçek), ~7,6 M çarp-topla.

Kullanım:
  .venv/bin/python egitim/siniflayici.py egit  [--epoch 40] [--cihaz cpu]
  .venv/bin/python egitim/siniflayici.py olc   [--model s_lite_v1] [--uss 1.0]   # jüri seti mAP + kuş alarmı
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "araclar"))
sys.path.insert(0, str(KOK / "egitim"))
from siniflayici_veri import BOYUT, SINIFLAR, kirp  # noqa: E402

VERI = KOK / "veri" / "siniflayici"
CIKTI = KOK / "egitim" / "cikti" / "siniflayici_v1"  # --genislik 0,5 → siniflayici_v1_g05
ALT = 0.05  # bu güvenin altındaki adaylara dokunulmaz (sayıları çok, mAP'e etkileri küçük)


def blok(g, c):
    return [nn.Conv2d(g, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True)]


class Siniflayici(nn.Module):
    """g: genişlik çarpanı. g=1: 16-32-64-64 (~7,6 M çarp-topla; kartta tract ile aday başına ~21 ms, yavaş);
    g=0,5: 8-16-32-32 (~2,2 M)."""

    def __init__(self, n=len(SINIFLAR), g: float = 1.0):
        super().__init__()
        c = [max(4, int(v * g)) for v in (16, 32, 64, 64)]
        self.govde = nn.Sequential(*blok(3, c[0]), nn.MaxPool2d(2), *blok(c[0], c[1]), nn.MaxPool2d(2),
                                   *blok(c[1], c[2]), nn.MaxPool2d(2), *blok(c[2], c[3]), nn.AdaptiveAvgPool2d(1))
        self.cikis = nn.Conv2d(c[3], n, 1)

    def forward(self, x):  # x: [B, 3, 48, 48] BGR 0–255
        return self.cikis(self.govde(x / 255.0)).flatten(1)


class KirpmaSeti(torch.utils.data.Dataset):
    def __init__(self, bolum: str, artir: bool):
        self.ornek = [(VERI / r["dosya"], SINIFLAR.index(r["sinif"]))
                      for r in csv.DictReader(open(VERI / "etiketler.csv")) if r["bolum"] == bolum]
        self.artir = artir

    def __len__(self):
        return len(self.ornek)

    def __getitem__(self, i):
        f, y = self.ornek[i]
        im = cv2.imread(str(f)).astype(np.float32)
        if self.artir:
            if np.random.rand() < 0.5:
                im = im[:, ::-1]
            if np.random.rand() < 0.3:
                im = im[::-1]
            im = np.clip(im * np.random.uniform(0.7, 1.3) + np.random.uniform(-25, 25), 0, 255)
            if np.random.rand() < 0.3:  # ölçek oynaması: tespit kutusu tam oturmayabilir
                s = np.random.uniform(0.8, 1.25)
                M = cv2.getRotationMatrix2D((BOYUT / 2, BOYUT / 2), np.random.uniform(-10, 10), s)
                im = cv2.warpAffine(im, M, (BOYUT, BOYUT), borderValue=(114, 114, 114))
        return torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1))), y


def egit(a):
    cihaz = torch.device(a.cihaz)
    tr, va = KirpmaSeti("egitim", True), KirpmaSeti("dogrulama", False)
    say = np.bincount([y for _, y in tr.ornek], minlength=len(SINIFLAR))
    print("eğitim:", dict(zip(SINIFLAR, say.tolist())), "doğrulama:",
          dict(zip(SINIFLAR, np.bincount([y for _, y in va.ornek], minlength=len(SINIFLAR)).tolist())), flush=True)
    agirlik = torch.tensor(say.sum() / (len(say) * np.maximum(say, 1)), dtype=torch.float32, device=cihaz)
    yt = torch.utils.data.DataLoader(tr, batch_size=128, shuffle=True, num_workers=2, drop_last=True)
    yv = torch.utils.data.DataLoader(va, batch_size=256, num_workers=2)
    m = Siniflayici(g=a.genislik).to(cihaz)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.epoch * len(yt))
    kayip_f = nn.CrossEntropyLoss(weight=agirlik, label_smoothing=0.05)
    CIKTI.mkdir(parents=True, exist_ok=True)
    en_iyi = -1
    for ep in range(a.epoch):
        m.train()
        t0 = time.time()
        for x, y in yt:
            k = kayip_f(m(x.to(cihaz)), y.to(cihaz))
            opt.zero_grad()
            k.backward()
            opt.step()
            sch.step()
        m.eval()
        P, Y = [], []
        with torch.no_grad():
            for x, y in yv:
                P.append(torch.softmax(m(x.to(cihaz)), 1).cpu())
                Y.append(y)
        P, Y = torch.cat(P).numpy(), torch.cat(Y).numpy()
        tahmin = P.argmax(1)
        geri = [float((tahmin[Y == c] == c).mean()) if (Y == c).any() else 0 for c in range(len(SINIFLAR))]
        # drone'u koruyarak kuşu eleme gücü: drone'ların %99'unu geçiren p(drone) eşiğinde kuş/diğer elenme oranı
        pd = P[:, 0]
        esik = float(np.quantile(pd[Y == 0], 0.01))
        elen = {SINIFLAR[c]: round(float((pd[Y == c] < esik).mean()), 3) for c in (1, 2)}
        ozet = {"epoch": ep + 1, "sn": round(time.time() - t0, 1), "geri_cagirma": dict(zip(SINIFLAR, [round(g, 3) for g in geri])),
                "drone%99_esigi": round(esik, 3), "elenen": elen}
        print(json.dumps(ozet, ensure_ascii=False), flush=True)
        puan = sum(elen.values())
        if puan > en_iyi:
            en_iyi = puan
            torch.save(m.state_dict(), CIKTI / "en_iyi.pth")
    m.load_state_dict(torch.load(CIKTI / "en_iyi.pth"))
    m.cpu().eval()
    torch.onnx.export(m, torch.zeros(1, 3, BOYUT, BOYUT), str(CIKTI / "siniflayici.onnx"), input_names=["kirpma"],
                      output_names=["logit"], opset_version=11, dynamo=False)
    print("ONNX:", CIKTI / "siniflayici.onnx", flush=True)


def p_drone(sm: nn.Module, img: np.ndarray, kutular) -> np.ndarray:
    if not len(kutular):
        return np.zeros(0)
    x = np.stack([kirp(img, *k).transpose(2, 0, 1) for k in kutular]).astype(np.float32)
    with torch.no_grad():
        return torch.softmax(sm(torch.from_numpy(x)), 1)[:, 0].numpy()


def olc(a):
    from ekran_dene import model_yukle
    from yolox.data import ValTransform
    from yolox.utils import postprocess
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from teslim_test_olc import coco_yap
    torch.set_num_threads(4)
    det = model_yukle(a.model, torch.device("cpu"))
    sm = Siniflayici(g=a.genislik)
    sm.load_state_dict(torch.load(CIKTI / "en_iyi.pth", map_location="cpu"))
    sm.eval()
    tf = ValTransform(legacy=False)

    def tespit(img):
        x, _ = tf(img, None, (640, 640))
        with torch.no_grad():
            out = postprocess(det(torch.from_numpy(x)[None].float()), 1, 0.001, 0.65)[0]
        if out is None:
            return np.zeros((0, 4)), np.zeros(0)
        r = min(640 / img.shape[0], 640 / img.shape[1])
        o = out.numpy()
        return o[:, :4] / r, o[:, 4] * o[:, 5]

    def yeniden(img, k, s):
        s2 = s.copy()
        sec = s >= a.alt
        if sec.any():
            s2[sec] = s[sec] * p_drone(sm, img, k[sec]) ** a.uss
        return s2

    sonuc = {}
    # 1) jüri test seti mAP@0.5
    with tempfile.TemporaryDirectory() as td:
        kok = Path(td) / "set"
        kok.mkdir()
        js = coco_yap(KOK / "teslim" / "test-seti", kok)
        gt = COCO(str(js))
        tah = {"once": [], "sonra": []}
        for im in gt.dataset["images"]:
            img = cv2.imread(str(kok / "goruntuler" / im["file_name"]))
            k, s = tespit(img)
            for ad, sk in (("once", s), ("sonra", yeniden(img, k, s))):
                for kk, ss in zip(k, sk):
                    tah[ad].append({"image_id": im["id"], "category_id": 1, "score": float(ss),
                                    "bbox": [float(kk[0]), float(kk[1]), float(kk[2] - kk[0]), float(kk[3] - kk[1])]})
        for ad in ("once", "sonra"):
            ev = COCOeval(gt, gt.loadRes(tah[ad]), "bbox")
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
            sonuc[f"jüri_mAP50_{ad}"] = round(float(ev.stats[1]), 4)
    # 2) kendi kuş videoları: tespitli kare oranı (her 5. kare, yanlis_alarm.py ile aynı)
    kare = 0
    alarm = {(ad, e): 0 for ad in ("once", "sonra") for e in (0.3, 0.5)}
    t_sin = []
    for v in sorted((KOK / "veri" / "kendi" / "kuslar").glob("*.mp4")):
        cap = cv2.VideoCapture(str(v))
        i = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if i % 5 == 0:
                kare += 1
                k, s = tespit(img)
                t = time.perf_counter()
                s2 = yeniden(img, k, s)
                t_sin.append(time.perf_counter() - t)
                for e in (0.3, 0.5):
                    alarm[("once", e)] += int((s >= e).any())
                    alarm[("sonra", e)] += int((s2 >= e).any())
            i += 1
    for (ad, e), n in alarm.items():
        sonuc[f"kus_alarm_{ad}@{e}"] = f"%{100 * n / kare:.1f}"
    sonuc["kus_kare"] = kare
    sonuc["siniflayici_ms_kare_mac"] = round(1000 * float(np.mean(t_sin)), 2)
    sonuc.update({"model": a.model, "uss": a.uss, "alt": a.alt})
    print(json.dumps(sonuc, ensure_ascii=False, indent=1), flush=True)
    (CIKTI / f"olcum_{a.model}_uss{a.uss}_alt{a.alt}.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("is_", choices=["egit", "olc"])
    ap.add_argument("--epoch", type=int, default=40)
    ap.add_argument("--cihaz", default="cpu")
    ap.add_argument("--model", default="s_lite_v1")
    ap.add_argument("--uss", type=float, default=1.0)
    ap.add_argument("--alt", type=float, default=ALT, help="yalnız bu güvenin üstündeki adaylar sınıflandırılır")
    ap.add_argument("--genislik", type=float, default=1.0)
    a = ap.parse_args()
    if a.genislik != 1.0:
        CIKTI = KOK / "egitim" / "cikti" / f"siniflayici_v1_g{str(a.genislik).replace('.', '')}"
    egit(a) if a.is_ == "egit" else olc(a)
