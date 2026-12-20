"""CNN eğitimi. Panel bazlı bölme, veri artırma, ağırlıklı kayıp, doğrulama makro F1'i ile erken durdurma.

    python egitim/etiketle.py --veri veri --test-panel 6
    python egitim/egit.py --veri veri --dogrulama-panel 5 --test-panel 6

Çıktılar (model/): tapcnn.onnx, normalizasyon.json, kalibrasyon.npy (TIDL için ~200 örnek), egitim_raporu.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

K = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, K)
from ortak import bolme, yukle  # noqa: E402
from onisleme import KESIT, ozellik  # noqa: E402
from model import TapCNN  # noqa: E402
from metrik import rapor  # noqa: E402
from veri import oku  # noqa: E402

PAY = 48   # ±3 ms zaman kaydırma


class Artirici:
    """Dalga formunda: ses seviyesi ±%10, ±3 ms kayma, arka plan gürültüsü (SNR 10-35 dB).
    Spektrogramda: frekans ve zaman maskeleme."""

    def __init__(self, gurultu_klasoru, rng):
        self.rng = rng
        self.gurultu = [oku(f) for f in glob.glob(os.path.join(gurultu_klasoru, "*.wav"))] if gurultu_klasoru else []
        self.gurultu = [g for g in self.gurultu if len(g) > KESIT]

    def dalga(self, x):
        r = self.rng
        k = int(r.integers(0, 2 * PAY + 1))
        s = x[k: k + KESIT] * r.uniform(0.9, 1.1)
        if self.gurultu and r.random() < 0.7:
            g = self.gurultu[int(r.integers(len(self.gurultu)))]
            b = int(r.integers(0, len(g) - KESIT))
            g = g[b: b + KESIT]
        else:
            g = r.standard_normal(KESIT).astype(np.float32)
        snr = r.uniform(10, 35)
        g = g * (np.sqrt(np.mean(s ** 2)) / (np.sqrt(np.mean(g ** 2)) + 1e-9)) * 10 ** (-snr / 20)
        return s + g

    def spek(self, f):
        r = self.rng
        f = f.copy()
        if r.random() < 0.5:
            w = int(r.integers(1, 9)); b = int(r.integers(0, f.shape[0] - w)); f[b:b + w] = 0
        if r.random() < 0.5:
            w = int(r.integers(1, 5)); b = int(r.integers(0, f.shape[1] - w)); f[:, b:b + w] = 0
        return f


def ozellikler(X, artir=None):
    if artir is None:
        return np.stack([ozellik(x[PAY: PAY + KESIT]) for x in X])
    return np.stack([ozellik(artir.dalga(x)) for x in X])


def tahmin(m, F):
    m.eval()
    with torch.no_grad():
        return torch.cat([m(torch.from_numpy(F[i:i + 256, None])) for i in range(0, len(F), 256)]).argmax(1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", default=os.path.join(K, "..", "veri"))
    ap.add_argument("--dogrulama-panel", type=int, default=5)
    ap.add_argument("--test-panel", type=int, default=6)
    ap.add_argument("--gurultu", help="Arka plan gürültüsü WAV klasörü (varsayılan: veri/gurultu)")
    ap.add_argument("--epoch", type=int, default=60)
    ap.add_argument("--sabir", type=int, default=12, help="Erken durdurma sabrı (epoch)")
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--cikti", default=os.path.join(K, "..", "model"))
    a = ap.parse_args()

    torch.manual_seed(a.tohum)
    rng = np.random.default_rng(a.tohum)
    X, y, panel, _, _ = yukle(a.veri, PAY)
    tr, va, te = bolme(panel, a.dogrulama_panel, a.test_panel)
    print(f"kayıt: eğitim {tr.sum()}  doğrulama {va.sum()}  test {te.sum()}  "
          f"(eğitim panelleri: {sorted(set(panel[tr]))})")
    if not (tr.any() and va.any()):
        sys.exit("Eğitim ve doğrulama panelinde kayıt olmalı.")

    # Standardizasyon (yalnızca eğitim verisinden)
    F_tr0 = ozellikler(X[tr])
    mu, sd = float(F_tr0.mean()), float(F_tr0.std() + 1e-6)
    std = lambda F: ((F - mu) / sd).astype(np.float32)
    F_va = std(ozellikler(X[va]))
    artir = Artirici(a.gurultu or os.path.join(a.veri, "gurultu"), rng)

    m = TapCNN()
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epoch)
    say = np.bincount(y[tr], minlength=3)
    w = torch.tensor(say.sum() / np.maximum(say, 1) / 3, dtype=torch.float32)
    kayip = nn.CrossEntropyLoss(weight=w)
    ytr = torch.from_numpy(y[tr])
    en_iyi, durum, bekle = -1.0, None, 0
    for e in range(a.epoch):
        F = np.stack([artir.spek(f) for f in std(ozellikler(X[tr], artir))])
        F = torch.from_numpy(F[:, None])
        m.train()
        perm = torch.randperm(len(F))
        top = 0.0
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            opt.zero_grad()
            l = kayip(m(F[b]), ytr[b])
            l.backward()
            opt.step()
            top += float(l) * len(b)
        sched.step()
        f1 = rapor(y[va], tahmin(m, F_va))["makro_f1"]
        print(f"epoch {e + 1:3d}  kayıp {top / len(F):.4f}  doğrulama makro F1 {f1:.4f}")
        if f1 > en_iyi:
            en_iyi, durum, bekle = f1, {k: v.clone() for k, v in m.state_dict().items()}, 0
        else:
            bekle += 1
            if bekle >= a.sabir:
                print("erken durdurma")
                break
    m.load_state_dict(durum)
    m.eval()

    os.makedirs(a.cikti, exist_ok=True)
    sonuc = {"parametre": sum(p.numel() for p in m.parameters()), "dogrulama_paneli": a.dogrulama_panel,
             "test_paneli": a.test_panel, "egitim_sinif_sayilari": say.tolist(),
             "dogrulama": rapor(y[va], tahmin(m, F_va))}
    if te.any():
        sonuc["test_float"] = rapor(y[te], tahmin(m, std(ozellikler(X[te]))))
    with open(os.path.join(a.cikti, "egitim_raporu.json"), "w", encoding="utf-8") as f:
        json.dump(sonuc, f, indent=2, ensure_ascii=False)
    with open(os.path.join(a.cikti, "normalizasyon.json"), "w", encoding="utf-8") as f:
        json.dump({"ortalama": mu, "std": sd}, f)

    # TIDL int8 kalibrasyonu için sınıf dengeli ~200 eğitim örneği (artırmasız)
    idx = np.concatenate([rng.permutation(np.nonzero(y[tr] == c)[0])[:67] for c in range(3)])
    np.save(os.path.join(a.cikti, "kalibrasyon.npy"), std(F_tr0[idx])[:, None])

    yol = os.path.join(a.cikti, "tapcnn.onnx")
    torch.onnx.export(m, torch.zeros(1, 1, 64, 32), yol, input_names=["spek"], output_names=["logit"],
                      opset_version=11, dynamo=False)
    print(json.dumps({k: sonuc[k] for k in sonuc if k in ("parametre", "dogrulama", "test_float")},
                     ensure_ascii=False, indent=1))
    print("yazıldı:", os.path.abspath(yol))


if __name__ == "__main__":
    main()
