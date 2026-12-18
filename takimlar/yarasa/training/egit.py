"""Faz3 CNN (MelCNN) eğitimi ve ONNX dışa aktarımı.

Girdi, `training/ozellik_cikar.py` çıktısıdır: `ozellik_*.npz` parçaları ve
`siniflar.txt`. Eğitim/doğrulama ayrımı **grup** bazındadır; aynı kayıttan gelen
pencereler iki tarafa da düşmez.

    uv run --with torch --with numpy --with onnx python training/egit.py \
        --ozellik /yol/ozellik --model /yol/model

Çıktı: `model.pt`, `model.onnx` (opset 17, IR 8), `siniflar.txt`, `egitim_raporu.json`.
ONNX modeli softmax içermez; sınıf olasılıkları çıkarımda CPU'da hesaplanır. Bunun
nedeni TIDL'in [1,4] softmax'ı hızlandırıcıya almayıp CPU'ya düşürmesidir.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

EPS = 1e-8
LN10_10 = math.log(10.0) / 10.0  # dB -> doğal log (güç)


class MelCNN(nn.Module):
    """64x128 log-mel için dört konvolüsyon bloğu; TIDL'in sevdiği ilkeller."""

    def __init__(self, n_sinif: int):
        super().__init__()

        def blok(giris: int, cikis: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(giris, cikis, 3, padding=1, bias=False),
                nn.BatchNorm2d(cikis),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.govde = nn.Sequential(
            blok(1, 32), blok(32, 64), blok(64, 128), blok(128, 128),
        )
        self.havuz = nn.AdaptiveAvgPool2d(1)
        self.siniflandirici = nn.Linear(128, n_sinif)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.govde(x)
        x = self.havuz(x).flatten(1)
        return self.siniflandirici(x)


def _gruplara_ayir(gruplar: np.ndarray, oran: float, tohum: int) -> tuple[np.ndarray, np.ndarray]:
    benzersiz = np.unique(gruplar)
    rng = np.random.default_rng(tohum)
    rng.shuffle(benzersiz)
    kes = max(1, int(round(benzersiz.size * oran)))
    dogrulama = set(benzersiz[:kes].tolist())
    maske = np.array([g in dogrulama for g in gruplar])
    return ~maske, maske


class Veri(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, artir: bool, arka_plan: int | None,
                 tohum: int = 0):
        self.x = x
        self.y = y
        self.artir = artir
        self.arka_plan = arka_plan
        self.tohum = tohum
        self.rng = np.random.default_rng(tohum)
        if arka_plan is not None:
            self.arka_indeks = np.flatnonzero(y == arka_plan)
        else:
            self.arka_indeks = np.array([], dtype=np.int64)

    def __len__(self) -> int:
        return self.x.shape[0]

    def _artir(self, x: np.ndarray) -> np.ndarray:
        rng = self.rng
        # Kazanç: -20..+6 dB (log-mel güç ekseninde toplama).
        x = x + rng.uniform(-20.0, 6.0) * LN10_10
        # Örnekleme oranı / perde kayması: kart 15.789 kHz'de yakalayıp 16 kHz
        # varsayıyor; frekanslar %1.3 yukarı kayıyor. Mel eksenini ±%2 bük.
        if rng.random() < 0.5:
            faktor = float(rng.uniform(0.98, 1.02))
            eksen = np.arange(x.shape[0], dtype=np.float32)
            orta = (x.shape[0] - 1) / 2.0
            hedef = np.clip((eksen - orta) / faktor + orta, 0.0, float(x.shape[0] - 1))
            alt = np.floor(hedef).astype(int)
            ust = np.minimum(alt + 1, x.shape[0] - 1)
            agirlik = (hedef - alt)[:, None].astype(np.float32)
            x = x[alt, :] * (1.0 - agirlik) + x[ust, :] * agirlik
        # Mesafe: yüksek mel bantlarını zayıflat.
        if rng.random() < 0.5:
            egri = np.linspace(0.0, 1.0, x.shape[0], dtype=np.float32)[:, None]
            x = x - rng.uniform(0.0, 12.0) * LN10_10 * egri
        # Gürültü: rastgele bir arka plan yamasını güç ekseninde karıştır.
        if self.arka_indeks.size and rng.random() < 0.3:
            bg = self.x[int(rng.choice(self.arka_indeks))].astype(np.float32)
            ofset = rng.uniform(-15.0, 5.0) * LN10_10
            x = np.logaddexp(x, bg + ofset)
        # SpecAugment: zaman ve frekans maskeleri.
        for _ in range(2):
            genislik = int(rng.integers(0, 17))
            if genislik:
                basla = int(rng.integers(0, x.shape[1] - genislik + 1))
                x[:, basla:basla + genislik] = x.mean()
        for _ in range(2):
            yukseklik = int(rng.integers(0, 9))
            if yukseklik:
                basla = int(rng.integers(0, x.shape[0] - yukseklik + 1))
                x[basla:basla + yukseklik, :] = x.mean()
        if rng.random() < 0.5:
            kaydirma = int(rng.integers(-20, 21))
            x = np.roll(x, kaydirma, axis=1)
        return x

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.x[i].astype(np.float32)
        if self.artir:
            x = self._artir(x)
        x = (x - x.mean()) / (x.std() + EPS)
        return torch.from_numpy(x[None, :, :]), torch.tensor(int(self.y[i]))


def _makro_f1(gercek: np.ndarray, tahmin: np.ndarray, n: int) -> tuple[float, list[float]]:
    f1ler = []
    for c in range(n):
        tp = int(np.sum((gercek == c) & (tahmin == c)))
        fp = int(np.sum((gercek != c) & (tahmin == c)))
        fn = int(np.sum((gercek == c) & (tahmin != c)))
        kesinlik = tp / (tp + fp) if tp + fp else 0.0
        duyarlilik = tp / (tp + fn) if tp + fn else 0.0
        f1ler.append(2 * kesinlik * duyarlilik / (kesinlik + duyarlilik)
                     if kesinlik + duyarlilik else 0.0)
    return float(np.mean(f1ler)), f1ler


@torch.no_grad()
def _degerlendir(model: nn.Module, yukleyici: DataLoader, cihaz: torch.device,
                 n_sinif: int) -> tuple[float, float, np.ndarray]:
    model.eval()
    gercek, tahmin = [], []
    for x, y in yukleyici:
        skor = model(x.to(cihaz))
        tahmin.append(skor.argmax(dim=1).cpu().numpy())
        gercek.append(y.numpy())
    g = np.concatenate(gercek)
    t = np.concatenate(tahmin)
    makro, _ = _makro_f1(g, t, n_sinif)
    dogruluk = float(np.mean(g == t))
    karisiklik = np.zeros((n_sinif, n_sinif), dtype=np.int64)
    for gi, ti in zip(g, t):
        karisiklik[int(gi), int(ti)] += 1
    return makro, dogruluk, karisiklik


def _onnx_yaz(model: nn.Module, yol: Path, n_sinif: int) -> None:
    import onnx

    model.eval()
    ornek = torch.zeros(1, 1, 64, 128)
    try:
        torch.onnx.export(
            model, ornek, str(yol), input_names=["girdi"], output_names=["skor"],
            opset_version=17, do_constant_folding=True, dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            model, ornek, str(yol), input_names=["girdi"], output_names=["skor"],
            opset_version=17, do_constant_folding=True,
        )
    grafik = onnx.load(str(yol))
    grafik.ir_version = 8
    onnx.save(grafik, str(yol))
    print(f"ONNX yazildi: {yol} (IR {grafik.ir_version}, {n_sinif} sinif)")


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="log-mel CNN egitimi")
    ayristirici.add_argument("--ozellik", type=Path, required=True)
    ayristirici.add_argument("--model", type=Path, required=True)
    ayristirici.add_argument("--epochs", type=int, default=40)
    ayristirici.add_argument("--batch", type=int, default=64)
    ayristirici.add_argument("--lr", type=float, default=1e-3)
    ayristirici.add_argument("--tohum", type=int, default=7)
    ayristirici.add_argument("--dogrulama-orani", type=float, default=0.15)
    ayristirici.add_argument("--sabir", type=int, default=8)
    ayristirici.add_argument("--cihaz", default="auto")
    ayristirici.add_argument("--mixup", type=float, default=0.0,
                             help="Beta(a, a) mixup katsayisi; 0 kapatir")
    ayristirici.add_argument("--label-smoothing", type=float, default=0.0)
    ayristirici.add_argument("--workers", type=int, default=0)
    ayristirici.add_argument("--dengeli-ornekle", action="store_true",
                             help="sinif dengesizliginde karekok-ters ornekleyici kullan")
    ayarlar = ayristirici.parse_args()

    torch.manual_seed(ayarlar.tohum)
    np.random.seed(ayarlar.tohum)
    cihaz = torch.device(
        "cuda" if ayarlar.cihaz == "auto" and torch.cuda.is_available()
        else ("cpu" if ayarlar.cihaz == "auto" else ayarlar.cihaz)
    )
    print(f"cihaz: {cihaz}")

    siniflar = (ayarlar.ozellik / "siniflar.txt").read_text(encoding="utf-8").split()
    n_sinif = len(siniflar)
    parcalar = sorted(ayarlar.ozellik.glob("ozellik_*.npz"))
    if not parcalar:
        raise SystemExit(f"ozellik parcasi yok: {ayarlar.ozellik}")
    x = np.concatenate([np.load(p)["x"] for p in parcalar])
    y = np.concatenate([np.load(p)["y"] for p in parcalar]).astype(np.int64)
    grup = np.concatenate([np.load(p)["grup"] for p in parcalar])
    print(f"{x.shape[0]} yama, {n_sinif} sinif, {len(np.unique(grup))} grup")

    egitim, dogrulama = _gruplara_ayir(grup, ayarlar.dogrulama_orani, ayarlar.tohum)
    arka = siniflar.index("arka-plan") if "arka-plan" in siniflar else None
    egitim_veri = Veri(x[egitim], y[egitim], True, arka, ayarlar.tohum)
    dogrulama_veri = Veri(x[dogrulama], y[dogrulama], False, None)
    print(f"egitim {len(egitim_veri)}, dogrulama {len(dogrulama_veri)}")

    sayim = np.bincount(y[egitim], minlength=n_sinif).astype(np.float64)
    if ayarlar.dengeli_ornekle:
        # Karekok-ters ornekleme: azinlik siniflarini (helikopter/ucak) her batch'e
        # tasiyarak gradyan dengeler, kayipta asiri agirlik gerekmez.
        sinif_p = np.where(sayim > 0, 1.0 / np.sqrt(np.maximum(sayim, 1.0)), 0.0)
        ornek_w = torch.as_tensor(sinif_p[y[egitim]], dtype=torch.double)
        ornekleyici = WeightedRandomSampler(ornek_w, num_samples=len(egitim_veri), replacement=True)
        egitim_yuk = DataLoader(egitim_veri, batch_size=ayarlar.batch, sampler=ornekleyici,
                                num_workers=ayarlar.workers, pin_memory=(cihaz.type == "cuda"),
                                persistent_workers=(ayarlar.workers > 0), drop_last=False)
        agirlik = np.where(sayim > 0, np.sqrt(sayim.sum() / (n_sinif * np.maximum(sayim, 1.0))), 0.0)
        agirlik = np.clip(agirlik, 0.5, 4.0)
    else:
        egitim_yuk = DataLoader(egitim_veri, batch_size=ayarlar.batch, shuffle=True,
                                num_workers=ayarlar.workers, pin_memory=(cihaz.type == "cuda"),
                                persistent_workers=(ayarlar.workers > 0), drop_last=False)
        agirlik = np.where(sayim > 0, sayim.sum() / (n_sinif * np.maximum(sayim, 1.0)), 0.0)
        agirlik = np.clip(agirlik, 0.2, 20.0)
    dogrulama_yuk = DataLoader(dogrulama_veri, batch_size=ayarlar.batch, shuffle=False,
                               num_workers=ayarlar.workers, pin_memory=(cihaz.type == "cuda"),
                               persistent_workers=(ayarlar.workers > 0))
    print("sinif agirliklari:", {s: round(float(w), 2) for s, w in zip(siniflar, agirlik)})

    model = MelCNN(n_sinif).to(cihaz)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"mimari: cnn ({n_param:,} parametre)")
    kayip = nn.CrossEntropyLoss(
        weight=torch.tensor(agirlik, dtype=torch.float32, device=cihaz),
        label_smoothing=ayarlar.label_smoothing,
    )
    iyilestirici = torch.optim.AdamW(model.parameters(), lr=ayarlar.lr, weight_decay=2e-4)
    zamanlayici = torch.optim.lr_scheduler.CosineAnnealingLR(iyilestirici, T_max=ayarlar.epochs)
    olcek = torch.amp.GradScaler("cuda", enabled=(cihaz.type == "cuda"))
    mix_rng = np.random.default_rng(ayarlar.tohum + 101)

    en_iyi = -1.0
    sabir = 0
    gecmis = []
    for epoch in range(1, ayarlar.epochs + 1):
        model.train()
        toplam_kayip = 0.0
        for xb, yb in egitim_yuk:
            xb = xb.to(cihaz, non_blocking=True)
            yb = yb.to(cihaz, non_blocking=True)
            iyilestirici.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(cihaz.type == "cuda")):
                if ayarlar.mixup > 0.0 and xb.shape[0] > 1 and mix_rng.random() < 0.5:
                    lam = float(mix_rng.beta(ayarlar.mixup, ayarlar.mixup))
                    perm = torch.randperm(xb.shape[0], device=cihaz)
                    xm = lam * xb + (1.0 - lam) * xb[perm]
                    skor = model(xm)
                    kayip_degeri = lam * kayip(skor, yb) + (1.0 - lam) * kayip(skor, yb[perm])
                else:
                    skor = model(xb)
                    kayip_degeri = kayip(skor, yb)
            olcek.scale(kayip_degeri).backward()
            olcek.step(iyilestirici)
            olcek.update()
            toplam_kayip += float(kayip_degeri.detach()) * xb.shape[0]
        zamanlayici.step()
        makro, dogruluk, _ = _degerlendir(model, dogrulama_yuk, cihaz, n_sinif)
        gecmis.append({"epoch": epoch, "kayip": toplam_kayip / len(egitim_veri),
                       "dogrulama_makro_f1": round(makro, 4),
                       "dogrulama_dogruluk": round(dogruluk, 4)})
        print(f"epoch {epoch:02d} kayip {toplam_kayip / len(egitim_veri):.4f} "
              f"val_f1 {makro:.4f} val_acc {dogruluk:.4f}", flush=True)
        if makro > en_iyi + 1e-4:
            en_iyi = makro
            sabir = 0
            ayarlar.model.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ayarlar.model / "model.pt")
        else:
            sabir += 1
            if sabir >= ayarlar.sabir:
                print(f"erken durdurma ({ayarlar.sabir} epoch iyilesme yok)")
                break

    model.load_state_dict(torch.load(ayarlar.model / "model.pt", map_location=cihaz, weights_only=True))
    makro, dogruluk, karisiklik = _degerlendir(model, dogrulama_yuk, cihaz, n_sinif)
    _onnx_yaz(model.cpu(), ayarlar.model / "model.onnx", n_sinif)
    (ayarlar.model / "siniflar.txt").write_text("\n".join(siniflar) + "\n", encoding="utf-8")

    rapor = {
        "mimari": "cnn",
        "parametre": n_param,
        "siniflar": siniflar,
        "hiperparametreler": {
            "epochs": ayarlar.epochs,
            "batch": ayarlar.batch,
            "lr": ayarlar.lr,
            "tohum": ayarlar.tohum,
            "dogrulama_orani": ayarlar.dogrulama_orani,
            "sabir": ayarlar.sabir,
            "mixup": ayarlar.mixup,
            "label_smoothing": ayarlar.label_smoothing,
            "dengeli_ornekle": ayarlar.dengeli_ornekle,
            "workers": ayarlar.workers,
            "cihaz": str(cihaz),
        },
        "epoch_sayisi": len(gecmis),
        "en_iyi_dogrulama_makro_f1": round(en_iyi, 4),
        "dogrulama_makro_f1": round(makro, 4),
        "dogrulama_dogruluk": round(dogruluk, 4),
        "karisiklik": karisiklik.tolist(),
        "egitim_penceresi": int(egitim.sum()),
        "dogrulama_penceresi": int(dogrulama.sum()),
        "gecmis": gecmis,
    }
    (ayarlar.model / "egitim_raporu.json").write_text(
        json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: rapor[k] for k in ("en_iyi_dogrulama_makro_f1", "dogrulama_dogruluk")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
