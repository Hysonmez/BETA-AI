"""Analog saat okuma modelini eğitir ve ONNX olarak dışa aktarır.

Model, akrep ve yelkovanın açılarını (sin, cos) çiftleri olarak tahmin eder (4 çıktı).
Saat, bu açılardan sentetik_saat.acilardan_dakika ile çözülür.

İki mimari:
  sifirdan  : bu proje için tasarlanmış küçük CNN, rastgele ağırlıklarla başlar
  regnetx   : torchvision RegNetX-400MF, ImageNet ağırlıklarıyla başlar (ince ayar)

Örnek:
  python egit.py --mimari sifirdan --adim 30000 --cikti calismalar/sifirdan
  python egit.py --mimari regnetx  --adim 15000 --cikti calismalar/regnetx

Veri her adımda sentetik_saat.SaatUretici ile anında üretilir; doğrulama için sabit
tohumlu 2000 örnek kullanılır. Gerçek fotoğraflı doğrulama: --gercek <klasör>
(klasörde etiketler.csv: dosya_adi,deger; deger = 12:00'dan itibaren dakika).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info

from ortak import BOYUT, dairesel_hata, etiketli_kume, vektorden_dakika
from sentetik_saat import SaatUretici, ibre_acilari

ORT = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


# ------------------------------------------------------------------ veri
def hedef_vektor(t: float) -> np.ndarray:
    a, y = (math.radians(x) for x in ibre_acilari(t))
    return np.array([math.sin(a), math.cos(a), math.sin(y), math.cos(y)], np.float32)


def tensore(img_rgb: np.ndarray) -> torch.Tensor:
    """uint8 HxWx3 RGB -> 3xHxW uint8 tensör (normalizasyon modelin içinde)."""
    return torch.from_numpy(np.ascontiguousarray(img_rgb.transpose(2, 0, 1)))


class SentetikAkis(IterableDataset):
    def __init__(self, tohum: int):
        self.tohum = tohum

    def __iter__(self):
        w = get_worker_info()
        rng = np.random.default_rng([self.tohum, w.id if w else 0, int(time.time() * 1e6) % 2**31])
        uretici = SaatUretici(BOYUT)
        while True:
            img, t = uretici.ornek(rng)
            yield tensore(img), torch.from_numpy(hedef_vektor(t)), torch.tensor(t, dtype=torch.float32)


def gercek_egitim_listesi(klasor: Path, kararlar: Path | None, disla: Path | None = None) -> list[tuple[str, float]]:
    """TickTockVQA kesitleri (araclar/ticktock/indir_ve_suz.py çıktısı): secilen.csv + kirpilmis/<sample_id>.jpg.
    kararlar.json'da çıkarılan (cikar=true) ve disla (doğrulamaya ayrılan sample_id listesi) görüntüler atlanır."""
    import csv
    cikan = set()
    if kararlar and Path(kararlar).exists():
        cikan = {k for k, v in json.loads(Path(kararlar).read_text(encoding="utf-8")).items() if v.get("cikar")}
    if disla and Path(disla).exists():
        cikan |= set(json.loads(Path(disla).read_text(encoding="utf-8")))
    liste = []
    for s in csv.DictReader(open(Path(klasor) / "secilen.csv", encoding="utf-8")):
        if s["sample_id"] in cikan:
            continue
        liste.append((str(Path(klasor) / "kirpilmis" / f"{s['sample_id']}.jpg"), (int(s["hour"]) % 12) * 60 + int(s["minute"])))
    return liste


def gercek_artir(img_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Gerçek kesite veri artırma: ölçek/kaydırmalı kare kırpma, küçük dönme (saat de döner, etiket değişmez),
    renk/parlaklık, bulanıklık, gürültü, JPEG. Çıktı 224x224 RGB."""
    import cv2
    h, w = img_bgr.shape[:2]
    k = int(min(h, w) * rng.uniform(0.8, 1.0))
    y = int(np.clip((h - k) / 2 + rng.normal(0, 0.05) * h, 0, h - k))
    x = int(np.clip((w - k) / 2 + rng.normal(0, 0.05) * w, 0, w - k))
    img = cv2.resize(img_bgr[y:y + k, x:x + k], (BOYUT, BOYUT), interpolation=cv2.INTER_AREA)
    M = cv2.getRotationMatrix2D((BOYUT / 2, BOYUT / 2), rng.normal(0, 6), rng.uniform(0.95, 1.08))
    img = cv2.warpAffine(img, M, (BOYUT, BOYUT), borderMode=cv2.BORDER_REFLECT)
    img = img.astype(np.float32) * rng.uniform(0.7, 1.25) * rng.uniform(0.9, 1.1, 3)[None, None, :] + rng.uniform(-20, 20)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.5))
    if rng.random() < 0.5:
        img = np.clip(img + rng.normal(0, rng.uniform(1, 6), img.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 95))])[1], 1)
    return img[:, :, ::-1].copy()


class KarisikAkis(IterableDataset):
    """Her örnek: kaynakların her biri kendi olasılığıyla gerçek görüntü (artırılmış), kalan olasılıkla sentetik saat.
    kaynaklar: [(liste [(yol, dakika)], olasılık), ...]"""

    def __init__(self, tohum: int, kaynaklar: list[tuple[list[tuple[str, float]], float]]):
        self.tohum = tohum
        self.kaynaklar = [(l, o) for l, o in kaynaklar if l and o > 0]

    def __iter__(self):
        import cv2
        w = get_worker_info()
        rng = np.random.default_rng([self.tohum, w.id if w else 0, int(time.time() * 1e6) % 2**31])
        uretici = SaatUretici(BOYUT)
        while True:
            r, secim = rng.random(), None
            for liste, oran in self.kaynaklar:
                if r < oran:
                    secim = liste
                    break
                r -= oran
            if secim is not None:
                yol, t = secim[int(rng.integers(0, len(secim)))]
                img = cv2.imread(yol)
                if img is None:
                    continue
                img = gercek_artir(img, rng)
            else:
                img, t = uretici.ornek(rng)
            yield tensore(img), torch.from_numpy(hedef_vektor(t)), torch.tensor(float(t), dtype=torch.float32)


class SabitKume(Dataset):
    def __init__(self, ornekler):
        self.ornekler = ornekler

    def __len__(self):
        return len(self.ornekler)

    def __getitem__(self, i):
        img, t = self.ornekler[i]
        return tensore(img), torch.from_numpy(hedef_vektor(t)), torch.tensor(t, dtype=torch.float32)


def sentetik_dogrulama(adet: int, tohum: int = 12345):
    uretici, rng = SaatUretici(BOYUT), np.random.default_rng(tohum)
    return SabitKume([uretici.ornek(rng) for _ in range(adet)])


def gercek_kume(klasor: Path):
    return SabitKume(etiketli_kume(klasor))


# ------------------------------------------------------------------ modeller
class Normalize(nn.Module):
    """uint8 benzeri 0-255 girdiyi ImageNet ortalama/sapmasıyla normalize eder (ONNX'te Sub+Mul)."""

    def __init__(self):
        super().__init__()
        self.register_buffer("ort", torch.tensor(ORT).view(1, 3, 1, 1))
        self.register_buffer("olcek", torch.tensor(1.0 / STD).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.ort) * self.olcek


def blok(gir, cik, adim):
    return nn.Sequential(
        nn.Conv2d(gir, cik, 3, adim, 1, bias=False), nn.BatchNorm2d(cik), nn.ReLU(inplace=True),
        nn.Conv2d(cik, cik, 3, 1, 1, bias=False), nn.BatchNorm2d(cik), nn.ReLU(inplace=True),
    )


class SifirdanSaatAgi(nn.Module):
    """Yalnızca Conv/BN/ReLU/ortalama havuzlama/tam bağlantılı katman: TIDL'in tamamen desteklediği işlemler."""

    GENISLIK = {"sifirdan": (24, 32, 64, 96, 128), "sifirdan-genis": (32, 48, 96, 160, 256)}

    def __init__(self, tur: str = "sifirdan"):
        super().__init__()
        k = self.GENISLIK[tur]
        self.govde = nn.Sequential(
            nn.Conv2d(3, k[0], 3, 2, 1, bias=False), nn.BatchNorm2d(k[0]), nn.ReLU(inplace=True),  # 112
            blok(k[0], k[1], 2),   # 56
            blok(k[1], k[2], 2),   # 28
            blok(k[2], k[3], 2),   # 14
            blok(k[3], k[4], 2),   # 7
        )
        self.havuz = nn.AdaptiveAvgPool2d(1)
        self.bas = nn.Sequential(nn.Flatten(), nn.Linear(k[4], 128), nn.ReLU(inplace=True), nn.Linear(128, 4))

    def forward(self, x):
        return self.bas(self.havuz(self.govde(x)))


class RegNetSaat(nn.Module):
    def __init__(self, onceden_egitilmis=True):
        super().__init__()
        from torchvision.models import RegNet_X_400MF_Weights, regnet_x_400mf
        ag = regnet_x_400mf(weights=RegNet_X_400MF_Weights.IMAGENET1K_V2 if onceden_egitilmis else None)
        ag.fc = nn.Linear(ag.fc.in_features, 4)
        self.ag = ag

    def forward(self, x):
        return self.ag(x)


def model_kur(mimari: str) -> nn.Module:
    govde = RegNetSaat() if mimari == "regnetx" else SifirdanSaatAgi(mimari)
    return nn.Sequential(Normalize(), govde)


MIMARILER = ["sifirdan", "sifirdan-genis", "regnetx"]


# ------------------------------------------------------------------ eğitim
@torch.no_grad()
def hatalar(model, kume, cihaz, toplu=128) -> np.ndarray:
    model.eval()
    tahmin, gercek = [], []
    for x, _, t in DataLoader(kume, batch_size=toplu, num_workers=0):
        v = model(x.to(cihaz).float()).float().cpu().numpy()
        tahmin.append(vektorden_dakika(v)); gercek.append(t.numpy())
    model.train()
    return dairesel_hata(np.concatenate(tahmin), np.concatenate(gercek))


def ozetle(hata: np.ndarray) -> dict:
    return {"ort_hata_dk": float(hata.mean()), "medyan_hata_dk": float(np.median(hata)),
            "5dk_ici": float((hata <= 5).mean()), "1dk_ici": float((hata <= 1).mean())}


def degerlendir(model, kume, cihaz, toplu=128):
    return ozetle(hatalar(model, kume, cihaz, toplu))


def gercek_dosya_turleri(klasor: Path) -> list[str]:
    """etiketler.csv sırasıyla, dosyası okunabilen her satırın saat türü (dosya adında '_' öncesi)."""
    import cv2
    from ortak import etiket_satirlari
    return [yol.name.rsplit("_", 1)[0] for yol, _ in etiket_satirlari(klasor) if cv2.imread(str(yol)) is not None]


def ornek_izgara(yol: Path, adet: int = 16):
    """Eğitimde kullanılan sentetik görüntülerden örnek ızgara (izleme paneli için)."""
    import cv2
    uretici, rng = SaatUretici(BOYUT), np.random.default_rng(2024)
    kareler = [uretici.ornek(rng)[0][:, :, ::-1] for _ in range(adet)]
    k = int(np.ceil(np.sqrt(adet)))
    kareler += [np.full_like(kareler[0], 255)] * (k * k - adet)
    cv2.imwrite(str(yol), np.vstack([np.hstack(kareler[i:i + k]) for i in range(0, k * k, k)]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


def onnx_aktar(model, yol: Path):
    model = model.cpu().eval()
    ornek = torch.zeros(1, 3, BOYUT, BOYUT)
    torch.onnx.export(model, ornek, str(yol), input_names=["goruntu"], output_names=["ibreler"],
                      opset_version=11, dynamo=False)
    try:
        import onnx
        from onnxsim import simplify
        m, ok = simplify(onnx.load(str(yol)))
        if ok:
            onnx.save(m, str(yol))
    except Exception as e:  # sadeleştirme isteğe bağlı
        print("onnxsim atlandı:", e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mimari", choices=MIMARILER, required=True)
    ap.add_argument("--adim", type=int, default=20000)
    ap.add_argument("--toplu", type=int, default=128)
    ap.add_argument("--oran", type=float, default=None, help="öğrenme oranı (varsayılan mimariye göre)")
    ap.add_argument("--isci", type=int, default=14)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--gercek", type=Path, default=None)
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--rapor", type=int, default=1000)
    ap.add_argument("--ek-gercek", type=Path, default=None,
                    help="eğitime katılacak gerçek kesitler: secilen.csv + kirpilmis/ (TickTockVQA CC BY 4.0 alt kümesi)")
    ap.add_argument("--ek-oran", type=float, default=0.3, help="her örneğin gerçek kesit olma olasılığı")
    ap.add_argument("--kararlar", type=Path, default=None, help="inceleme kararları (kararlar.json); çıkarılanlar atlanır")
    ap.add_argument("--disla", type=Path, default=None, help="eğitimden çıkarılacak sample_id listesi (doğrulamaya ayrılanlar)")
    ap.add_argument("--ek-telefon", type=Path, default=None,
                    help="takımın kendi çektiği etiketli fotoğraflar (test seti biçiminde: etiketler.csv + ornekler/)")
    ap.add_argument("--telefon-oran", type=float, default=0.15, help="her örneğin telefon fotoğrafı olma olasılığı")
    a = ap.parse_args()

    torch.manual_seed(a.tohum)
    a.cikti.mkdir(parents=True, exist_ok=True)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    model = model_kur(a.mimari).to(cihaz)
    oran = a.oran or (1e-3 if a.mimari == "regnetx" else 2e-3)
    opt = torch.optim.AdamW(model.parameters(), lr=oran, weight_decay=1e-4)
    zamanlayici = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=oran, total_steps=a.adim, pct_start=0.05)
    olcekleyici = torch.amp.GradScaler(enabled=cihaz == "cuda")

    ek_liste = gercek_egitim_listesi(a.ek_gercek, a.kararlar, a.disla) if a.ek_gercek else []
    if a.ek_gercek:
        print(f"eğitime katılan gerçek kesit: {len(ek_liste)} (oran {a.ek_oran:.0%})", flush=True)
    from ortak import etiket_satirlari
    telefon_liste = [(str(y), d) for y, d in etiket_satirlari(a.ek_telefon)] if a.ek_telefon else []
    if a.ek_telefon:
        print(f"eğitime katılan telefon fotoğrafı: {len(telefon_liste)} (oran {a.telefon_oran:.0%})", flush=True)
    kaynak = (KarisikAkis(a.tohum, [(telefon_liste, a.telefon_oran), (ek_liste, a.ek_oran)])
              if (ek_liste or telefon_liste) else SentetikAkis(a.tohum))
    yukleyici = DataLoader(kaynak, batch_size=a.toplu, num_workers=a.isci,
                           pin_memory=True, persistent_workers=True, prefetch_factor=4)
    dogrulama = sentetik_dogrulama(2000)
    gercek = gercek_kume(a.gercek) if a.gercek else None
    turler = gercek_dosya_turleri(a.gercek) if a.gercek else []

    # İzleme paneli için çalışma bilgisi ve örnek görüntüler
    import platform
    bilgi = {
        "mimari": a.mimari, "parametre_milyon": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
        "toplam_adim": a.adim, "toplu": a.toplu, "ogrenme_orani": oran, "isci": a.isci,
        "cihaz": torch.cuda.get_device_name(0) if cihaz == "cuda" else "CPU", "makine": platform.node(),
        "baslangic": time.strftime("%Y-%m-%dT%H:%M:%S"), "girdi": f"{BOYUT}x{BOYUT} RGB",
        "veri": f"sentetik, anında üretilir (kol saati oranı {SaatUretici().kol_orani:.0%})"
                + (f" + {len(ek_liste)} gerçek kesit (TickTockVQA CC BY 4.0, örneklerin %{a.ek_oran * 100:.0f}'i)" if ek_liste else "")
                + (f" + {len(telefon_liste)} takım fotoğrafı (örneklerin %{a.telefon_oran * 100:.0f}'i)" if telefon_liste else ""),
        "gercek_izleme": str(a.gercek) if a.gercek else None, "gercek_adet": len(turler),
        "onceden_egitilmis": a.mimari == "regnetx",
    }
    (a.cikti / "bilgi.json").write_text(json.dumps(bilgi, ensure_ascii=False, indent=1), encoding="utf-8")
    ornek_izgara(a.cikti / "ornekler.jpg")

    gecmis, en_iyi, bas = [], float("inf"), time.time()
    model.train()
    for adim, (x, y, _) in enumerate(yukleyici, 1):
        x, y = x.to(cihaz, non_blocking=True).float(), y.to(cihaz, non_blocking=True)
        with torch.autocast(cihaz, dtype=torch.bfloat16, enabled=cihaz == "cuda"):
            v = model(x)
        # yelkovan hassasiyeti saati belirlediği için ağırlığı biraz yüksek
        kayip = ((v.float() - y) ** 2 * torch.tensor([1, 1, 1.5, 1.5], device=cihaz)).mean()
        opt.zero_grad(set_to_none=True)
        olcekleyici.scale(kayip).backward()
        olcekleyici.step(opt); olcekleyici.update(); zamanlayici.step()

        if adim % a.rapor == 0 or adim == a.adim:
            kayit = {"adim": adim, "kayip": round(kayip.item(), 4), "dakika": round((time.time() - bas) / 60, 1),
                     "sentetik": degerlendir(model, dogrulama, cihaz)}
            if gercek:
                h = hatalar(model, gercek, cihaz)
                kayit["gercek"] = ozetle(h)
                if len(turler) == len(h):  # saat türüne göre ayrıntı (panel için)
                    tur_ozet = {tur: ozetle(h[[i for i, x in enumerate(turler) if x == tur]]) | {"adet": turler.count(tur)}
                                for tur in sorted(set(turler))}
                    (a.cikti / "gercek_turler.json").write_text(
                        json.dumps({"adim": adim, "turler": tur_ozet}, ensure_ascii=False, indent=1), encoding="utf-8")
            print(json.dumps(kayit, ensure_ascii=False), flush=True)
            gecmis.append(kayit)
            # en iyi model: gerçek doğrulama varsa ona göre (eğitimde kullanılmayan gerçek görüntüler), yoksa sentetiğe göre
            olcut = kayit["gercek"]["ort_hata_dk"] if gercek else kayit["sentetik"]["ort_hata_dk"]
            if olcut < en_iyi:
                en_iyi = olcut
                torch.save(model.state_dict(), a.cikti / "en_iyi.pt")
        if adim >= a.adim:
            break

    torch.save(model.state_dict(), a.cikti / "son.pt")
    model.load_state_dict(torch.load(a.cikti / "en_iyi.pt", map_location=cihaz))
    onnx_aktar(model, a.cikti / "saat.onnx")
    (a.cikti / "gecmis.json").write_text(json.dumps(gecmis, ensure_ascii=False, indent=1), encoding="utf-8")
    print("bitti; en iyi ortalama hata (dk, seçim ölçütü):", round(en_iyi, 2), "| onnx:", a.cikti / "saat.onnx")


if __name__ == "__main__":
    main()
