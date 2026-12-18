"""EfficientAD-S öğrenci eğitimi (yalnızca sağlam kumaş görüntüleriyle, otoenkodersiz).

Algoritma (Batzner vd., WACV 2024, Algoritma 1'in öğretmen–öğrenci kısmı):
  1. Hazır öğretmen (ImageNet'te damıtılmış PDN-S, anomalib) dondurulur.
  2. Öğretmen çıktısının kanal ortalaması/std'si eğitim görüntülerinden hesaplanır.
  3. Öğrenci, normalize öğretmen çıktısını taklit etmeyi öğrenir. Kayıp yalnızca en zor %0,1'lik
     farklar üzerinden alınır (hard feature loss, q = 0.999).
  4. İsteğe bağlı ceza kaybı: ilgisiz görüntülerde öğrenci çıktısı sıfıra çekilir (v1'de KAPALI).
  5. Doğrulama setinden harita kantilleri (q_bas = %90, q_son = %99,5) ve karar eşiği çıkarılır.

Ayarlar makaledeki/nelson1425 uygulamasındaki varsayılanlardır: Adam, lr 1e-4, weight decay 1e-5,
70 000 adım, batch 1, adımların %95'inde lr × 0,1.

Colab'da (A100/L4):
    python training/egitim.py --egitim veri/egitim --dogrulama veri/dogrulama \\
        --cikti /content/drive/MyDrive/gemdenetim/v1 --adim 70000
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from auroc import auroc  # noqa: E402
from model import goruntu_oku, harita_skoru, hazirla  # noqa: E402
from pdn import OGRENCI_MIMARILERI, hazir_ogretmen, imagenet_normalle, ogrenci_olustur  # noqa: E402
from sentetik import sentetik_kusur  # noqa: E402

UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp"}


def tohumla(tohum: int) -> None:
    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)
    torch.cuda.manual_seed_all(tohum)


def klasoru_yukle(klasor: Path) -> np.ndarray:
    """Klasördeki görüntüleri kartla AYNI ön işlemeden geçirir: (N, 256, 256, 3) uint8."""
    yollar = sorted(p for p in klasor.rglob("*") if p.suffix.lower() in UZANTILAR)
    if not yollar:
        raise SystemExit(f"{klasor} içinde görüntü yok")
    return np.stack([hazirla(goruntu_oku(p)) for p in yollar])


def tensore01(goruntuler: np.ndarray, cihaz: torch.device) -> torch.Tensor:
    """uint8 NHWC → [0, 1] NCHW float32 (cihazda; fotometrik artırma öncesi)."""
    return torch.from_numpy(goruntuler).to(cihaz).permute(0, 3, 1, 2).float() / 255.0


def tensore(goruntuler: np.ndarray, cihaz: torch.device) -> torch.Tensor:
    """uint8 NHWC → ImageNet normalize NCHW float32 (cihazda)."""
    return imagenet_normalle(tensore01(goruntuler, cihaz))


_GAUSS_3X3 = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]]) / 16.0


def dayanim_artir(x01: torch.Tensor) -> torch.Tensor:
    """Endüstriyel çevre dayanımı artırması (yalnızca eğitimde, [0, 1] RGB üzerinde, sızıntısız).

    Adımların %55'inde özgün keskin doku korunur; %45'inde gerçek üretim hattı LED/ortam ışığı,
    kontrast, hafif optik odak kayması veya sensör gürültüsü uygulanır.
    """
    if random.random() >= 0.45:
        return x01
    y = x01
    if random.random() < 0.65:
        y = y * random.uniform(0.80, 1.22)
    if random.random() < 0.45:
        ort = y.mean(dim=(2, 3), keepdim=True)
        y = (y - ort) * random.uniform(0.82, 1.18) + ort
    if random.random() < 0.40:
        k = _GAUSS_3X3.to(y.device, y.dtype).view(1, 1, 3, 3).expand(3, 1, 3, 3)
        bul = F.conv2d(F.pad(y, (1, 1, 1, 1), mode="reflect"), k, groups=3)
        alfa = random.uniform(0.5, 1.0)
        y = (1.0 - alfa) * y + alfa * bul
    if random.random() < 0.30:
        y = y + torch.randn_like(y) * random.uniform(0.004, 0.016)
    return y.clamp(0.0, 1.0)


@torch.no_grad()
def ogretmen_istatistikleri(ogretmen, x: torch.Tensor, parca: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    toplam = toplam_kare = None
    sayi = 0
    for i in range(0, len(x), parca):
        c = ogretmen(x[i:i + parca]).double()
        toplam = c.sum(dim=(0, 2, 3)) if toplam is None else toplam + c.sum(dim=(0, 2, 3))
        kare = (c * c).sum(dim=(0, 2, 3))
        toplam_kare = kare if toplam_kare is None else toplam_kare + kare
        sayi += c.shape[0] * c.shape[2] * c.shape[3]
    ort = toplam / sayi
    std = torch.sqrt(torch.clamp(toplam_kare / sayi - ort * ort, min=1e-12))
    return ort.float(), std.float()


@torch.no_grad()
def haritalar(ogretmen, ogrenci, x: torch.Tensor, ort, std, parca: int = 16) -> torch.Tensor:
    """(N, 56, 56) ham anomali haritaları: kanal ortalaması((normalize öğretmen − öğrenci)²)."""
    sonuc = []
    for i in range(0, len(x), parca):
        t = (ogretmen(x[i:i + parca]) - ort[None, :, None, None]) / std[None, :, None, None]
        s = ogrenci(x[i:i + parca])
        sonuc.append(((t - s) ** 2).mean(dim=1))
    return torch.cat(sonuc)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--egitim", type=Path, required=True, help="sağlam eğitim görüntüleri")
    p.add_argument("--dogrulama", type=Path, required=True, help="sağlam doğrulama görüntüleri (kantil ve eşik için)")
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--adim", type=int, default=70000)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--agirlik-azalmasi", type=float, default=1e-5)
    p.add_argument("--zor-kantil", type=float, default=0.999, help="hard feature loss kantili")
    p.add_argument("--ceza-klasoru", type=Path, help="ceza kaybı için ilgisiz görüntüler (v1'de kullanılmaz)")
    p.add_argument("--cevir", action="store_true", help="rastgele yatay/dikey çevirme")
    p.add_argument("--ogrenci-mimari", choices=tuple(OGRENCI_MIMARILERI), default="pdn_s",
                   help="pdn_s (simetrik, v1) veya pdn_asym (asimetrik edge öğrenci, -%66 öğrenci MAC)")
    p.add_argument("--dayanim", action="store_true",
                   help="endüstriyel ışık/kontrast/odak/gürültü dayanım artırması (yalnızca eğitimde)")
    p.add_argument("--skor-havuz", type=int, default=1,
                   help="görüntü skoru için yerel k×k ortalama havuzu (1=maks, 3=PatchCore esinli 3×3)")
    p.add_argument("--esik-yuzdelik", type=float, default=99.0, help="sağlam doğrulama skorlarının bu yüzdeliği eşik olur")
    p.add_argument("--izleme-araligi", type=int, default=5000, help="kontrol noktası + sentetik AUROC aralığı")
    p.add_argument("--devam", action="store_true", help="cikti/kontrol_noktasi.pt varsa oradan sürdür")
    p.add_argument("--ogretmen-onbellek", type=Path, default=TAKIM_DIZINI / "training" / "onbellek")
    p.add_argument("--tohum", type=int, default=42)
    a = p.parse_args()

    tohumla(a.tohum)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.cikti.mkdir(parents=True, exist_ok=True)
    print(f"Cihaz: {cihaz} {torch.cuda.get_device_name(0) if cihaz.type == 'cuda' else ''}")

    egitim_np = klasoru_yukle(a.egitim)
    dogrulama_np = klasoru_yukle(a.dogrulama)
    rng = np.random.default_rng(a.tohum)
    sentetik_np = np.stack([sentetik_kusur(g, rng) for g in dogrulama_np])  # izleme için, sızıntısız
    print(f"Eğitim: {len(egitim_np)} · doğrulama: {len(dogrulama_np)} görüntü")
    egitim01 = tensore01(egitim_np, cihaz)
    egitim = imagenet_normalle(egitim01)
    dogrulama = tensore(dogrulama_np, cihaz)
    sentetik = tensore(sentetik_np, cihaz)
    ceza = tensore(klasoru_yukle(a.ceza_klasoru), cihaz) if a.ceza_klasoru else None

    ogretmen = hazir_ogretmen(a.ogretmen_onbellek).to(cihaz).eval()
    for parametre in ogretmen.parameters():
        parametre.requires_grad_(False)
    ort, std = ogretmen_istatistikleri(ogretmen, egitim)

    ogrenci = ogrenci_olustur(a.ogrenci_mimari).to(cihaz).train()
    print(f"Öğrenci mimarisi: {a.ogrenci_mimari} {ogrenci.genislik} | dayanım artırma: {a.dayanim} | "
          f"skor havuzu: {a.skor_havuz}×{a.skor_havuz}", flush=True)
    eniyileyici = torch.optim.Adam(ogrenci.parameters(), lr=a.lr, weight_decay=a.agirlik_azalmasi)
    zamanlayici = torch.optim.lr_scheduler.StepLR(eniyileyici, step_size=max(1, int(0.95 * a.adim)), gamma=0.1)

    baslangic_adimi = 0
    kontrol_yolu = a.cikti / "kontrol_noktasi.pt"
    if a.devam and kontrol_yolu.is_file():
        durum = torch.load(kontrol_yolu, map_location=cihaz)
        ogrenci.load_state_dict(durum["ogrenci"])
        eniyileyici.load_state_dict(durum["eniyileyici"])
        zamanlayici.load_state_dict(durum["zamanlayici"])
        baslangic_adimi = durum["adim"]
        print(f"Kontrol noktasından sürdürülüyor: adım {baslangic_adimi}")

    def sentetik_auroc() -> float:
        ogrenci.eval()
        h_s = haritalar(ogretmen, ogrenci, dogrulama, ort, std).cpu().numpy()
        h_k = haritalar(ogretmen, ogrenci, sentetik, ort, std).cpu().numpy()
        skor_saglam = np.array([harita_skoru(m, a.skor_havuz) for m in h_s], dtype=np.float64)
        skor_kusur = np.array([harita_skoru(m, a.skor_havuz) for m in h_k], dtype=np.float64)
        ogrenci.train()
        return auroc(np.r_[np.zeros(len(skor_saglam)), np.ones(len(skor_kusur))], np.r_[skor_saglam, skor_kusur])

    gunluk = open(a.cikti / "egitim_gunlugu.csv", "a", newline="", encoding="utf-8")
    yazici = csv.writer(gunluk)
    if baslangic_adimi == 0:
        yazici.writerow(["adim", "kayip", "lr", "sentetik_auroc", "gecen_sn"])
    t0 = time.time()
    kayip_ort = None
    for adim in range(baslangic_adimi, a.adim):
        secim = torch.randint(len(egitim), (a.batch,), device=cihaz)
        if a.dayanim:
            x = imagenet_normalle(dayanim_artir(egitim01[secim]))
        else:
            x = egitim[secim]
        if a.cevir:
            if random.random() < 0.5:
                x = torch.flip(x, dims=[3])
            if random.random() < 0.5:
                x = torch.flip(x, dims=[2])
        with torch.no_grad():
            t = (ogretmen(x) - ort[None, :, None, None]) / std[None, :, None, None]
        s = ogrenci(x)
        uzaklik = (t - s) ** 2
        esik_zor = torch.quantile(uzaklik.flatten(), a.zor_kantil)
        kayip = uzaklik[uzaklik >= esik_zor].mean()
        if ceza is not None:
            c = ceza[torch.randint(len(ceza), (1,), device=cihaz)]
            kayip = kayip + (ogrenci(c) ** 2).mean()
        eniyileyici.zero_grad(set_to_none=True)
        kayip.backward()
        eniyileyici.step()
        zamanlayici.step()

        kayip_ort = kayip.item() if kayip_ort is None else 0.99 * kayip_ort + 0.01 * kayip.item()
        son_adim = adim + 1 == a.adim
        if (adim + 1) % 500 == 0 or son_adim:
            print(f"adım {adim + 1:6d}/{a.adim} | kayıp {kayip_ort:.5f} | lr {zamanlayici.get_last_lr()[0]:.1e} | "
                  f"{time.time() - t0:.0f} sn", flush=True)
        if (adim + 1) % a.izleme_araligi == 0 or son_adim:
            sa = sentetik_auroc()
            yazici.writerow([adim + 1, f"{kayip_ort:.6f}", zamanlayici.get_last_lr()[0], f"{sa:.4f}",
                             f"{time.time() - t0:.0f}"])
            gunluk.flush()
            torch.save({"ogrenci": ogrenci.state_dict(), "eniyileyici": eniyileyici.state_dict(),
                        "zamanlayici": zamanlayici.state_dict(), "adim": adim + 1}, kontrol_yolu)
            print(f"  → sentetik kusur AUROC (doğrulama, sızıntısız): {sa:.4f}; kontrol noktası kaydedildi", flush=True)
    gunluk.close()

    # Kantiller ve eşik: yalnızca SAĞLAM doğrulama görüntülerinden
    ogrenci.eval()
    dogrulama_haritalari = haritalar(ogretmen, ogrenci, dogrulama, ort, std).cpu().numpy()
    q_bas = float(np.quantile(dogrulama_haritalari, 0.9))
    q_son = float(np.quantile(dogrulama_haritalari, 0.995))
    norm_h = 0.1 * (dogrulama_haritalari - q_bas) / (q_son - q_bas)
    skorlar = np.array([harita_skoru(m, a.skor_havuz) for m in norm_h], dtype=np.float64)
    esik = float(np.percentile(skorlar, a.esik_yuzdelik))

    torch.save(ogrenci.state_dict(), a.cikti / "ogrenci.pth")
    torch.save({"ort": ort.cpu(), "std": std.cpu()}, a.cikti / "ogretmen_istatistikleri.pt")
    normalizasyon = {"q_bas": q_bas, "q_son": q_son, "esik": esik, "skor_havuz": a.skor_havuz}
    (a.cikti / "normalizasyon.json").write_text(json.dumps(normalizasyon, indent=2) + "\n", encoding="utf-8")
    ozet = {
        "adim": a.adim, "batch": a.batch, "lr": a.lr, "agirlik_azalmasi": a.agirlik_azalmasi,
        "zor_kantil": a.zor_kantil, "ceza": bool(ceza is not None), "cevir": a.cevir,
        "ogrenci_mimari": a.ogrenci_mimari, "ogrenci_genislik": list(ogrenci.genislik),
        "dayanim": a.dayanim, "skor_havuz": a.skor_havuz, "tohum": a.tohum,
        "egitim_goruntu": len(egitim_np), "dogrulama_goruntu": len(dogrulama_np),
        "esik_yuzdelik": a.esik_yuzdelik, "sentetik_auroc_son": sentetik_auroc(),
        "sure_sn": round(time.time() - t0, 1), "cihaz": str(cihaz),
        "torch": torch.__version__, **normalizasyon,
    }
    (a.cikti / "egitim_ozeti.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(ozet, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
