#!/usr/bin/env python3
"""Açık lisanslı çok-bölgeli USGS ortofoto indirici ve sızıntısız test-seti üreticisi.

Coğrafi olarak %100 ayrık Zero-Shot bölünme:
- EGITIM_BOLGELERI (14 farklı ABD bölgesi): Yalnızca eğitimde kullanılır.
- DOGRULAMA_BOLGELERI (2 ayrı ABD bölgesi): Yalnızca Zero-Shot model seçiminde kullanılır.
- TEST_BOLGESI (San Francisco / Golden Gate Park): Eğitimde ve doğrulamada ASLA yer almaz;
  yalnızca son değerlendirme (test-seti/) ve mat baskı canlı demo için kullanılır.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

# Tüm bölgeler USGS The National Map High-Resolution Orthoimagery (ABD Kamu Malı / Public Domain)
EGITIM_BOLGELERI: dict[str, tuple[int, int, int, int]] = {
    "austin": (-10881500, 3537500, -10879500, 3539500),
    "denver": (-11687500, 4827000, -11685500, 4829000),
    "seattle": (-13618500, 6044000, -13616500, 6046000),
    "chicago": (-9759500, 5143000, -9757500, 5145000),
    "miami": (-8931000, 2970000, -8929000, 2972000),
    "phoenix": (-12476500, 3955000, -12474500, 3957000),
    "boston": (-7914500, 5213000, -7912500, 5215000),
    "portland": (-13656000, 5703000, -13654000, 5705000),
    "atlanta": (-9394500, 3996000, -9392500, 3998000),
    "saltlake": (-12456500, 4976000, -12454500, 4978000),
    "sandiego": (-13042500, 3859000, -13040500, 3861000),
    "minneapolis": (-10383500, 5616000, -10381500, 5618000),
    "dallas": (-10776500, 3867000, -10774500, 3869000),
    "raleigh": (-8755500, 4271000, -8753500, 4273000),
}

DOGRULAMA_BOLGELERI: dict[str, tuple[int, int, int, int]] = {
    "val_sacramento": (-13525000, 4660000, -13523000, 4662000),
    "val_nashville": (-9661500, 4322000, -9659500, 4324000),
}

TEST_BOLGESI_BBOX: tuple[int, int, int, int] = (-13634500, 4546000, -13632500, 4548000)


def usgs_url_olustur(bbox: tuple[int, int, int, int], boyut: int = 2048) -> str:
    x1, y1, x2, y2 = bbox
    return (
        "https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/export"
        f"?bbox={x1},{y1},{x2},{y2}"
        f"&bboxSR=3857&imageSR=3857&size={boyut},{boyut}&format=jpg&f=image"
    )


USGS_ORTOFOTO_URL = usgs_url_olustur(TEST_BOLGESI_BBOX, 2048)


def usgs_bolge_indir(
    bbox: tuple[int, int, int, int],
    hedef_yol: Path,
    boyut: int = 2048,
    zaman_asimi: int = 60,
) -> bool:
    """Belirtilen EPSG:3857 bbox için USGS Public Domain ortofoto indirir."""
    if hedef_yol.is_file():
        return True
    hedef_yol.parent.mkdir(parents=True, exist_ok=True)
    url = usgs_url_olustur(bbox, boyut=boyut)
    istek = urllib.request.Request(url, headers={"User-Agent": "t3gc-edge-geoloc/2.0"})
    try:
        with urllib.request.urlopen(istek, timeout=zaman_asimi) as yanit:
            veri = yanit.read()
        dizi = np.frombuffer(veri, dtype=np.uint8)
        goruntu = cv2.imdecode(dizi, cv2.IMREAD_COLOR)
        if goruntu is None or goruntu.shape[0] < 1024 or goruntu.shape[1] < 1024:
            return False
        if float(np.std(goruntu)) < 10.0:
            return False
        cv2.imwrite(str(hedef_yol), goruntu, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
        return True
    except Exception as hata:
        print(f"USGS bölge indirilemedi ({hedef_yol.name}: {hata})")
        return False


def usgs_harita_indir(hedef_yol: Path, zaman_asimi: int = 45) -> bool:
    """Test/demo bölgesi USGS Public Domain ortofotosunu indirir."""
    return usgs_bolge_indir(TEST_BOLGESI_BBOX, hedef_yol, boyut=2048, zaman_asimi=zaman_asimi)


def coklu_bolge_indir(kok_dizin: Path, bolgeler: dict[str, tuple[int, int, int, int]], boyut: int = 2048) -> list[Path]:
    """Birden çok USGS bölgesini paralel indirir ve başarılı dosya yollarını döndürür."""
    kok_dizin.mkdir(parents=True, exist_ok=True)

    def _indir(oge: tuple[str, tuple[int, int, int, int]]) -> Path | None:
        ad, bbox = oge
        yol = kok_dizin / f"{ad}.jpg"
        return yol if usgs_bolge_indir(bbox, yol, boyut=boyut) else None

    with ThreadPoolExecutor(max_workers=6) as havuz:
        sonuclar = list(havuz.map(_indir, bolgeler.items()))
    return [yol for yol in sonuclar if yol is not None]


def sentetik_ortofoto_uret(hedef_yol: Path, boyut: int = 2048, tohum: int = 2026) -> Path:
    """Çevrimdışı geliştirme için zengin yol, kavşak, bina, tarla ve nehir dokulu sentetik harita."""
    rng = np.random.default_rng(tohum)
    taban = np.zeros((boyut, boyut, 3), dtype=np.float32)
    taban[:, :] = np.array([78, 108, 92], dtype=np.float32)
    for olcek, agirlik in ((16, 28.0), (64, 22.0), (256, 14.0), (512, 8.0)):
        gurultu = rng.normal(0.0, 1.0, size=(olcek, olcek, 3)).astype(np.float32)
        buyuk = cv2.resize(gurultu, (boyut, boyut), interpolation=cv2.INTER_CUBIC)
        taban += buyuk * agirlik
    harita = np.clip(taban, 20, 235).astype(np.uint8)

    for _ in range(45):
        x, y = int(rng.integers(0, boyut - 260)), int(rng.integers(0, boyut - 260))
        w, h = int(rng.integers(120, 320)), int(rng.integers(120, 320))
        renk = tuple(int(c) for c in rng.integers([50, 85, 65], [135, 165, 155]))
        cv2.rectangle(harita, (x, y), (x + w, y + h), renk, -1)
        cv2.rectangle(harita, (x, y), (x + w, y + h), (60, 75, 65), 2)

    nehir_pts = [
        [int(i * (boyut / 39.0)), int(boyut * 0.62 + 160 * math.sin(i * 0.28) + 60 * math.cos(i * 0.7))]
        for i in range(40)
    ]
    cv2.polylines(harita, [np.array(nehir_pts, dtype=np.int32)], False, (145, 112, 68), 46, cv2.LINE_AA)
    cv2.polylines(harita, [np.array(nehir_pts, dtype=np.int32)], False, (165, 130, 82), 26, cv2.LINE_AA)

    for _ in range(28):
        kalinlik = int(rng.integers(10, 26))
        if bool(rng.integers(0, 2)):
            y1 = int(rng.integers(80, boyut - 80))
            y2 = int(np.clip(y1 + rng.integers(-220, 220), 60, boyut - 60))
            cv2.line(harita, (0, y1), (boyut, y2), (105, 108, 112), kalinlik, cv2.LINE_AA)
        else:
            x1 = int(rng.integers(80, boyut - 80))
            x2 = int(np.clip(x1 + rng.integers(-220, 220), 60, boyut - 60))
            cv2.line(harita, (x1, 0), (x2, boyut), (105, 108, 112), kalinlik, cv2.LINE_AA)

    for _ in range(520):
        cx, cy = int(rng.integers(60, boyut - 60)), int(rng.integers(60, boyut - 60))
        bw, bh = int(rng.integers(22, 85)), int(rng.integers(18, 72))
        kutu = cv2.boxPoints(((cx, cy), (bw, bh), float(rng.uniform(0, 180)))).astype(np.int32)
        cv2.fillConvexPoly(harita, kutu + np.array([[6, 6]], dtype=np.int32), (42, 48, 45), cv2.LINE_AA)
        renk = [(95, 112, 175), (160, 165, 172), (125, 138, 152), (88, 122, 162), (185, 190, 195)][int(rng.integers(0, 5))]
        cv2.fillConvexPoly(harita, kutu, renk, cv2.LINE_AA)

    hedef_yol.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(hedef_yol), harita, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    return hedef_yol


def kamera_gorunumu_uret(
    harita: np.ndarray,
    merkez_x: float,
    merkez_y: float,
    aci_derece: float,
    olcek: float,
    rng: np.random.Generator,
    hedef_boyut: int = 224,
    perspektif_gucu: float = 0.06,
    isik_degisimi: bool = True,
    bulaniklik: bool = True,
) -> np.ndarray:
    """Geniş tampon kırpımıyla siyah köşesiz 0–360° dönmüş, ölçekli ve perspektifli kamera karesi üretir."""
    h, w = harita.shape[:2]
    kirp = int(round(hedef_boyut / olcek))
    tampon = int(math.ceil(kirp * 1.75))
    if tampon % 2 == 1:
        tampon += 1
    yari = tampon // 2

    x1, y1 = int(round(merkez_x)) - yari, int(round(merkez_y)) - yari
    x2, y2 = x1 + tampon, y1 + tampon

    yama = harita[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        yama = cv2.copyMakeBorder(
            yama, max(0, -y1), max(0, y2 - h), max(0, -x1), max(0, x2 - w), cv2.BORDER_REFLECT_101
        )

    M = cv2.getRotationMatrix2D((tampon * 0.5, tampon * 0.5), aci_derece, 1.0)
    donmus = cv2.warpAffine(yama, M, (tampon, tampon), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    cx, cy, r = tampon * 0.5, tampon * 0.5, kirp * 0.5
    src_pts = np.array(
        [[cx - r, cy - r], [cx + r, cy - r], [cx + r, cy + r], [cx - r, cy + r]],
        dtype=np.float32,
    )
    if perspektif_gucu > 0:
        src_pts = src_pts + rng.uniform(-perspektif_gucu, perspektif_gucu, size=(4, 2)).astype(np.float32) * kirp
    dst_pts = np.array(
        [[0, 0], [hedef_boyut - 1, 0], [hedef_boyut - 1, hedef_boyut - 1], [0, hedef_boyut - 1]],
        dtype=np.float32,
    )
    P = cv2.getPerspectiveTransform(src_pts, dst_pts)
    gorunum = cv2.warpPerspective(
        donmus, P, (hedef_boyut, hedef_boyut), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )

    if isik_degisimi:
        kontrast = float(rng.uniform(0.82, 1.18))
        parlaklik = float(rng.uniform(-18.0, 18.0))
        gorunum = np.clip(gorunum.astype(np.float32) * kontrast + parlaklik, 0, 255).astype(np.uint8)

    if bulaniklik and rng.random() < 0.45:
        sigma = float(rng.uniform(0.4, 1.1))
        gorunum = cv2.GaussianBlur(gorunum, (3, 3), sigma)

    return gorunum


def mat_baski_kamera_bozulmasi(bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sim-to-Real: Mat kâğıt baskı + elde tutulan USB kamera ortam bozulmaları (gölge, beyaz dengesi, hareket)."""
    img = bgr.astype(np.float32)
    h, w = img.shape[:2]

    # 1) Beyaz dengesi / oda ışığı renk sıcaklığı kayması
    if rng.random() < 0.75:
        img = img * rng.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)

    # 2) Mat baskı doygunluk & gamma kayması (kağıt baskıda kontrast/doygunluk düşebilir)
    if rng.random() < 0.65:
        gri = np.mean(img, axis=2, keepdims=True)
        doygunluk = float(rng.uniform(0.70, 1.15))
        img = gri + doygunluk * (img - gri)
    if rng.random() < 0.55:
        gamma = float(rng.uniform(0.78, 1.28))
        img = 255.0 * np.power(np.clip(img / 255.0, 1e-4, 1.0), gamma)

    # 3) Düzensiz aydınlatma / el gölgesi eğimi (linear illumination ramp)
    if rng.random() < 0.50:
        aci = float(rng.uniform(0.0, 2.0 * math.pi))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xx = (xx / w) - 0.5
        yy = (yy / h) - 0.5
        egim = xx * math.cos(aci) + yy * math.sin(aci)
        guc = float(rng.uniform(0.12, 0.32))
        maske = np.clip(1.0 + guc * egim, 0.65, 1.30)[..., None]
        img = img * maske

    # 4) Hafif hareket bulanıklığı (elde gezdiren kamera)
    if rng.random() < 0.25:
        k = int(rng.choice([3, 5]))
        cekirdek = np.zeros((k, k), dtype=np.float32)
        if rng.random() < 0.5:
            cekirdek[k // 2, :] = 1.0 / k
        else:
            cekirdek[:, k // 2] = 1.0 / k
        img = cv2.filter2D(img, -1, cekirdek)

    # 5) Sensör gürültüsü
    if rng.random() < 0.45:
        img = img + rng.normal(0.0, float(rng.uniform(1.5, 6.0)), size=img.shape).astype(np.float32)

    # 6) Küçük yerel tıkanma / parlama (Random Erasing)
    if rng.random() < 0.20:
        ew = int(rng.integers(16, 44))
        eh = int(rng.integers(16, 44))
        ex = int(rng.integers(0, w - ew))
        ey = int(rng.integers(0, h - eh))
        img[ey : ey + eh, ex : ex + ew] = float(rng.uniform(40.0, 210.0))

    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def test_seti_uret(
    harita_yolu: Path,
    test_seti_dizini: Path,
    karo_boyutu: int = 224,
    adim: int = 112,
    tekil_sayisi: int = 100,
    yorunge_sayisi: int = 2,
    yorunge_uzunlugu: int = 30,
    tohum: int = 1337,
    maks_aci_derece: float = 360.0,
) -> dict:
    """Galeri ızgarasıyla çakışmayan, serbest açı/ölçek/kamera bozulmalı bağımsız test seti üretir."""
    harita = cv2.imread(str(harita_yolu), cv2.IMREAD_COLOR)
    if harita is None:
        raise FileNotFoundError(f"Harita okunamadı: {harita_yolu}")

    h, w = harita.shape[:2]
    kenar_bosluk = int(math.ceil(karo_boyutu * 1.15))
    rng = np.random.default_rng(tohum)

    ys = list(range(0, h - karo_boyutu + 1, adim))
    xs = list(range(0, w - karo_boyutu + 1, adim))
    izgara_merkezleri = np.array(
        [(x0 + karo_boyutu * 0.5, y0 + karo_boyutu * 0.5) for y0 in ys for x0 in xs],
        dtype=np.float32,
    )

    goruntu_dizini = test_seti_dizini / "goruntuler"
    goruntu_dizini.mkdir(parents=True, exist_ok=True)
    for eski in goruntu_dizini.glob("*.jpg"):
        eski.unlink()

    kayitlar: list[dict] = []
    sayac = 0

    while len(kayitlar) < tekil_sayisi:
        x = float(rng.uniform(kenar_bosluk, w - kenar_bosluk))
        y = float(rng.uniform(kenar_bosluk, h - kenar_bosluk))
        min_uzaklik = float(np.min(np.linalg.norm(izgara_merkezleri - np.array([x, y]), axis=1)))
        if min_uzaklik < 18.0:
            continue

        aci = float(rng.uniform(0.0, maks_aci_derece))
        olcek = float(rng.uniform(0.85, 1.18))
        yama = kamera_gorunumu_uret(harita, x, y, aci, olcek, rng, hedef_boyut=karo_boyutu)
        sayac += 1
        dosya_adi = f"sorgu_{sayac:04d}.jpg"
        cv2.imwrite(str(goruntu_dizini / dosya_adi), yama, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        kayitlar.append(
            {
                "dosya": dosya_adi,
                "x": round(x, 2),
                "y": round(y, 2),
                "aci_derece": round(aci, 2),
                "olcek": round(olcek, 3),
                "yore_id": "tekil",
                "sira_id": 0,
            }
        )

    for y_idx in range(1, yorunge_sayisi + 1):
        cx = w * (0.46 if y_idx == 1 else 0.54)
        cy = h * (0.48 if y_idx == 1 else 0.52)
        rx = (w * 0.5 - kenar_bosluk - 40) * 0.78
        ry = (h * 0.5 - kenar_bosluk - 40) * 0.78
        faz = float(rng.uniform(0.0, 2.0 * math.pi))
        baslangic_aci = float(rng.uniform(0.0, maks_aci_derece))

        for adim_i in range(yorunge_uzunlugu):
            t = faz + (adim_i / max(yorunge_uzunlugu, 1)) * 1.45 * math.pi
            x = float(np.clip(cx + rx * math.cos(t), kenar_bosluk, w - kenar_bosluk))
            y = float(np.clip(cy + ry * math.sin(t * (1.0 if y_idx == 1 else 1.5)), kenar_bosluk, h - kenar_bosluk))
            aci = float((baslangic_aci + adim_i * 6.0) % max(maks_aci_derece, 1.0)) if maks_aci_derece > 0 else 0.0
            olcek = float(np.clip(1.0 + 0.10 * math.sin(t * 2.0) + rng.normal(0.0, 0.02), 0.85, 1.18))
            yama = kamera_gorunumu_uret(harita, x, y, aci, olcek, rng, hedef_boyut=karo_boyutu)
            sayac += 1
            dosya_adi = f"yorunge_{y_idx:02d}_{adim_i:03d}.jpg"
            cv2.imwrite(str(goruntu_dizini / dosya_adi), yama, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            kayitlar.append(
                {
                    "dosya": dosya_adi,
                    "x": round(x, 2),
                    "y": round(y, 2),
                    "aci_derece": round(aci, 2),
                    "olcek": round(olcek, 3),
                    "yore_id": f"yorunge_{y_idx:02d}",
                    "sira_id": adim_i,
                }
            )

    etiket_csv = test_seti_dizini / "etiketler.csv"
    with open(etiket_csv, "w", encoding="utf-8", newline="") as f:
        yazici = csv.DictWriter(f, fieldnames=["dosya", "x", "y", "aci_derece", "olcek", "yore_id", "sira_id"])
        yazici.writeheader()
        yazici.writerows(kayitlar)

    return {
        "harita": str(harita_yolu),
        "test_seti": str(test_seti_dizini),
        "toplam_ornek": len(kayitlar),
        "tekil_sayisi": tekil_sayisi,
        "yorunge_sayisi": yorunge_sayisi,
        "yorunge_uzunlugu": yorunge_uzunlugu,
        "maks_aci_derece": maks_aci_derece,
    }


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="Uydu haritası indirir ve sızıntısız test-seti üretir.")
    ayristirici.add_argument("--harita", type=Path, default=Path("docs/uydu_haritasi.jpg"))
    ayristirici.add_argument("--test-seti", type=Path, default=Path("test-seti"))
    ayristirici.add_argument("--sentetik-zorla", action="store_true")
    ayristirici.add_argument("--tekil-sayisi", type=int, default=100)
    ayristirici.add_argument("--yorunge-sayisi", type=int, default=2)
    ayristirici.add_argument("--yorunge-uzunlugu", type=int, default=30)
    ayristirici.add_argument("--maks-aci", type=float, default=360.0)
    ayristirici.add_argument("--tohum", type=int, default=1337)
    ayarlar = ayristirici.parse_args()

    harita_kaynagi = "mevcut"
    if not ayarlar.harita.is_file():
        if (not ayarlar.sentetik_zorla) and usgs_harita_indir(ayarlar.harita):
            harita_kaynagi = "usgs_public_domain_ortofoto"
        else:
            sentetik_ortofoto_uret(ayarlar.harita)
            harita_kaynagi = "sentetik_ortofoto"

    ozet = test_seti_uret(
        harita_yolu=ayarlar.harita,
        test_seti_dizini=ayarlar.test_seti,
        tekil_sayisi=ayarlar.tekil_sayisi,
        yorunge_sayisi=ayarlar.yorunge_sayisi,
        yorunge_uzunlugu=ayarlar.yorunge_uzunlugu,
        tohum=ayarlar.tohum,
        maks_aci_derece=ayarlar.maks_aci,
    )
    ozet["harita_kaynagi"] = harita_kaynagi
    print(json.dumps(ozet, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
