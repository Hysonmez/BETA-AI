#!/usr/bin/env python3
"""Yüksek çözünürlüklü uydu/ortofoto haritasını örtüşmeli karolara bölüp .npz indeksi üretir.

Örnek:
    python src/harita_indeksle.py \
        --harita docs/uydu_haritasi.jpg \
        --model model/student_geoloc.onnx \
        --cikti model/harita_indeksi.npz \
        --kalibrasyon-dizini model/kalibrasyon
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parent.parent
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from src.cikarim import GoruntuKodlayici
from src.eslestirme import HaritaIndeksi


def harita_indeksle(
    harita_yolu: Path,
    model_yolu: Path,
    cikti_yolu: Path,
    karo_boyutu: int = 224,
    adim: int = 112,
    artefakt_dizini: Path | None = None,
    sadece_cpu: bool = False,
    kalibrasyon_dizini: Path | None = None,
    kalibrasyon_sayisi: int = 24,
) -> dict:
    harita = cv2.imread(str(harita_yolu), cv2.IMREAD_COLOR)
    if harita is None:
        raise FileNotFoundError(f"Harita görüntüsü okunamadı: {harita_yolu}")

    yukseklik, genislik = harita.shape[:2]
    if yukseklik < karo_boyutu or genislik < karo_boyutu:
        raise ValueError(f"Harita boyutu ({genislik}x{yukseklik}) karo boyutundan ({karo_boyutu}) küçük.")

    kodlayici = GoruntuKodlayici(
        onnx_yolu=model_yolu,
        artefakt_dizini=artefakt_dizini,
        sadece_cpu=sadece_cpu,
        girdi_boyutu=karo_boyutu,
    )
    kodlayici.isin(3)

    ys = list(range(0, yukseklik - karo_boyutu + 1, adim))
    xs = list(range(0, genislik - karo_boyutu + 1, adim))
    # Sağ ve alt kenarları da tam kapsa
    if ys[-1] != yukseklik - karo_boyutu:
        ys.append(yukseklik - karo_boyutu)
    if xs[-1] != genislik - karo_boyutu:
        xs.append(genislik - karo_boyutu)

    vektorler: list[np.ndarray] = []
    koordinatlar: list[tuple[float, float]] = []
    karo_goruntuleri: list[np.ndarray] = []

    t0 = time.perf_counter()
    for y0 in ys:
        for x0 in xs:
            yama = harita[y0 : y0 + karo_boyutu, x0 : x0 + karo_boyutu]
            vektor, _ = kodlayici.kodla(yama)
            vektorler.append(vektor)
            koordinatlar.append((x0 + karo_boyutu * 0.5, y0 + karo_boyutu * 0.5))
            if kalibrasyon_dizini is not None:
                karo_goruntuleri.append(yama)
    sure_sn = time.perf_counter() - t0

    indeks = HaritaIndeksi(
        vektorler=np.stack(vektorler, axis=0),
        koordinatlar=np.array(koordinatlar, dtype=np.float32),
        karo_boyutu=karo_boyutu,
        adim=adim,
        harita_genislik=genislik,
        harita_yukseklik=yukseklik,
        harita_adi=harita_yolu.stem,
    )
    indeks.kaydet(cikti_yolu)

    # TIDL INT8 kalibrasyonu için haritadan eşit aralıklı (test-seti dışı) yamalar kaydet
    kaydedilen_kalibrasyon = 0
    if kalibrasyon_dizini is not None and karo_goruntuleri:
        kalibrasyon_dizini.mkdir(parents=True, exist_ok=True)
        for eski in kalibrasyon_dizini.glob("kal_*.jpg"):
            eski.unlink()
        secilenler = np.linspace(0, len(karo_goruntuleri) - 1, min(kalibrasyon_sayisi, len(karo_goruntuleri)), dtype=int)
        for sira, idx in enumerate(secilenler):
            cv2.imwrite(
                str(kalibrasyon_dizini / f"kal_{sira:03d}.jpg"),
                karo_goruntuleri[int(idx)],
                [int(cv2.IMWRITE_JPEG_QUALITY), 92],
            )
            kaydedilen_kalibrasyon += 1

    return {
        "harita": str(harita_yolu),
        "harita_boyutu": [genislik, yukseklik],
        "karo_boyutu": karo_boyutu,
        "adim": adim,
        "karo_sayisi": indeks.karo_sayisi,
        "vektor_boyutu": indeks.vektor_boyutu,
        "indeks_boyutu_kb": round(cikti_yolu.stat().st_size / 1024.0, 2),
        "saglayici": kodlayici.aktif_saglayici,
        "indeksleme_suresi_sn": round(sure_sn, 2),
        "kalibrasyon_yama_sayisi": kaydedilen_kalibrasyon,
    }


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="Uydu haritasından çevrimdışı .npz indeksi üretir.")
    ayristirici.add_argument("--harita", type=Path, required=True)
    ayristirici.add_argument("--model", type=Path, default=Path("model/student_geoloc.onnx"))
    ayristirici.add_argument("--artefakt", type=Path, default=Path("model/tidl_artifacts"))
    ayristirici.add_argument("--cikti", type=Path, default=Path("model/harita_indeksi.npz"))
    ayristirici.add_argument("--karo-boyutu", type=int, default=224)
    ayristirici.add_argument("--adim", type=int, default=112)
    ayristirici.add_argument("--sadece-cpu", action="store_true")
    ayristirici.add_argument("--kalibrasyon-dizini", type=Path, default=None)
    ayristirici.add_argument("--kalibrasyon-sayisi", type=int, default=24)
    ayarlar = ayristirici.parse_args()

    ozet = harita_indeksle(
        harita_yolu=ayarlar.harita,
        model_yolu=ayarlar.model,
        cikti_yolu=ayarlar.cikti,
        karo_boyutu=ayarlar.karo_boyutu,
        adim=ayarlar.adim,
        artefakt_dizini=ayarlar.artefakt,
        sadece_cpu=ayarlar.sadece_cpu,
        kalibrasyon_dizini=ayarlar.kalibrasyon_dizini,
        kalibrasyon_sayisi=ayarlar.kalibrasyon_sayisi,
    )
    print(json.dumps(ozet, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
