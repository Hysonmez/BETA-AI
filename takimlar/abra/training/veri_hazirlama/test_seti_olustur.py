#!/usr/bin/env python3
"""Doğrulama bölümünden ayrı bir segmentasyon örneklemi oluşturur.

Yarışma için 014 numaralı kampüs kaydını kullandık. Bu betik doğrulama
bölümündeki görüntüleri seçer, eğitim ve TIDL kalibrasyon karelerini dışarıda tutar.

Betik çıktı dizinindeki goruntuler/ ve maskeler/ klasörlerini yeniden oluşturur.
Varsayılan yollar takımın test-seti/ klasörü ve docs/test_seti_kaynaklari.csv dosyasıdır.
Mevcut verileri korumak için ayrı yollar kullanın.

  python3 training/veri_hazirlama/test_seti_olustur.py --veri /yol/veri_seti --cikti ornek/set --kaynaklar ornek/kaynaklar.csv

OpenCV yüz filtresinden sonra önizlemeleri kontrol edin. Gerektiğinde --cikar
ile dışarıda kalacak karelerin adlarını virgülle ayırarak belirtin.
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

SINIFLAR = ["yaya_zemini", "arac_yolu", "dogal_zemin", "su_camur",
            "kaldirim_kenari_basamak", "cukur", "engel", "gokyuzu_diger"]
LISANS = {"sanpo": "CC BY 4.0", "goose": "CC BY-SA 4.0", "rtk": "CC BY 4.0", "dnit": "CC BY 4.0",
          "kampus": "MIT (takımın kendi kaydı)"}
# Kaynak başına örnek sayısı (toplam 500).
VARSAYILAN_KOTA = {"kampus": 20, "dnit": 60, "rtk": 60, "goose": 150, "sanpo": 210}
UZUN_KENAR = 1280          # daha büyük kareler bu boyuta küçültülür (maske en yakın komşu ile)


def liste_oku(yol: Path) -> list[tuple[str, str]]:
    satirlar = []
    for s in yol.read_text(encoding="utf-8").splitlines():
        p = s.split()
        if len(p) >= 2:
            satirlar.append((p[0], p[1]))
    return satirlar


def yuz_var(dedektorler, bgr: np.ndarray) -> bool:
    gri = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    olcek = 960.0 / max(gri.shape)
    if olcek < 1.0:
        gri = cv2.resize(gri, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
    for d in dedektorler:
        if len(d.detectMultiScale(gri, scaleFactor=1.1, minNeighbors=5, minSize=(18, 18))):
            return True
    return False


def kontak_yaz(kareler: list[tuple[str, np.ndarray]], klasor: Path, sayfa_boyu: int = 30) -> None:
    klasor.mkdir(parents=True, exist_ok=True)
    for s in range(0, len(kareler), sayfa_boyu):
        hucreler = []
        for ad, bgr in kareler[s:s + sayfa_boyu]:
            k = cv2.resize(bgr, (320, int(320 * bgr.shape[0] / bgr.shape[1])))
            k = cv2.copyMakeBorder(k[:240], 0, max(0, 240 - k.shape[0]) + 18, 0, 0, cv2.BORDER_CONSTANT, value=0)
            cv2.putText(k, ad, (4, k.shape[0] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            hucreler.append(k)
        while len(hucreler) % 5:
            hucreler.append(np.zeros_like(hucreler[0]))
        satirlar = [np.hstack(hucreler[i:i + 5]) for i in range(0, len(hucreler), 5)]
        cv2.imwrite(str(klasor / f"kontak_{s // sayfa_boyu + 1:02d}.jpg"), np.vstack(satirlar), [cv2.IMWRITE_JPEG_QUALITY, 80])


def main() -> int:
    takim = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--veri", type=Path, required=True, help="Engelsiz Rota veri setinin kök klasörü (lists/, images/, masks/)")
    ap.add_argument("--cikti", type=Path, default=takim / "test-seti")
    ap.add_argument("--kaynaklar", type=Path, default=takim / "docs" / "test_seti_kaynaklari.csv")
    ap.add_argument("--kontak", type=Path, default=Path("test_seti_kontak"))
    ap.add_argument("--tohum", type=int, default=2026)
    ap.add_argument("--cikar", default="", help="elle çıkarılacak karelerin veri setindeki adları, virgülle")
    ap.add_argument("--yuz-filtresi-yok", action="store_true", help="yüz dedektörünü kapat")
    a = ap.parse_args()

    train = {Path(g).stem for g, _ in liste_oku(a.veri / "lists" / "train.txt")}
    val = liste_oku(a.veri / "lists" / "val.txt")
    cikar = {s.strip() for s in a.cikar.split(",") if s.strip()}
    # TIDL kalibrasyonunda kullanılan 12 val karesi test setine alınmaz
    kalib = takim / "training" / "tidl_derleme" / "kalibrasyon_listesi.txt"
    if kalib.is_file():
        cikar |= {s.strip() for s in kalib.read_text(encoding="utf-8").splitlines() if s.strip() and not s.startswith("#")}
    sizan = [g for g, _ in val if Path(g).stem in train]
    if sizan:
        raise SystemExit(f"HATA: val listesinde train'de de olan {len(sizan)} kare var (ör. {sizan[0]})")

    kaynaga_gore: dict[str, list[tuple[str, str]]] = {}
    for g, m in val:
        ad = Path(g).stem
        if ad not in cikar:
            kaynaga_gore.setdefault(ad.split("_")[0], []).append((g, m))

    dedektorler = [] if a.yuz_filtresi_yok else [
        cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / f))
        for f in ("haarcascade_frontalface_default.xml", "haarcascade_profileface.xml")]

    rnd = random.Random(a.tohum)
    secilen = []          # (veri setindeki ad, kaynak, görüntü, maske)
    elenen_yuz = Counter()
    for kaynak, kota in VARSAYILAN_KOTA.items():
        adaylar = sorted(kaynaga_gore.get(kaynak, []))
        rnd.shuffle(adaylar)
        alinan = 0
        for g, m in adaylar:
            if alinan >= kota:
                break
            bgr = cv2.imread(str(a.veri / g), cv2.IMREAD_COLOR)
            maske = cv2.imread(str(a.veri / m), cv2.IMREAD_UNCHANGED)
            if bgr is None or maske is None:
                print(f"UYARI: okunamadı, atlandı: {g}")
                continue
            if maske.ndim == 3:
                maske = maske[..., 0]
            if maske.shape[:2] != bgr.shape[:2]:
                maske = cv2.resize(maske, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
            gecerli = maske[maske != 255]
            if gecerli.size == 0 or int(gecerli.max()) >= len(SINIFLAR):
                print(f"UYARI: maske boş ya da tanımsız sınıf içeriyor, atlandı: {m}")
                continue
            if dedektorler and yuz_var(dedektorler, bgr):
                elenen_yuz[kaynak] += 1
                continue
            secilen.append((Path(g).stem, kaynak, bgr, maske))
            alinan += 1
        print(f"{kaynak:<7} {alinan:>4}/{kota} kare (val'de {len(adaylar)}, yüz yüzünden elenen {elenen_yuz[kaynak]})")

    if a.cikti.exists():
        for alt in ("goruntuler", "maskeler"):
            shutil.rmtree(a.cikti / alt, ignore_errors=True)
    (a.cikti / "goruntuler").mkdir(parents=True, exist_ok=True)
    (a.cikti / "maskeler").mkdir(parents=True, exist_ok=True)
    (a.cikti / "siniflar.txt").write_text("\n".join(SINIFLAR) + "\n", encoding="utf-8")
    a.kaynaklar.parent.mkdir(parents=True, exist_ok=True)

    piksel = np.zeros(len(SINIFLAR), np.int64)
    kontak = []
    with open(a.kaynaklar, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dosya_adi", "veri_setindeki_ad", "kaynak", "lisans", "genislik", "yukseklik"])
        for i, (ad, kaynak, bgr, maske) in enumerate(secilen, 1):
            olcek = UZUN_KENAR / max(bgr.shape[:2])
            if olcek < 1.0:
                boyut = (round(bgr.shape[1] * olcek), round(bgr.shape[0] * olcek))
                bgr = cv2.resize(bgr, boyut, interpolation=cv2.INTER_AREA)
                maske = cv2.resize(maske, boyut, interpolation=cv2.INTER_NEAREST)
            yeni = f"abra_test_{i:03d}"
            cv2.imwrite(str(a.cikti / "goruntuler" / f"{yeni}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(a.cikti / "maskeler" / f"{yeni}.png"), maske.astype(np.uint8))
            w.writerow([yeni, ad, kaynak, LISANS[kaynak], bgr.shape[1], bgr.shape[0]])
            piksel += np.bincount(maske[maske != 255].ravel(), minlength=len(SINIFLAR))[:len(SINIFLAR)]
            kontak.append((f"{yeni} {ad}"[:46], bgr))
    kontak_yaz(kontak, a.kontak)

    print(f"\nToplam {len(secilen)} kare -> {a.cikti}")
    print(f"Kaynak listesi -> {a.kaynaklar}")
    print(f"Elle kontrol için önizleme -> {a.kontak}/ (repoya koymayın)")
    for k, ad in enumerate(SINIFLAR):
        print(f"  {k} {ad:<26} piksel payı %{100 * piksel[k] / max(piksel.sum(), 1):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
