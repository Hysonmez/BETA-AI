"""V19 tespit modelini test-seti üzerinde çalıştırır ve sonuc.json yazar."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

SINIFLAR = ("shaft", "bearing", "washer", "circlip", "cover")
GORUNTU_UZANTILARI = {".jpg", ".jpeg", ".png"}


def kutu_iou(a, b):
    sol = max(a[0], b[0])
    ust = max(a[1], b[1])
    sag = min(a[2], b[2])
    alt = min(a[3], b[3])
    kesisim = max(0.0, sag - sol) * max(0.0, alt - ust)
    birlesim = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - kesisim
    return kesisim / birlesim if birlesim else 0.0


def etiket_oku(yol, genislik, yukseklik):
    kutular = []
    for satir in yol.read_text(encoding="utf-8").splitlines():
        if not satir.strip():
            continue
        sinif, x, y, w, h = satir.split()
        cx, cy, bw, bh = float(x) * genislik, float(y) * yukseklik, float(w) * genislik, float(h) * yukseklik
        kutular.append((SINIFLAR[int(sinif)], [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]))
    return kutular


def esle(etiketler, tahminler, iou_esik=0.5):
    kalan = list(etiketler)
    dogru = 0
    for tahmin in sorted(tahminler, key=lambda kayit: -kayit["confidence"]):
        en_iyi = 0.0
        secilen = None
        for i, (sinif, kutu) in enumerate(kalan):
            if sinif != tahmin["name"]:
                continue
            skor = kutu_iou(tahmin["bbox"], kutu)
            if skor > en_iyi:
                en_iyi = skor
                secilen = i
        if secilen is not None and en_iyi >= iou_esik:
            dogru += 1
            kalan.pop(secilen)
    fazla = len(tahminler) - dogru
    kacan = len(kalan)
    return dogru, fazla, kacan


def _yukle(ad, dosya):
    import importlib.util

    yol = Path(__file__).resolve().parent / "vision" / dosya
    spec = importlib.util.spec_from_file_location(ad, yol)
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def _yerel_olcum():
    return _yukle("gemstone_olcum", "olcum.py")


def o1_uzerinde():
    import platform

    return (
        platform.system() == "Linux"
        and platform.machine() in ("aarch64", "arm64")
        and Path("/opt/t3-edgeai-env").is_file()
    )


def olc(test_seti, model_yolu, esik=0.5):
    import cv2 as cv
    runtime = _yukle("gemstone_runtime", "runtime.py")
    oturum_al = runtime.oturum_al
    tespit = runtime.tespit
    olcum = _yerel_olcum()
    bellek_bayt = olcum.bellek_bayt
    tidl_durumu = olcum.tidl_durumu

    goruntu_kok = test_seti / "goruntuler"
    etiket_kok = test_seti / "etiketler"
    if not goruntu_kok.is_dir() or not etiket_kok.is_dir():
        raise SystemExit("test-seti/goruntuler ve test-seti/etiketler gerekli")
    sinif_yolu = test_seti / "siniflar.txt"
    if sinif_yolu.is_file():
        siniflar = [satir.strip() for satir in sinif_yolu.read_text(encoding="utf-8-sig").splitlines() if satir.strip()]
        if tuple(siniflar) != SINIFLAR:
            raise SystemExit(f"siniflar.txt V19 sırasıyla uyuşmuyor: {siniflar}")
    ornekler = sorted(yol for yol in goruntu_kok.iterdir() if yol.is_file() and yol.suffix.lower() in GORUNTU_UZANTILARI)
    if not ornekler:
        raise SystemExit("test görüntüsü bulunamadı")
    net = oturum_al(str(model_yolu), "cpu")
    dogru = fazla = kacan = 0
    gecikmeler = []
    tahmin_kayit = {}
    for yol in ornekler:
        etiket = etiket_kok / (yol.stem + ".txt")
        if not etiket.is_file():
            raise SystemExit(f"etiket yok: {etiket.name}")
        goruntu = cv.imread(str(yol))
        if goruntu is None:
            raise SystemExit(f"görüntü okunamadı: {yol.name}")
        baslangic = time.perf_counter()
        tahminler = tespit(net, goruntu, esik)
        gecikmeler.append((time.perf_counter() - baslangic) * 1000.0)
        yukseklik, genislik = goruntu.shape[:2]
        d, f, k = esle(etiket_oku(etiket, genislik, yukseklik), tahminler)
        dogru += d
        fazla += f
        kacan += k
        tahmin_kayit[yol.name] = tahminler
    payda = 2 * dogru + fazla + kacan
    f1 = (2 * dogru / payda) if payda else 0.0
    kesinlik = dogru / (dogru + fazla) if (dogru + fazla) else 0.0
    duyarlilik = dogru / (dogru + kacan) if (dogru + kacan) else 0.0
    sirali = sorted(gecikmeler)
    p95_indeks = min(len(sirali) - 1, max(0, int(len(sirali) * 0.95 + 0.999999) - 1))
    ortalama = statistics.fmean(gecikmeler)
    ek = {
        "precision": kesinlik,
        "recall": duyarlilik,
        "dogru": dogru,
        "fazla": fazla,
        "kacan": kacan,
        "iou": 0.5,
        "guven_esigi": esik,
        "kosullu_rulman": 1,
        "o1_olcumu": 1 if o1_uzerinde() else 0,
    }
    ram = bellek_bayt()
    if isinstance(ram, (int, float)) and not isinstance(ram, bool):
        ek["ram_bayt"] = ram
    return {
        "metrik_adi": "f1",
        "metrik_degeri": f1,
        "fps": 1000.0 / ortalama if ortalama else 0.0,
        "gecikme_ort_ms": ortalama,
        "gecikme_p95_ms": sirali[p95_indeks],
        "ornek_sayisi": len(ornekler),
        "ek_metrikler": ek,
    }, tahmin_kayit


def main() -> None:
    ayristirici = argparse.ArgumentParser()
    ayristirici.add_argument("--test-seti", required=True, type=Path)
    ayristirici.add_argument("--model", type=Path, default=KOK / "model" / "v19_best.onnx")
    ayristirici.add_argument("--sonuc", required=True, type=Path)
    ayristirici.add_argument("--esik", type=float, default=0.5)
    argumanlar = ayristirici.parse_args()
    sonuc, tahminler = olc(argumanlar.test_seti, argumanlar.model, argumanlar.esik)
    argumanlar.sonuc.parent.mkdir(parents=True, exist_ok=True)
    argumanlar.sonuc.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (argumanlar.sonuc.parent / "tahminler.json").write_text(
        json.dumps(tahminler, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(sonuc, ensure_ascii=False))


if __name__ == "__main__":
    main()
