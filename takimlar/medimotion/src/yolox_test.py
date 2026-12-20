"""YOLOX-Nano-Lite modelini O1 üzerinde CPU ve TIDL ile gerçek yol görüntülerinde ölç."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from yolox_algilayici import ARAC_SINIFLARI, YoloxAlgilayici, cv2, Image, gorsel_oku, model_yollari_coz

VARSAYILAN_MODEL = Path("/opt/model_zoo/ONR-OD-8200-yolox-nano-lite-mmdet-coco-416x416")
GORUNTU_UZANTILARI = {".jpg", ".jpeg", ".png", ".bmp"}


def yuzdelik_95(degerler: list[float]) -> float:
    if len(degerler) == 1:
        return degerler[0]
    sirali = sorted(degerler)
    konum = 0.95 * (len(sirali) - 1)
    alt = int(konum)
    ust = min(alt + 1, len(sirali) - 1)
    oran = konum - alt
    return sirali[alt] * (1.0 - oran) + sirali[ust] * oran


def gorselleri_topla(hedef: Path) -> list[Path]:
    if hedef.is_file():
        return [hedef]
    if hedef.is_dir():
        dosyalar = sorted(
            yol for yol in hedef.iterdir()
            if yol.is_file() and yol.suffix.lower() in GORUNTU_UZANTILARI
        )
        if not dosyalar:
            raise FileNotFoundError(f"Klasörde görüntü bulunamadı: {hedef}")
        return dosyalar
    raise FileNotFoundError(f"Görüntü yolu bulunamadı: {hedef}")


def kutulari_ciz(gorsel_yolu: Path, tespitler: list[dict[str, Any]], cikti_yolu: Path) -> None:
    cikti_yolu.parent.mkdir(parents=True, exist_ok=True)
    if cv2 is not None:
        kare = cv2.imread(str(gorsel_yolu), cv2.IMREAD_COLOR)
        if kare is None:
            return
        for t in tespitler:
            x1, y1, x2, y2 = (int(round(v)) for v in t["kutu"])
            renk = (90, 210, 0) if t["sinif"] in ARAC_SINIFLARI else (0, 165, 255)
            cv2.rectangle(kare, (x1, y1), (x2, y2), renk, 2)
            etiket = f"{t['sinif']} {t['skor']:.2f}"
            cv2.putText(kare, etiket, (x1 + 3, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, renk, 1)
        cv2.imwrite(str(cikti_yolu), kare)
        return

    if Image is not None:
        from PIL import ImageDraw
        with Image.open(gorsel_yolu) as ham:
            im = ham.convert("RGB")
        cizim = ImageDraw.Draw(im)
        for t in tespitler:
            x1, y1, x2, y2 = t["kutu"]
            renk = (0, 210, 90) if t["sinif"] in ARAC_SINIFLARI else (255, 165, 0)
            cizim.rectangle(((x1, y1), (x2, y2)), outline=renk, width=2)
            cizim.text((x1 + 3, max(0.0, y1 - 12)), f"{t['sinif']} {t['skor']:.2f}", fill=renk)
        im.save(cikti_yolu)


def motor_benchmark(
    algilayici: YoloxAlgilayici,
    gorsel_yolu: Path,
    skor_esigi: float,
    isinma: int,
    tekrar: int,
) -> dict[str, Any]:
    kare, renk_duzeni = gorsel_oku(gorsel_yolu)

    for _ in range(isinma):
        algilayici.tahmin_et(kare, skor_esigi=skor_esigi, renk_duzeni=renk_duzeni)

    cikarim_ms: list[float] = []
    toplam_ms: list[float] = []
    tidl_alt_ms: list[float] = []
    son_cikti: dict[str, Any] | None = None

    for _ in range(tekrar):
        sonuc = algilayici.tahmin_et(kare, skor_esigi=skor_esigi, renk_duzeni=renk_duzeni)
        cikarim_ms.append(sonuc["cikarim_ms"])
        toplam_ms.append(sonuc["toplam_ms"])
        if sonuc["tidl"] is not None:
            tidl_alt_ms.append(sonuc["tidl"]["tidl_islem_ns"] / 1e6)
        son_cikti = sonuc

    rapor: dict[str, Any] = {
        "saglayicilar": algilayici.session.get_providers(),
        "isinma": isinma,
        "tekrar": tekrar,
        "cikarim_medyan_ms": round(statistics.median(cikarim_ms), 3),
        "cikarim_p95_ms": round(yuzdelik_95(cikarim_ms), 3),
        "uc_uca_medyan_ms": round(statistics.median(toplam_ms), 3),
        "uc_uca_p95_ms": round(yuzdelik_95(toplam_ms), 3),
        "arac_sayisi": son_cikti["arac_sayisi"] if son_cikti else 0,
        "tespitler": son_cikti["tespitler"] if son_cikti else [],
    }
    if tidl_alt_ms:
        rapor["tidl_alt_grafik_medyan_ms"] = round(statistics.median(tidl_alt_ms), 3)
        rapor["tidl_alt_grafik_p95_ms"] = round(yuzdelik_95(tidl_alt_ms), 3)
        rapor["tidl_alt_grafik_sayisi"] = son_cikti["tidl"]["alt_grafik_sayisi"] if son_cikti else 0
    return rapor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=VARSAYILAN_MODEL)
    parser.add_argument("--gorsel", type=Path, required=True, help="Görüntü dosyası veya klasörü")
    parser.add_argument("--esik", type=float, default=0.30)
    parser.add_argument("--isinma", type=int, default=5)
    parser.add_argument("--tekrar", type=int, default=30)
    parser.add_argument("--motor", choices=["ikisi", "tidl", "cpu"], default="ikisi")
    parser.add_argument("--ciz-dizin", type=Path, default=None)
    parser.add_argument("--cikti", type=Path, default=None)
    args = parser.parse_args()

    ayarlar = model_yollari_coz(args.model_dir)
    gorseller = gorselleri_topla(args.gorsel)

    motorlar = ["cpu", "tidl"] if args.motor == "ikisi" else [args.motor]
    algilayicilar: dict[str, YoloxAlgilayici] = {}
    for motor in motorlar:
        algilayicilar[motor] = YoloxAlgilayici(
            model_yolu=ayarlar["model_yolu"],
            artifacts_dizini=ayarlar["artifacts_dizini"],
            tidl=(motor == "tidl"),
            reverse_channels=ayarlar["reverse_channels"],
            pad_degeri=ayarlar["pad_degeri"],
            siniflar=ayarlar["siniflar"],
        )

    tarama: list[dict[str, Any]] = []
    birincil_motor = "tidl" if "tidl" in algilayicilar else motorlar[0]
    for yol in gorseller:
        sonuc = algilayicilar[birincil_motor].tahmin_et(yol, skor_esigi=args.esik)
        tarama.append({
            "dosya": yol.name,
            "boyut": sonuc["goruntu_boyutu"],
            "arac_sayisi": sonuc["arac_sayisi"],
            "toplam_tespit": len(sonuc["tespitler"]),
            "en_iyi_tespitler": sonuc["tespitler"][:5],
        })
        if args.ciz_dizin is not None:
            kutulari_ciz(yol, sonuc["tespitler"], args.ciz_dizin / f"out_{yol.name}")

    hedef_kayit = max(tarama, key=lambda x: (x["arac_sayisi"], x["toplam_tespit"]))
    benchmark_gorseli = next(y for y in gorseller if y.name == hedef_kayit["dosya"])

    benchmark_sonuclari: dict[str, Any] = {}
    for motor, alg in algilayicilar.items():
        benchmark_sonuclari[motor] = motor_benchmark(
            alg, benchmark_gorseli, args.esik, args.isinma, args.tekrar
        )

    rapor = {
        "zaman_unix": int(time.time()),
        "model_dizini": str(args.model_dir),
        "benchmark_gorseli": str(benchmark_gorseli),
        "skor_esigi": args.esik,
        "tarama_ozeti": tarama,
        "benchmark": benchmark_sonuclari,
    }

    metin = json.dumps(rapor, indent=2, ensure_ascii=False)
    if args.cikti is not None:
        args.cikti.parent.mkdir(parents=True, exist_ok=True)
        args.cikti.write_text(metin, encoding="utf-8")
    print(metin)


if __name__ == "__main__":
    main()
