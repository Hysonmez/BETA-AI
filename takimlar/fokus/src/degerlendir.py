#!/usr/bin/env python3
"""T3 Gemstone Challenge Edge AI — Çevrimdışı değerlendirme ve sonuc.json üreticisi."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parent.parent
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from src.cikarim import GoruntuKodlayici
from src.eslestirme import HaritaIndeksi
from src.zamansal_filtre import ZamansalKonumFiltresi


def etiketleri_yukle(etiket_csv: Path) -> list[dict]:
    if not etiket_csv.is_file():
        raise FileNotFoundError(f"Test etiket dosyası bulunamadı: {etiket_csv}")
    satirlar: list[dict] = []
    with open(etiket_csv, "r", encoding="utf-8", newline="") as dosya:
        okuyucu = csv.DictReader(dosya)
        for satir in okuyucu:
            satirlar.append(
                {
                    "dosya": satir["dosya"].strip(),
                    "x": float(satir["x"]),
                    "y": float(satir["y"]),
                    "aci_derece": float(satir.get("aci_derece", 0.0)),
                    "olcek": float(satir.get("olcek", 1.0)),
                    "yore_id": satir.get("yore_id", "tekil").strip() or "tekil",
                    "sira_id": int(satir.get("sira_id", 0)),
                }
            )
    if not satirlar:
        raise ValueError(f"Etiket dosyası boş: {etiket_csv}")
    return satirlar


def degerlendir(
    model_yolu: Path,
    indeks_yolu: Path,
    test_seti_dizini: Path,
    sonuc_yolu: Path,
    artefakt_dizini: Path | None = None,
    tahminler_yolu: Path | None = None,
    yaricap_px: float = 112.0,
    sadece_cpu: bool = False,
) -> dict:
    etiketler = etiketleri_yukle(test_seti_dizini / "etiketler.csv")
    goruntu_kok = test_seti_dizini / "goruntuler"

    indeks = HaritaIndeksi.yukle(indeks_yolu)
    kodlayici = GoruntuKodlayici(
        onnx_yolu=model_yolu,
        artefakt_dizini=artefakt_dizini,
        sadece_cpu=sadece_cpu,
        girdi_boyutu=indeks.karo_boyutu,
    )
    kodlayici.isin(tekrar=5)

    # Test örneklerini önce belleğe okuyup I/O süresini gerçek çıkarım gecikmesinden ayır
    ornekler: list[tuple[dict, np.ndarray]] = []
    for kayit in etiketler:
        yol = goruntu_kok / kayit["dosya"]
        bgr = cv2.imread(str(yol), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Test görüntüsü okunamadı: {yol}")
        ornekler.append((kayit, bgr))

    toplam_gecikme_ms: list[float] = []
    kodlama_gecikme_ms: list[float] = []
    eslestirme_gecikme_ms: list[float] = []

    ham_hatalar: list[float] = []
    top5_hatalar: list[float] = []
    top1_basari = 0
    top5_basari = 0

    # Yörünge bazlı zamansal filtre değerlendirmesi için sonuçları sakla
    vektor_onbellegi: list[tuple[dict, np.ndarray, float, float, float, float]] = []

    for kayit, bgr in ornekler:
        vektor, kod_ms = kodlayici.kodla(bgr)
        eslesme = indeks.eslestir(vektor, top_k=5)
        toplam_ms = kod_ms + eslesme.eslestirme_ms

        kodlama_gecikme_ms.append(kod_ms)
        eslestirme_gecikme_ms.append(eslesme.eslestirme_ms)
        toplam_gecikme_ms.append(toplam_ms)

        gercek_xy = np.array([kayit["x"], kayit["y"]], dtype=np.float32)
        hata_1 = float(math.hypot(eslesme.x - kayit["x"], eslesme.y - kayit["y"]))
        top5_koord = indeks.koordinatlar[eslesme.top_indisler]
        top5_mesafeler = np.linalg.norm(top5_koord - gercek_xy[None, :], axis=1)
        hata_5 = float(np.min(top5_mesafeler))

        ham_hatalar.append(hata_1)
        top5_hatalar.append(hata_5)
        if hata_1 <= yaricap_px:
            top1_basari += 1
        if hata_5 <= yaricap_px:
            top5_basari += 1

        vektor_onbellegi.append((kayit, vektor, eslesme.x, eslesme.y, eslesme.benzerlik, hata_1))

    # Yörünge örneklerinde zamansal filtre kıyası (ablation)
    yorunge_gruplari: dict[str, list[tuple[dict, np.ndarray, float, float, float, float]]] = {}
    for oge in vektor_onbellegi:
        yid = oge[0]["yore_id"]
        if yid != "tekil":
            yorunge_gruplari.setdefault(yid, []).append(oge)

    yorunge_ham_hatalar: list[float] = []
    yorunge_filtre_hatalar: list[float] = []
    yorunge_filtre_basari = 0
    yorunge_ham_basari = 0
    filtre_tahminleri: dict[str, tuple[float, float, float]] = {}

    for yid, ogeler in sorted(yorunge_gruplari.items()):
        ogeler.sort(key=lambda t: t[0]["sira_id"])
        filtre = ZamansalKonumFiltresi(indeks=indeks, sigma_px=max(180.0, indeks.adim * 2.0))
        for kayit, vektor, ham_x, ham_y, _, hata_ham in ogeler:
            f_sonuc = filtre.guncelle(vektor)
            hata_filtre = float(math.hypot(f_sonuc.x - kayit["x"], f_sonuc.y - kayit["y"]))
            yorunge_ham_hatalar.append(hata_ham)
            yorunge_filtre_hatalar.append(hata_filtre)
            if hata_ham <= yaricap_px:
                yorunge_ham_basari += 1
            if hata_filtre <= yaricap_px:
                yorunge_filtre_basari += 1
            filtre_tahminleri[kayit["dosya"]] = (f_sonuc.x, f_sonuc.y, hata_filtre)

    n = len(ornekler)
    recall_1 = top1_basari / n
    recall_5 = top5_basari / n
    ort_gecikme = float(np.mean(toplam_gecikme_ms))
    p95_gecikme = float(np.percentile(toplam_gecikme_ms, 95))
    fps = 1000.0 / ort_gecikme if ort_gecikme > 0 else 0.0

    ek_metrikler: dict[str, float] = {
        "recall_at_5": round(recall_5, 4),
        "ort_hata_px": round(float(np.mean(ham_hatalar)), 2),
        "medyan_hata_px": round(float(np.median(ham_hatalar)), 2),
        "kodlama_ort_ms": round(float(np.mean(kodlama_gecikme_ms)), 3),
        "eslestirme_ort_ms": round(float(np.mean(eslestirme_gecikme_ms)), 3),
        "karo_sayisi": float(indeks.karo_sayisi),
        "yaricap_px": float(yaricap_px),
        "tidl_aktif": 1.0 if kodlayici.aktif_saglayici == "TIDLExecutionProvider" else 0.0,
    }

    if yorunge_filtre_hatalar:
        yn = len(yorunge_filtre_hatalar)
        ek_metrikler["yorunge_ham_recall_at_1"] = round(yorunge_ham_basari / yn, 4)
        ek_metrikler["yorunge_filtreli_recall_at_1"] = round(yorunge_filtre_basari / yn, 4)
        ek_metrikler["yorunge_ham_medyan_hata_px"] = round(float(np.median(yorunge_ham_hatalar)), 2)
        ek_metrikler["yorunge_filtreli_medyan_hata_px"] = round(float(np.median(yorunge_filtre_hatalar)), 2)

    sonuc = {
        "metrik_adi": f"Recall@1 ({int(yaricap_px)}px)",
        "metrik_degeri": round(recall_1, 4),
        "fps": round(fps, 2),
        "gecikme_ort_ms": round(ort_gecikme, 3),
        "gecikme_p95_ms": round(p95_gecikme, 3),
        "ornek_sayisi": n,
        "ek_metrikler": ek_metrikler,
    }

    sonuc_yolu.parent.mkdir(parents=True, exist_ok=True)
    sonuc_yolu.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if tahminler_yolu is not None:
        tahminler_yolu.parent.mkdir(parents=True, exist_ok=True)
        with open(tahminler_yolu, "w", encoding="utf-8", newline="") as f:
            yazici = csv.writer(f)
            yazici.writerow(
                [
                    "dosya",
                    "yore_id",
                    "gercek_x",
                    "gercek_y",
                    "ham_x",
                    "ham_y",
                    "benzerlik",
                    "ham_hata_px",
                    "filtre_x",
                    "filtre_y",
                    "filtre_hata_px",
                ]
            )
            for kayit, _, hx, hy, benz, hh in vektor_onbellegi:
                fx, fy, fh = filtre_tahminleri.get(kayit["dosya"], ("", "", ""))
                yazici.writerow(
                    [
                        kayit["dosya"],
                        kayit["yore_id"],
                        round(kayit["x"], 2),
                        round(kayit["y"], 2),
                        round(hx, 2),
                        round(hy, 2),
                        round(benz, 4),
                        round(hh, 2),
                        round(fx, 2) if fx != "" else "",
                        round(fy, 2) if fy != "" else "",
                        round(fh, 2) if fh != "" else "",
                    ]
                )

    print(f"Aktif sağlayıcı: {kodlayici.aktif_saglayici}")
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))
    return sonuc


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="Çevrimdışı test-seti değerlendirmesi yapar.")
    ayristirici.add_argument("--model", type=Path, default=Path("model/student_geoloc.onnx"))
    ayristirici.add_argument("--indeks", type=Path, default=Path("model/harita_indeksi.npz"))
    ayristirici.add_argument("--artefakt", type=Path, default=Path("model/tidl_artifacts"))
    ayristirici.add_argument("--test-seti", type=Path, default=Path("test-seti"))
    ayristirici.add_argument("--sonuc", type=Path, default=Path("cikti/sonuc.json"))
    ayristirici.add_argument("--tahminler", type=Path, default=None)
    ayristirici.add_argument("--yaricap-px", type=float, default=112.0)
    ayristirici.add_argument("--sadece-cpu", action="store_true")
    ayarlar = ayristirici.parse_args()

    degerlendir(
        model_yolu=ayarlar.model,
        indeks_yolu=ayarlar.indeks,
        test_seti_dizini=ayarlar.test_seti,
        sonuc_yolu=ayarlar.sonuc,
        artefakt_dizini=ayarlar.artefakt,
        tahminler_yolu=ayarlar.tahminler,
        yaricap_px=ayarlar.yaricap_px,
        sadece_cpu=ayarlar.sadece_cpu,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
