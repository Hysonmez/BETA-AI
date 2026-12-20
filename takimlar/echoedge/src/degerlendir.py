"""Şartnameye %100 uyumlu offline değerlendirme betiği (sıfır scipy / sıfır scikit-learn).

`test-seti/` altındaki IMU (`.npz`) ve varsa Ses v2 (`.wav`) örneklerini çalıştırır,
`olcum/calistir.py` şemasına birebir uygun `$CIKTI_DIZINI/sonuc.json` ve ek olarak
`detay_rapor.json` yazar.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cikarim_motoru import ImuModeli, SesModeli
from src.karar_fuzyon import CiftAsamaliDogrulayici, verify_rhythm
from src.ses_onuc import INSAN_ALT_SINIFLARI, SES_V2_SINIFLARI, wav_oku_16k

IMU_ETIKET_MAP = {
    "0": 0,
    "arka_plan": 0,
    "background": 0,
    "1": 1,
    "darbe_vurus": 1,
    "knock": 1,
    "impact": 1,
}

SES_ETIKET_MAP: Dict[str, int] = {}
for _i, _ad in enumerate(SES_V2_SINIFLARI):
    SES_ETIKET_MAP[str(_i)] = _i
    SES_ETIKET_MAP[_ad] = _i


def _makro_f1_hesapla(y_true: List[int], y_pred: List[int], num_classes: int) -> Tuple[float, List[float], List[List[int]]]:
    """Saf NumPy ile sınıf bazlı F1, Makro F1 ve karmaşıklık matrisi hesaplar."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    f1_list: List[float] = []
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(yt, yp):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1

    for c in range(num_classes):
        tp = int(np.sum((yt == c) & (yp == c)))
        fp = int(np.sum((yt != c) & (yp == c)))
        fn = int(np.sum((yt == c) & (yp != c)))
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1_list.append(float(f1))

    return float(np.mean(f1_list)) if f1_list else 0.0, f1_list, cm.tolist()


def _test_listesini_yukle(test_dir: Path) -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]]]:
    imu_ornekler: List[Tuple[Path, int]] = []
    ses_ornekler: List[Tuple[Path, int]] = []
    gorulen_ses: set[Path] = set()

    csv_yolu = test_dir / "etiketler.csv"
    if not csv_yolu.is_file():
        csv_yolu = test_dir / "metadata.csv"

    if csv_yolu.is_file():
        with open(csv_yolu, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                dosya_rel = row.get("dosya") or row.get("filepath") or ""
                if not dosya_rel:
                    continue
                yol = (test_dir / dosya_rel).resolve()
                if not yol.is_file():
                    yol = (test_dir / Path(dosya_rel).name).resolve()
                if not yol.is_file():
                    continue
                kanal = (row.get("kanal") or "").strip().lower()
                if not kanal:
                    kanal = "ses" if yol.suffix.lower() == ".wav" else "imu"
                etiket_raw = str(row.get("etiket") or row.get("label") or "").strip().lower()
                if kanal == "imu" and etiket_raw in IMU_ETIKET_MAP:
                    imu_ornekler.append((yol, IMU_ETIKET_MAP[etiket_raw]))
                elif kanal == "ses" and etiket_raw in SES_ETIKET_MAP:
                    ses_ornekler.append((yol, SES_ETIKET_MAP[etiket_raw]))
                    gorulen_ses.add(yol)

    # test-seti/ses/<sinif_adi>/*.wav alt klasörlerini otomatik tara
    ses_kok = test_dir / "ses"
    if ses_kok.is_dir():
        for sinif_idx, sinif_adi in enumerate(SES_V2_SINIFLARI):
            for wav_yolu in sorted(glob.glob(str(ses_kok / sinif_adi / "*.wav"))):
                p = Path(wav_yolu).resolve()
                if p not in gorulen_ses:
                    ses_ornekler.append((p, sinif_idx))
                    gorulen_ses.add(p)

    return imu_ornekler, ses_ornekler


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemstone Birleşik Ses v2 + IMU v2 Değerlendirme")
    parser.add_argument("--model-dizini", default=str(PROJECT_ROOT / "model"))
    parser.add_argument("--test-seti", default=str(PROJECT_ROOT / "test-seti"))
    parser.add_argument("--sonuc", default="cikti/sonuc.json")
    args = parser.parse_args()

    model_kok = Path(args.model_dizini)
    test_dir = Path(args.test_seti)
    sonuc_yolu = Path(args.sonuc)
    sonuc_yolu.parent.mkdir(parents=True, exist_ok=True)

    imu_ornekler, ses_ornekler = _test_listesini_yukle(test_dir)
    if not imu_ornekler and not ses_ornekler:
        raise RuntimeError(f"Değerlendirilecek geçerli test örneği bulunamadı: {test_dir}")

    imu_model = ImuModeli(
        model_path=model_kok / "imu/seismic_net.onnx",
        frontend_config_path=model_kok / "imu/frontend_config.json",
        artifacts_dir=model_kok / "imu/tidl_artifacts",
    )
    ses_model = SesModeli(
        model_path=model_kok / "ses/gemstone_audio_v2.onnx",
        config_path=model_kok / "ses/config_v2.json",
        artifacts_dir=model_kok / "ses/artifacts",
    )

    ek_metrikler: Dict[str, float] = {
        "ses_tidl_aktif": 1 if "TIDL" in ses_model.provider else 0,
        "imu_tidl_aktif": 1 if "TIDL" in imu_model.provider else 0,
    }
    tum_gecikmeler: List[float] = []
    detay: Dict[str, Any] = {
        "ses_provider": ses_model.provider,
        "imu_provider": imu_model.provider,
    }

    # 1) IMU test kümesi değerlendirmesi
    imu_f1 = None
    imu_sonuclar: List[Tuple[int, float, Dict[str, Any]]] = []
    if imu_ornekler:
        y_true_i: List[int] = []
        y_pred_i: List[int] = []
        i_toplam_ms: List[float] = []
        i_model_ms: List[float] = []
        for yol, etiket in imu_ornekler:
            with np.load(yol) as d:
                acc = np.asarray(d["accel"], dtype=np.float32)
                fs = int(d["fs"]) if "fs" in d else imu_model.target_fs
            out = imu_model.tahmin_et(acc, fs=fs)
            ritim = verify_rhythm(acc, fs=fs)
            imu_sonuclar.append((etiket, float(out["olasilik_darbe"]), ritim))
            y_true_i.append(etiket)
            y_pred_i.append(int(out["sinif_idx"]))
            i_toplam_ms.append(float(out["toplam_ms"]))
            i_model_ms.append(float(out["model_ms"]))
            tum_gecikmeler.append(float(out["toplam_ms"]))

        imu_f1, imu_sinif_f1, imu_cm = _makro_f1_hesapla(y_true_i, y_pred_i, 2)
        ek_metrikler["imu_makro_f1"] = round(imu_f1, 4)
        ek_metrikler["imu_f1_arka_plan"] = round(imu_sinif_f1[0], 4)
        ek_metrikler["imu_f1_darbe_vurus"] = round(imu_sinif_f1[1], 4)
        ek_metrikler["imu_gecikme_ort_ms"] = round(float(np.mean(i_toplam_ms)), 3)
        ek_metrikler["imu_salt_model_ms"] = round(float(np.mean(i_model_ms)), 3)
        ek_metrikler["imu_ornek_sayisi"] = len(y_true_i)
        detay["imu"] = {
            "makro_f1": round(imu_f1, 4),
            "karmasiklik_matrisi": imu_cm,
            "siniflar": ["arka_plan", "darbe_vurus"],
            "ornek_sayisi": len(y_true_i),
        }

    # 2) Ses v2 test kümesi değerlendirmesi (8 sınıf + ikili insan/sıkıntı tespiti)
    ses_f1 = None
    ses_ikili_f1 = None
    ses_sonuclar: List[Tuple[int, Dict[str, Any]]] = []
    if ses_ornekler:
        y_true_s: List[int] = []
        y_pred_s: List[int] = []
        y_true_bin: List[int] = []
        y_pred_bin: List[int] = []
        s_toplam_ms: List[float] = []
        s_model_ms: List[float] = []

        for yol, etiket in ses_ornekler:
            ses = wav_oku_16k(yol)
            out = ses_model.tahmin_et(ses)
            ses_sonuclar.append((etiket, out))
            pred_idx = int(out["sinif_idx"])
            y_true_s.append(etiket)
            y_pred_s.append(pred_idx)
            y_true_bin.append(1 if SES_V2_SINIFLARI[etiket] in INSAN_ALT_SINIFLARI else 0)
            y_pred_bin.append(
                1 if (float(out["dict_olasilik"]["insan_sesi"]) >= 0.50 and not out.get("arkaplan_baskin", False)) else 0
            )
            s_toplam_ms.append(float(out["toplam_ms"]))
            s_model_ms.append(float(out["model_ms"]))
            tum_gecikmeler.append(float(out["toplam_ms"]))

        ses_f1, ses_sinif_f1, ses_cm = _makro_f1_hesapla(y_true_s, y_pred_s, len(SES_V2_SINIFLARI))
        ses_ikili_f1, _, ses_bin_cm = _makro_f1_hesapla(y_true_bin, y_pred_bin, 2)
        ek_metrikler["ses_makro_f1"] = round(ses_f1, 4)
        ek_metrikler["ses_ikili_insan_f1"] = round(ses_ikili_f1, 4)
        # Sürekli dinleyen bir sistemde asıl işletme ölçütleri: insan sesini yakalama ve yanlış alarm oranı
        (_tn, _fp), (_fn, _tp) = ses_bin_cm
        ek_metrikler["ses_insan_yakalama_orani"] = round(_tp / float(_tp + _fn), 4) if (_tp + _fn) else 0.0
        ek_metrikler["ses_yanlis_alarm_orani"] = round(_fp / float(_fp + _tn), 4) if (_fp + _tn) else 0.0
        for idx, ad in enumerate(SES_V2_SINIFLARI):
            ek_metrikler[f"ses_f1_{ad}"] = round(ses_sinif_f1[idx], 4)
        ek_metrikler["ses_gecikme_ort_ms"] = round(float(np.mean(s_toplam_ms)), 3)
        ek_metrikler["ses_salt_model_ms"] = round(float(np.mean(s_model_ms)), 3)
        ek_metrikler["ses_ornek_sayisi"] = len(y_true_s)
        detay["ses"] = {
            "makro_f1": round(ses_f1, 4),
            "ikili_insan_f1": round(ses_ikili_f1, 4),
            "karmasiklik_matrisi": ses_cm,
            "ikili_karmasiklik_matrisi": ses_bin_cm,
            "siniflar": list(SES_V2_SINIFLARI),
            "ornek_sayisi": len(y_true_s),
        }
    else:
        s_toplam_ms = []
        s_model_ms = []
        rng = np.random.default_rng(7)
        for _ in range(3):
            test_ses = rng.normal(0.0, 0.01, size=ses_model.clip_samples).astype(np.float32)
            out = ses_model.tahmin_et(test_ses)
            s_toplam_ms.append(float(out["toplam_ms"]))
            s_model_ms.append(float(out["model_ms"]))
        ek_metrikler["ses_gecikme_ort_ms"] = round(float(np.mean(s_toplam_ms)), 3)
        ek_metrikler["ses_salt_model_ms"] = round(float(np.mean(s_model_ms)), 3)
        ek_metrikler["ses_ornek_sayisi"] = 0
        detay["ses"] = {
            "durum": "test-seti/ses/ altinda etiketli .wav olmadigindan yalnizca hiz/C7x dogrulamasi yapildi",
            "ses_gecikme_ort_ms": ek_metrikler["ses_gecikme_ort_ms"],
        }

    # 3) Eşzamanlı Çift Aşamalı Doğrulama (Ses V2 + IMU) senaryo değerlendirmesi
    if imu_sonuclar and ses_sonuclar:
        ses_pos = [o for et, o in ses_sonuclar if SES_V2_SINIFLARI[et] in INSAN_ALT_SINIFLARI]
        ses_neg = [o for et, o in ses_sonuclar if SES_V2_SINIFLARI[et] not in INSAN_ALT_SINIFLARI]
        imu_pos = [(p, r) for et, p, r in imu_sonuclar if et == 1]
        imu_neg = [(p, r) for et, p, r in imu_sonuclar if et == 0]
        if ses_pos and ses_neg and imu_pos and imu_neg:
            dogrulayici = CiftAsamaliDogrulayici(korelasyon_pencere_sn=0.0)
            y_true_f: List[int] = []
            y_pred_f: List[int] = []
            kadran_ozet = {"pp": 0, "pn": 0, "np": 0, "nn": 0}
            n_q = 40
            for idx in range(n_q):
                sp = ses_pos[idx % len(ses_pos)]
                sn = ses_neg[idx % len(ses_neg)]
                ip_prob, ip_rit = imu_pos[idx % len(imu_pos)]
                in_prob, in_rit = imu_neg[idx % len(imu_neg)]
                ciftler = (
                    (1, sp, ip_prob, ip_rit, "pp"),
                    (0, sp, in_prob, in_rit, "pn"),
                    (0, sn, ip_prob, ip_rit, "np"),
                    (0, sn, in_prob, in_rit, "nn"),
                )
                for hedef, s_out, i_prob, i_rit, key in ciftler:
                    karar = dogrulayici.degerlendir(
                        audio_probs=s_out["dict_olasilik"],
                        imu_prob=i_prob,
                        rhythm_info=i_rit,
                        device_moving=False,
                        audio_hits=None,
                        imu_hits=2,
                        ses_aktif=True,
                        imu_aktif=True,
                        en_yuksek_insan_sinif=str(s_out.get("en_yuksek_insan_sinif", "")),
                        arkaplan_baskin=bool(s_out.get("arkaplan_baskin", False)),
                    )
                    pred = 1 if karar["asama2_onay"] else 0
                    y_true_f.append(hedef)
                    y_pred_f.append(pred)
                    if pred == 1:
                        kadran_ozet[key] += 1

            yt_f = np.asarray(y_true_f, dtype=np.int64)
            yp_f = np.asarray(y_pred_f, dtype=np.int64)
            tp = int(np.sum((yt_f == 1) & (yp_f == 1)))
            fp = int(np.sum((yt_f == 0) & (yp_f == 1)))
            fn = int(np.sum((yt_f == 1) & (yp_f == 0)))
            tn = int(np.sum((yt_f == 0) & (yp_f == 0)))
            prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
            f1_cift = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            far_cift = fp / float(fp + tn) if (fp + tn) > 0 else 0.0

            ek_metrikler["cift_asamali_f1"] = round(float(f1_cift), 4)
            ek_metrikler["cift_asamali_kesinlik"] = round(float(prec), 4)
            ek_metrikler["cift_asamali_duyarlilik"] = round(float(rec), 4)
            ek_metrikler["cift_asamali_yanlis_alarm_orani"] = round(float(far_cift), 4)
            ek_metrikler["cift_asamali_ornek_sayisi"] = int(len(y_true_f))
            detay["cift_asamali_fuzyon"] = {
                "f1": round(float(f1_cift), 4),
                "kesinlik": round(float(prec), 4),
                "duyarlilik": round(float(rec), 4),
                "yanlis_alarm_orani": round(float(far_cift), 4),
                "ornek_sayisi": int(len(y_true_f)),
                "kadran_asama2_onay": kadran_ozet,
            }

    # Ana metrik: iki kanalın da etiketli verisi varsa ağırlıklı ortalama
    if imu_f1 is not None and ses_f1 is not None:
        n_i, n_s = len(imu_ornekler), len(ses_ornekler)
        ana_f1 = (imu_f1 * n_i + ses_f1 * n_s) / float(n_i + n_s)
        toplam_ornek = n_i + n_s
    elif imu_f1 is not None:
        ana_f1 = imu_f1
        toplam_ornek = len(imu_ornekler)
    else:
        ana_f1 = float(ses_f1)
        toplam_ornek = len(ses_ornekler)

    gecikme_ort = float(np.mean(tum_gecikmeler)) if tum_gecikmeler else 0.0
    gecikme_p95 = float(np.percentile(tum_gecikmeler, 95)) if tum_gecikmeler else 0.0
    fps = (1000.0 / gecikme_ort) if gecikme_ort > 0.0 else 0.0

    sonuc = {
        "metrik_adi": "makro_f1",
        "metrik_degeri": round(float(ana_f1), 4),
        "fps": round(float(fps), 1),
        "gecikme_ort_ms": round(gecikme_ort, 3),
        "gecikme_p95_ms": round(gecikme_p95, 3),
        "ornek_sayisi": int(toplam_ornek),
        "ek_metrikler": ek_metrikler,
    }
    sonuc_yolu.write_text(json.dumps(sonuc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (sonuc_yolu.parent / "detay_rapor.json").write_text(
        json.dumps(detay, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    ses_bilgi = f"SesF1={ses_f1:.4f}(bin={ses_ikili_f1:.4f}) " if ses_f1 is not None else ""
    imu_bilgi = f"ImuF1={imu_f1:.4f} " if imu_f1 is not None else ""
    print(
        f"[SONUÇ] Makro F1={sonuc['metrik_degeri']:.4f} | {imu_bilgi}{ses_bilgi}| Ort={gecikme_ort:.2f} ms "
        f"(p95={gecikme_p95:.2f} ms) | FPS={fps:.1f} | SES={ses_model.provider} | IMU={imu_model.provider}"
    )


if __name__ == "__main__":
    main()
