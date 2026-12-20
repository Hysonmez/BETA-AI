"""Gürültüsü sönümlenmiş, gerçekçi ve konuşmacı-anonimleştirilmiş V2 (8 sınıf) ses veri seti birleştirici.

Kullanıcının gerçek yardım çağrılarını (`ham_help_speech/*.wav`) gürültü sönümleme + v2 anatomik
anonimleştirme hattından geçirir; harici sentetik arşivlerin temiz (`v00`) insan
vokal ve çevresel arka plan kaynaklarını sızıntısız (speaker/source-disjoint)
`train / val / test` klasörlerinde `SES_V2_SINIFLARI` adlarıyla birleştirir.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import sys
import wave
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = Path(__file__).resolve().parent
for p in (str(PROJECT_ROOT), str(TRAINING_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ses_sentetik_uret import (  # noqa: E402
    ORTAMLAR,
    PERSONALAR,
    SR,
    _cepstral_formant_warp,
    _kapali_alan_yanki,
    _phase_vocoder_locked,
    aktif_1sn_pencere_al,
    anonimlestir_ses,
    estimate_f0,
    gurultu_sonumle,
    humanize_synthetic_speech,
    ortam_uygula,
    ses_oku_16k,
    wav_kaydet_16k,
)

VOKAL_SINIFLARI = frozenset(
    {
        "help_speech",
        "groaning",
        "screaming",
        "crying",
        "weak_vocalization",
        "breathing",
    }
)

HARIC_ARKAPLAN_TURLERI = frozenset(
    {
        "env_metal_impact",
        "env_concrete_break",
        "env_rubble_move",
        "env_distant_conversation",
        "env_tv_radio",
    }
)

GERCEK_SPLIT_HARITASI: Dict[str, Tuple[str, int, str]] = {
    "insan_k01.wav": ("val", 60, "real_grp_val_k01"),
    "insan_k02.wav": ("val", 60, "real_grp_val_k02"),
    "insan_k03.wav": ("test", 90, "real_grp_test_k03"),
    "insan_k04.wav": ("train", 150, "real_grp_train_k04"),
    "insan_k05.wav": ("train", 150, "real_grp_train_k05"),
    "insan_k06.wav": ("train", 150, "real_grp_train_k06"),
    "insan_k07.wav": ("train", 150, "real_grp_train_k07"),
}

ARKAPLAN_HEDEF_ADET: Dict[str, int] = {"train": 560, "val": 130, "test": 110}
SESSIZ_ODA_ADET: Dict[str, int] = {"train": 140, "val": 30, "test": 30}


def _zip_wav_oku_16k(zf: zipfile.ZipFile, ic_yol: str) -> np.ndarray:
    raw_bytes = zf.read(ic_yol)
    with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Desteklenmeyen WAV: {ic_yol} ({sw} bayt)")
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    if sr != SR and len(arr) > 1:
        yeni_len = max(1, int(round(len(arr) * SR / float(sr))))
        arr = np.interp(
            np.linspace(0.0, len(arr) - 1, yeni_len, dtype=np.float64),
            np.arange(len(arr), dtype=np.float64),
            arr.astype(np.float64),
        ).astype(np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)


def _hafif_vokal_cesitlendir(
    ses: np.ndarray,
    rng: np.random.Generator,
    is_help_speech: bool,
    varyant_idx: int,
    sr: int = SR,
) -> Tuple[np.ndarray, float, float]:
    """Temiz v00 kaynaklarda doğallığı koruyarak hafif perde/formant çeşitliliği uygular."""
    y = humanize_synthetic_speech(ses, rng=rng, sr=sr) if is_help_speech else np.asarray(ses, dtype=np.float32)
    if varyant_idx == 0:
        return y, 0.0, 1.0

    pitch_st = float(rng.uniform(-1.8, 1.8))
    if abs(pitch_st) < 0.45:
        pitch_st = 0.7 if pitch_st >= 0 else -0.7
    formant_oran = float(rng.uniform(0.93, 1.07))
    f_pitch = 2.0 ** (pitch_st / 12.0)

    y_ts = _phase_vocoder_locked(y, rate=1.0 / f_pitch, n_fft=2048, hop=128)
    idx = np.linspace(0.0, max(0, len(y_ts) - 1), len(y), dtype=np.float64)
    y_ps = np.interp(idx, np.arange(len(y_ts), dtype=np.float64), y_ts.astype(np.float64)).astype(np.float32)

    gamma = formant_oran / f_pitch
    alpha = float(np.clip((1.0 - gamma) / (1.0 + gamma), -0.14, 0.14))
    y_out = _cepstral_formant_warp(y_ps, alpha=alpha, tilt_db=float(rng.uniform(-0.8, 0.8)), n_fft=1024, hop=128, lifter=26, sr=sr)
    return np.clip(y_out, -0.96, 0.96).astype(np.float32), pitch_st, formant_oran


def _sessiz_oda_ornegi_uret(rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    """Kartın sessiz odada yanlış alarm vermemesi için RMS 0.0008-0.008 arası doğal taban sesi."""
    n = sr
    white = rng.normal(0.0, 1.0, size=n)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    spec = np.fft.rfft(white)
    # Pembe + hafif mikrofon alt uğultu spektral eğimi
    tilt = 1.0 / np.maximum(freqs, 25.0) ** float(rng.uniform(0.35, 0.75))
    sig = np.fft.irfft(spec * tilt, n=n)
    # İsteğe bağlı hafif 50 Hz şebeke + çok hafif termal tıslama
    if rng.random() < 0.45:
        t = np.arange(n, dtype=np.float64) / float(sr)
        sig += 0.08 * np.std(sig) * np.sin(2.0 * np.pi * 50.0 * t + float(rng.uniform(0.0, 6.28)))
    sig = sig + float(rng.uniform(0.05, 0.25)) * float(np.std(sig)) * white
    sig = sig - np.mean(sig)
    rms_cur = max(float(np.sqrt(np.mean(sig * sig))), 1e-8)
    hedef_rms = float(rng.uniform(0.0008, 0.0080))
    return np.clip((sig / rms_cur) * hedef_rms, -0.95, 0.95).astype(np.float32)


def _arka_plan_pencere_dilimle(
    ses: np.ndarray,
    hedef_adet: int,
    rng: np.random.Generator,
    sr: int = SR,
) -> List[np.ndarray]:
    """Tek bir arka plan kaydından birbirinden kaydırılmış ve hafif seviye çeşitli 1 sn pencereler üretir."""
    arr = np.asarray(ses, dtype=np.float32)
    if len(arr) < sr:
        arr = np.tile(arr, int(np.ceil(sr / max(1, len(arr)))))[:sr]

    pencereler: List[np.ndarray] = []
    max_start = max(0, len(arr) - sr)
    baslangiclar = np.linspace(0, max_start, num=hedef_adet, dtype=int) if max_start > 0 else np.zeros(hedef_adet, dtype=int)
    for idx, bas in enumerate(baslangiclar):
        jitter = int(rng.integers(-min(800, max(1, max_start // 8)), min(800, max(1, max_start // 8)) + 1)) if max_start > 16 else 0
        st = int(np.clip(int(bas) + jitter, 0, max_start))
        klip = arr[st : st + sr].copy()
        # Oda içi seviye çeşitliliği (gerçekçilik için küçük ölçekleme + yumuşak rampa)
        klip *= float(rng.uniform(0.65, 1.25))
        if idx >= 4:
            klip = _kapali_alan_yanki(klip, rt60_s=float(rng.uniform(0.10, 0.28)), wet=float(rng.uniform(0.10, 0.25)), rng=rng, sr=sr)
        fade = 120
        rampa = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        klip[:fade] *= rampa
        klip[-fade:] *= rampa[::-1]
        pencereler.append(np.clip(klip, -0.95, 0.95).astype(np.float32))
    return pencereler


def _onnx_on_degerlendir(model_path: Path, veri_kok: Path) -> Dict[str, Any]:
    """Mevcut V2 ONNX ses modeli ile val ve test kümeleri üzerinde baz çizgi (baseline) ölçümü yapar."""
    from src.cikarim_motoru import SesModeli
    from src.ses_onuc import INSAN_ALT_SINIFLARI, SES_V2_SINIFLARI, wav_oku_16k

    model = SesModeli(model_path=model_path)
    sonuc: Dict[str, Any] = {"model": str(model_path), "provider": model.provider, "splits": {}}
    for split in ("val", "test"):
        y_true_bin: List[int] = []
        y_pred_bin: List[int] = []
        sinif_sayac: Dict[str, Dict[str, int]] = {
            "environmental_noise": {c: 0 for c in SES_V2_SINIFLARI},
            "help_speech": {c: 0 for c in SES_V2_SINIFLARI},
        }
        for cls_name, true_bin in (("environmental_noise", 0), ("help_speech", 1)):
            for wp in sorted((veri_kok / split / cls_name).glob("*.wav")):
                out = model.tahmin_et(wav_oku_16k(wp))
                y_true_bin.append(true_bin)
                pred_name = str(out["sinif_adi"])
                pred_bin = 1 if (float(out["dict_olasilik"]["insan_sesi"]) >= 0.50 and not out.get("arkaplan_baskin", False)) else 0
                y_pred_bin.append(pred_bin)
                if pred_name in sinif_sayac[cls_name]:
                    sinif_sayac[cls_name][pred_name] += 1

        yt = np.asarray(y_true_bin, dtype=np.int64)
        yp = np.asarray(y_pred_bin, dtype=np.int64)
        dagilim: Dict[str, Any] = {}
        for c_true, c_ad in ((0, "environmental_noise"), (1, "help_speech")):
            mask = yt == c_true
            dagilim[c_ad] = sinif_sayac[c_ad]
            n_tot = int(np.sum(mask))
            dagilim[f"{c_ad}_dogruluk"] = round(float(np.sum(yp[mask] == c_true) / n_tot), 4) if n_tot > 0 else 0.0

        f1s = []
        for c in (0, 1):
            tp = int(np.sum((yt == c) & (yp == c)))
            fp = int(np.sum((yt != c) & (yp == c)))
            fn = int(np.sum((yt == c) & (yp != c)))
            p = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
            f1s.append((2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0)
        sonuc["splits"][split] = {
            "toplam_ornek": int(len(yt)),
            "genel_dogruluk": round(float(np.mean(yt == yp)), 4) if len(yt) > 0 else 0.0,
            "ikili_makro_f1": round(float(np.mean(f1s)), 4),
            "dagilim": dagilim,
            "insan_siniflari": sorted(INSAN_ALT_SINIFLARI),
        }
    return sonuc


def main() -> None:
    parser = argparse.ArgumentParser(description="Gürültüsü Sönümlenmiş V2 Ses Veri Seti Oluşturucu")
    parser.add_argument("--gercek-dizin", default="veri/ses_egitim_verisi/ham_help_speech")
    parser.add_argument("--zip-train", default="veri/ses_egitim_verisi/enkaz_ses_veriseti_train.zip")
    parser.add_argument("--zip-val-test", default="veri/ses_egitim_verisi/enkaz_ses_veriseti_kod_val_test.zip")
    parser.add_argument("--cikti", default="veri/ses_egitim_verisi/egitim_veriseti_v2")
    parser.add_argument("--demo-cikti", default="veri/ses_egitim_verisi/ornek_dinle_anonim_v2")
    parser.add_argument("--model-onnx", default=str(PROJECT_ROOT / "model/ses/gemstone_audio_v2.onnx"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    cikti_kok = Path(args.cikti)
    demo_kok = Path(args.demo_cikti)
    for d in (cikti_kok, demo_kok):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "val", "test"):
        for cls in ("environmental_noise", "help_speech"):
            (cikti_kok / sp / cls).mkdir(parents=True, exist_ok=True)

    meta_satirlar: List[Dict[str, Any]] = []
    grup_splitleri: Dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    sayac: Counter[Tuple[str, str]] = Counter()

    # 1) Önce zip arşivlerinden saf arka plan (environmental_noise) ve temiz v00 vokal kayıtlarını okuyalım
    zip_train = zipfile.ZipFile(args.zip_train, "r")
    zip_vt = zipfile.ZipFile(args.zip_val_test, "r")
    try:
        arka_plan_havuzu: Dict[str, List[np.ndarray]] = {"train": [], "val": [], "test": []}
        vokal_satirlari: Dict[str, List[Dict[str, str]]] = {"train": [], "val": [], "test": []}
        env_satirlari: Dict[str, List[Dict[str, str]]] = {"train": [], "val": [], "test": []}

        for split in ("train", "val", "test"):
            csv_text = zip_vt.read(f"enkaz_ses_veriseti/dataset/metadata_{split}.csv").decode("utf-8")
            for row in csv.DictReader(io.StringIO(csv_text)):
                if row.get("is_original") != "True":
                    continue
                lbl = row["label"]
                if lbl in VOKAL_SINIFLARI:
                    vokal_satirlari[split].append(row)
                elif lbl == "environmental_noise" and row.get("vocal_type") not in HARIC_ARKAPLAN_TURLERI:
                    env_satirlari[split].append(row)

        # 1a) Temiz çevresel arka plan pencereleri (environmental_noise)
        print("[1/4] Darbesiz/konusmasiz temiz arka plan sesleri dilimleniyor...")
        for split in ("train", "val", "test"):
            rows = env_satirlari[split]
            hedef = ARKAPLAN_HEDEF_ADET[split]
            kisi_basi_taban = hedef // len(rows)
            kalan = hedef % len(rows)
            zf = zip_train if split == "train" else zip_vt

            for idx, row in enumerate(rows):
                ic_yol = f"enkaz_ses_veriseti/dataset/{row['relative_path']}"
                ses = _zip_wav_oku_16k(zf, ic_yol)
                adet = kisi_basi_taban + (1 if idx < kalan else 0)
                pencereler = _arka_plan_pencere_dilimle(ses, adet, rng=rng, sr=SR)
                grp = f"zip_env_{row['source_id']}"
                grup_splitleri[split].add(grp)

                for j, klip in enumerate(pencereler):
                    arka_plan_havuzu[split].append(klip)
                    dosya_ad = f"bg_{row['vocal_type']}_{row['source_id']}_{j:02d}.wav"
                    rel = f"{split}/environmental_noise/{dosya_ad}"
                    wav_kaydet_16k(cikti_kok / rel, klip, sr=SR)
                    sayac[(split, "environmental_noise")] += 1
                    meta_satirlar.append(
                        {
                            "relative_path": rel,
                            "split": split,
                            "label": "environmental_noise",
                            "source_group": grp,
                            "sub_source": row["vocal_type"],
                            "persona": "yok",
                            "ortam": "temiz_arka_plan",
                            "src_f0_hz": 0.0,
                            "pitch_st": 0.0,
                            "formant_oran": 1.0,
                            "snr_db": 99.0,
                            "rms": round(float(np.sqrt(np.mean(klip.astype(np.float64) ** 2))), 5),
                            "duration": 1.0,
                        }
                    )

            # Sessiz oda / düşük seviye mikrofon taban sesi (yanlış alarm bastırma)
            n_quiet = SESSIZ_ODA_ADET[split]
            for q_idx in range(n_quiet):
                klip = _sessiz_oda_ornegi_uret(rng=rng, sr=SR)
                grp = f"quiet_room_{split}_{q_idx:03d}"
                grup_splitleri[split].add(grp)
                dosya_ad = f"bg_sessiz_oda_{split}_{q_idx:03d}.wav"
                rel = f"{split}/environmental_noise/{dosya_ad}"
                wav_kaydet_16k(cikti_kok / rel, klip, sr=SR)
                sayac[(split, "environmental_noise")] += 1
                meta_satirlar.append(
                    {
                        "relative_path": rel,
                        "split": split,
                        "label": "environmental_noise",
                        "source_group": grp,
                        "sub_source": "sessiz_oda_taban",
                        "persona": "yok",
                        "ortam": "sessiz_oda",
                        "src_f0_hz": 0.0,
                        "pitch_st": 0.0,
                        "formant_oran": 1.0,
                        "snr_db": 99.0,
                        "rms": round(float(np.sqrt(np.mean(klip.astype(np.float64) ** 2))), 5),
                        "duration": 1.0,
                    }
                )

        # 2) Zip arşivlerinden temiz v00 insan vokal kaynakları -> help_speech
        print("[2/4] Zip temiz v00 insan vokal kaynaklari (help_speech/groaning/screaming/crying/weak/breathing) isleniyor...")
        for split in ("train", "val", "test"):
            rows = vokal_satirlari[split]
            zf = zip_train if split == "train" else zip_vt
            bg_list = arka_plan_havuzu[split]
            for r_idx, row in enumerate(rows):
                ic_yol = f"enkaz_ses_veriseti/dataset/{row['relative_path']}"
                raw = _zip_wav_oku_16k(zf, ic_yol)
                is_help = row["label"] == "help_speech"
                grp = f"zip_spk_{row['speaker_id']}"
                grup_splitleri[split].add(grp)

                for v_idx in range(3):
                    ortam = ORTAMLAR[(r_idx * 3 + v_idx) % len(ORTAMLAR)]
                    ses_var, pitch_st, formant_oran = _hafif_vokal_cesitlendir(raw, rng=rng, is_help_speech=is_help, varyant_idx=v_idx, sr=SR)
                    pencere = aktif_1sn_pencere_al(ses_var, rng=rng, sr=SR)
                    klip, snr_db = ortam_uygula(pencere, ortam=ortam, rng=rng, gercek_arka_planlar=bg_list)
                    dosya_ad = f"zip_{row['label']}_{row['speaker_id']}_{row['source_id']}_v{v_idx}.wav"
                    rel = f"{split}/help_speech/{dosya_ad}"
                    wav_kaydet_16k(cikti_kok / rel, klip, sr=SR)
                    sayac[(split, "help_speech")] += 1
                    meta_satirlar.append(
                        {
                            "relative_path": rel,
                            "split": split,
                            "label": "help_speech",
                            "source_group": grp,
                            "sub_source": row["label"],
                            "persona": "dogal_hafif_vokal",
                            "ortam": ortam,
                            "src_f0_hz": 0.0,
                            "pitch_st": round(pitch_st, 2),
                            "formant_oran": round(formant_oran, 3),
                            "snr_db": snr_db,
                            "rms": round(float(np.sqrt(np.mean(klip.astype(np.float64) ** 2))), 5),
                            "duration": 1.0,
                        }
                    )
    finally:
        zip_train.close()
        zip_vt.close()

    # 3) Gerçek insan sesleri (ham_help_speech/insan_k01..k07.wav) -> Gürültü Sönümleme + v2 Anonimleştirme -> help_speech + Demolar
    print("[3/4] Gercek insan kayitlari gurultu sonumleme + v2 dogal anonimlestirme ile isleniyor...")
    gercek_dosyalar = sorted(Path(args.gercek_dizin).glob("*.wav"))
    if not gercek_dosyalar:
        raise FileNotFoundError(f"Gercek ses dosyasi bulunamadi: {args.gercek_dizin}")

    demo_sayac = 0
    demo_ortam_listesi = ("temiz_yakin", "hafif_oda_yanki", "enkaz_boguk_temiz", "uzak_kisik_temiz", "mikrofon_karakter", "temiz_mesafe")

    for k_idx, yol in enumerate(gercek_dosyalar, 1):
        split, hedef_adet, grp = GERCEK_SPLIT_HARITASI.get(yol.name, ("train", 60, f"real_grp_extra_{yol.stem}"))
        grup_splitleri[split].add(grp)

        ham = ses_oku_16k(yol)
        temiz_ham = gurultu_sonumle(ham, sr=SR, strength=1.0)
        src_f0 = estimate_f0(temiz_ham, sr=SR)
        bg_list = arka_plan_havuzu[split]
        print(f"  [{yol.name}] split={split:5s} adet={hedef_adet:3d} F0={src_f0:5.1f} Hz | ham_rms={np.sqrt(np.mean(ham**2)):.4f} -> temiz_rms={np.sqrt(np.mean(temiz_ham**2)):.4f}")

        persona_sesler: Dict[str, Tuple[np.ndarray, Dict[str, float]]] = {}
        for persona in PERSONALAR:
            anon_tam, prm = anonimlestir_ses(temiz_ham, persona=persona, src_f0=src_f0, rng=rng, sr=SR, denoise=False)
            persona_sesler[persona] = (anon_tam, prm)

        # k01..k07 için 2'şer tam uzunlukta demo (toplam 14 demo) + k01/k02 için karşılaştırma dosyaları
        for d_off in range(2):
            p_ad = PERSONALAR[(k_idx - 1 + d_off * 3) % len(PERSONALAR)]
            o_ad = demo_ortam_listesi[(k_idx - 1 + d_off) % len(demo_ortam_listesi)]
            anon_tam, _ = persona_sesler[p_ad]
            demo_ses, _ = ortam_uygula(anon_tam, ortam=o_ad, rng=rng, gercek_arka_planlar=bg_list)
            demo_sayac += 1
            demo_yol = demo_kok / f"demo_{demo_sayac:02d}_{yol.stem}_{p_ad}_{o_ad}.wav"
            wav_kaydet_16k(demo_yol, demo_ses, sr=SR)

        if yol.stem == "insan_k01":
            anon_k01, _ = persona_sesler["kisi_kalin_erkek"]
            wav_kaydet_16k(demo_kok / "karsilastirma_k01_sonumlenmis_anonim.wav", anon_k01, sr=SR)
        elif yol.stem == "insan_k02":
            anon_k02, _ = persona_sesler["kisi_bariton_erkek"]
            wav_kaydet_16k(demo_kok / "karsilastirma_k02_sonumlenmis_anonim.wav", anon_k02, sr=SR)

        for v_idx in range(hedef_adet):
            persona = PERSONALAR[v_idx % len(PERSONALAR)]
            ortam = ORTAMLAR[(v_idx // len(PERSONALAR) + v_idx) % len(ORTAMLAR)]
            anon_tam, prm = persona_sesler[persona]
            pencere = aktif_1sn_pencere_al(anon_tam, rng=rng, sr=SR)
            klip, snr_db = ortam_uygula(pencere, ortam=ortam, rng=rng, gercek_arka_planlar=bg_list)

            dosya_ad = f"real_{yol.stem}_{v_idx:03d}_{persona}_{ortam}.wav"
            rel = f"{split}/help_speech/{dosya_ad}"
            wav_kaydet_16k(cikti_kok / rel, klip, sr=SR)
            sayac[(split, "help_speech")] += 1
            meta_satirlar.append(
                {
                    "relative_path": rel,
                    "split": split,
                    "label": "help_speech",
                    "source_group": grp,
                    "sub_source": yol.stem,
                    "persona": persona,
                    "ortam": ortam,
                    "src_f0_hz": round(src_f0, 1),
                    "pitch_st": round(prm["pitch_st"], 2),
                    "formant_oran": round(prm["formant_oran"], 3),
                    "snr_db": snr_db,
                    "rms": round(float(np.sqrt(np.mean(klip.astype(np.float64) ** 2))), 5),
                    "duration": 1.0,
                }
            )

    # 4) Metadata, sıfır sızıntı kontrolü ve baz ONNX değerlendirmesi
    print("[4/4] Metadata yaziliyor ve sizinti/format dogrulamasi yapiliyor...")
    meta_yol = cikti_kok / "metadata.csv"
    alanlar = [
        "relative_path",
        "split",
        "label",
        "source_group",
        "sub_source",
        "persona",
        "ortam",
        "src_f0_hz",
        "pitch_st",
        "formant_oran",
        "snr_db",
        "rms",
        "duration",
    ]
    with open(meta_yol, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        w.writerows(meta_satirlar)

    overlap_tv = grup_splitleri["train"] & grup_splitleri["val"]
    overlap_tt = grup_splitleri["train"] & grup_splitleri["test"]
    overlap_vt = grup_splitleri["val"] & grup_splitleri["test"]
    if overlap_tv or overlap_tt or overlap_vt:
        raise RuntimeError(f"Split sizintisi tespit edildi! tv={overlap_tv}, tt={overlap_tt}, vt={overlap_vt}")

    rapor: Dict[str, Any] = {
        "split_adetleri": {
            sp: {
                "environmental_noise": sayac[(sp, "environmental_noise")],
                "help_speech": sayac[(sp, "help_speech")],
                "toplam": sayac[(sp, "environmental_noise")] + sayac[(sp, "help_speech")],
            }
            for sp in ("train", "val", "test")
        },
        "sizinti_ortak_grup_sayisi": 0,
        "demo_sayisi": demo_sayac,
        "ortamlar": list(ORTAMLAR),
        "personalar": list(PERSONALAR),
    }

    if args.model_onnx and Path(args.model_onnx).is_file():
        rapor["baz_model_degerlendirme"] = _onnx_on_degerlendir(Path(args.model_onnx), cikti_kok)

    rapor_yol = cikti_kok / "ozet_rapor.json"
    rapor_yol.write_text(json.dumps(rapor, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== VERI SETI OZETI ===")
    print(json.dumps(rapor, indent=2, ensure_ascii=False))
    print(f"Demolar: {demo_kok}")
    print(f"Egitim verisi: {cikti_kok}")


if __name__ == "__main__":
    main()
