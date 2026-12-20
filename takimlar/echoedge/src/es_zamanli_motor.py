"""Eşzamanlı ve paralel Ses V2 (8 sınıf) + IMU Sismik (225 Hz) yürütme motoru.

Hem SSH TUI paneli (`src/canli_panel.py`) hem sıfır-bağımlılıklı canlı Web paneli
(`src/web_panel.py`) aynı motoru paylaşarak:
- iki kanalı tek zaman damgası (`time.monotonic`) altında yakalar (`senkron_fark_ms`),
- Ses V2 ve IMU çıkarımlarını `ThreadPoolExecutor(max_workers=2)` ile eşzamanlı çalıştırır,
- çıktıları `CiftAsamaliDogrulayici` ile Aşama 1A / Aşama 1B -> Aşama 2 doğrulamasından geçirir.
"""

from __future__ import annotations

import csv
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import numpy as np

from src.cikarim_motoru import ImuModeli, SesModeli, ort as _ort
from src.donanim import ImuAkisi, MikrofonAkisi, SIM_SENARYOLAR
from src.imu_onuc import DEFAULT_FS, HPF_CUTOFF_HZ, WINDOW_SEC, compute_magnitude, highpass_filter
from src.karar_fuzyon import (
    AudioTemporalTracker,
    CiftAsamaliDogrulayici,
    SeismicTemporalTracker,
    SessizlikKapisi,
)
from src.ses_onuc import SES_V2_ETIKETLERI_TR, SES_V2_SINIFLARI, SR, hesapla_v2_insan_skoru, wav_kaydet

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class DemoSesV2Modeli:
    """`onnxruntime` olmayan geliştirme ortamlarında simülasyon/UI testi için hafif spektral tahminci."""

    def __init__(self, sr: int = SR, clip_sec: float = 3.0) -> None:
        self.sr = int(sr)
        self.clip_samples = int(round(self.sr * clip_sec))
        self.classes = SES_V2_SINIFLARI
        self.provider = "SIM_DEMO"

    def tahmin_et(self, ses_16k: np.ndarray) -> Dict[str, Any]:
        t0 = time.perf_counter()
        arr = np.asarray(ses_16k, dtype=np.float32).reshape(-1)
        if arr.size > self.sr:
            tail = arr[-self.sr :]
        else:
            tail = arr
        rms = float(np.sqrt(np.mean(tail * tail))) if tail.size else 0.0
        # 300-3200 Hz insan sesi enerji oranı
        if tail.size >= 256:
            spec = np.abs(np.fft.rfft(tail * np.hanning(tail.size).astype(np.float32)))
            freqs = np.fft.rfftfreq(tail.size, d=1.0 / float(self.sr))
            band_mask = (freqs >= 180.0) & (freqs <= 3400.0)
            low_mask = freqs < 180.0
            e_tot = float(np.sum(spec * spec) + 1e-12)
            e_band = float(np.sum(spec[band_mask] ** 2)) / e_tot
            e_low = float(np.sum(spec[low_mask] ** 2)) / e_tot
        else:
            e_band, e_low = 0.0, 1.0

        probs = np.array([0.02, 0.02, 0.02, 0.01, 0.01, 0.02, 0.12, 0.78], dtype=np.float32)
        if rms >= 0.018 and e_band >= 0.45:
            # Enerji seviyesi ve spektral dağılıma göre gerçekçi 8-sınıf V2 profili
            guc = min(1.0, (rms - 0.015) / 0.08)
            p_help = 0.56 + 0.24 * guc
            p_weak = 0.10 - 0.04 * guc
            p_groan = 0.06
            p_scream = 0.05 + 0.06 * guc
            p_cry = 0.04
            p_breath = 0.03
            p_non = 0.06 * (1.0 - 0.5 * guc)
            p_env = max(0.02, 1.0 - (p_help + p_weak + p_groan + p_scream + p_cry + p_breath + p_non))
            probs = np.array(
                [p_help, p_weak, p_groan, p_scream, p_cry, p_breath, p_non, p_env],
                dtype=np.float32,
            )
            probs /= float(np.sum(probs))
        elif rms >= 0.012 and e_low > 0.35:
            probs = np.array([0.03, 0.02, 0.02, 0.01, 0.01, 0.02, 0.24, 0.65], dtype=np.float32)

        t1 = time.perf_counter()
        skor = hesapla_v2_insan_skoru(probs)
        idx = int(np.argmax(probs))
        ms = (t1 - t0) * 1000.0
        return {
            "sinif_idx": idx,
            "sinif_adi": self.classes[idx],
            "siniflar": self.classes,
            "olasiliklar": probs,
            "sinif_olasiliklari": {c: float(probs[i]) for i, c in enumerate(self.classes)},
            "dict_olasilik": {
                "insan_sesi": skor["insan_skoru"],
                "insan_toplam": skor["insan_toplam"],
                "arkaplan": skor["arkaplan"],
                "non_help_speech": skor["non_help_speech"],
                "environmental_noise": skor["environmental_noise"],
            },
            "en_yuksek_insan_sinif": skor["en_yuksek_insan_sinif"],
            "en_yuksek_insan_guven": skor["en_yuksek_insan_guven"],
            "arkaplan_baskin": skor["arkaplan_baskin"],
            "guven": float(probs[idx]),
            "onuc_ms": ms,
            "model_ms": 0.0,
            "toplam_ms": ms,
            "provider": self.provider,
        }


class DemoImuModeli:
    """`onnxruntime` olmayan geliştirme ortamlarında simülasyon/UI testi için enerji tabanlı tahminci."""

    SINIFLAR = ("arka_plan", "darbe_vurus")

    def __init__(self, target_fs: int = DEFAULT_FS, window_sec: float = WINDOW_SEC) -> None:
        self.target_fs = int(target_fs)
        self.window_sec = float(window_sec)
        self.provider = "SIM_DEMO"

    def tahmin_et(self, accel_xyz: np.ndarray, fs: Optional[int] = None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        fs_in = int(fs) if fs is not None else self.target_fs
        arr = np.asarray(accel_xyz, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[1] == 3 and arr.shape[0] >= 32:
            hp = highpass_filter(arr, fs=fs_in, cutoff=HPF_CUTOFF_HZ, order=4)
            mag = compute_magnitude(hp)
            peak = float(np.max(mag))
            rms = float(np.sqrt(np.mean(mag * mag)))
            crest = peak / max(rms, 1e-5)
            # Yüksek tepeli darbe izlerini ayır
            skor = 0.0
            if peak >= 0.020:
                skor = min(0.97, 0.45 + (peak - 0.020) * 9.0 + max(0.0, crest - 2.2) * 0.08)
            else:
                skor = max(0.02, peak / 0.08)
        else:
            skor = 0.02

        p_darbe = float(max(0.01, min(0.98, skor)))
        probs = np.array([1.0 - p_darbe, p_darbe], dtype=np.float32)
        idx = int(np.argmax(probs))
        t1 = time.perf_counter()
        ms = (t1 - t0) * 1000.0
        return {
            "sinif_idx": idx,
            "sinif_adi": self.SINIFLAR[idx],
            "olasiliklar": probs,
            "olasilik_darbe": p_darbe,
            "guven": float(probs[idx]),
            "onuc_ms": ms,
            "model_ms": 0.0,
            "toplam_ms": ms,
            "provider": self.provider,
        }


class EszamanliMotor:
    """Ses V2 + IMU sensör akışlarını paralel çalıştıran ve Çift Aşamalı Doğrulama üreten koordinatör."""

    def __init__(
        self,
        audio_backend: str = "auto",
        imu_backend: str = "auto",
        alsa_device: str = "hw:1,0",
        spi_dev: str = "",
        i2c_bus: int = -1,
        model_dizini: str | Path = PROJECT_ROOT / "model",
        kalibrasyon_sn: float = 3.0,
        kayit_acik: bool = False,
        kayit_dizini: str | Path = "kayitlar",
        senaryo: str = "otomatik_dongu",
        korelasyon_pencere_sn: float = 6.0,
        demo_motor: bool = False,
    ) -> None:
        self.model_kok = Path(model_dizini)
        self.senaryo = senaryo if senaryo in SIM_SENARYOLAR else "otomatik_dongu"
        self.demo_motor = bool(demo_motor)

        sim_istendi = audio_backend == "simulate" and imu_backend == "simulate"
        demo_kullan = self.demo_motor or (sim_istendi and _ort is None)
        if demo_kullan:
            self.ses_model: Any = DemoSesV2Modeli()
            self.imu_model: Any = DemoImuModeli()
        else:
            self.ses_model = SesModeli(
                model_path=self.model_kok / "ses/gemstone_audio_v2.onnx",
                config_path=self.model_kok / "ses/config_v2.json",
                artifacts_dir=self.model_kok / "ses/artifacts",
            )
            self.imu_model = ImuModeli(
                model_path=self.model_kok / "imu/seismic_net.onnx",
                frontend_config_path=self.model_kok / "imu/frontend_config.json",
                artifacts_dir=self.model_kok / "imu/tidl_artifacts",
            )

        self.mik = MikrofonAkisi(
            backend=audio_backend,
            alsa_device=alsa_device,
            buffer_sec=3.0,
            senaryo=self.senaryo,
        )
        self.imu = ImuAkisi(
            backend=imu_backend,
            fs=self.imu_model.target_fs,
            spi_dev=spi_dev,
            i2c_bus=i2c_bus,
            senaryo=self.senaryo,
        )
        self.win_n = int(round(self.imu_model.target_fs * WINDOW_SEC))

        self.ses_takip = AudioTemporalTracker(ema_alpha=0.60, hit_threshold=0.58)
        self.imu_takip = SeismicTemporalTracker(ema_alpha=0.60, prob_threshold=0.50)
        self.kapi = SessizlikKapisi()
        self.dogrulayici = CiftAsamaliDogrulayici(
            audio_thresh=0.58,
            imu_thresh=0.50,
            min_voice_hits=2,
            min_imu_hits=1,
            korelasyon_pencere_sn=korelasyon_pencere_sn,
        )

        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="gemstone_sync")
        self._lock = threading.Lock()
        self._baslatildi = False

        self.kalib_sure = max(0.0, float(kalibrasyon_sn))
        self._kalib_aktif = False
        self._kalib_bitis = 0.0
        self._t_bas = time.perf_counter()

        self.kayit_acik = bool(kayit_acik)
        self.kayit_dir = Path(kayit_dizini)
        self._csv_f = None
        self._csv_writer = None
        self._son_kayit_zamani = 0.0

        self._son_loglar: Deque[str] = deque(maxlen=16)
        self._son_olaylar: Deque[Dict[str, Any]] = deque(maxlen=14)
        self._asama_gecmisi: Deque[int] = deque([0] * 48, maxlen=48)
        self._son_durum: Dict[str, Any] = {}
        self._uyari_satiri = ""

    def baslat(self) -> None:
        if self._baslatildi:
            return
        self.mik.baslat()
        self.imu.baslat()
        uyarilar = [u for u in (self.mik.uyari, self.imu.uyari) if u]
        if self.ses_model.provider == "SIM_DEMO":
            uyarilar.append("Demo tahmin motoru aktif (onnxruntime yerine spektral/enerji benzetimi).")
        self._uyari_satiri = " | ".join(uyarilar)
        self._t_bas = time.perf_counter()
        if self.kalib_sure > 0.0:
            self._kalib_aktif = True
            self._kalib_bitis = self._t_bas + self.kalib_sure
        if self.kayit_acik:
            self._kayit_dosyasi_hazirla()
        self._baslatildi = True

    def durdur(self) -> None:
        self._baslatildi = False
        try:
            self._executor.shutdown(wait=False, cancel_futures=True)
        except TypeError:
            self._executor.shutdown(wait=False)
        with self._lock:
            if self._csv_f is not None:
                self._csv_f.close()
                self._csv_f = None
                self._csv_writer = None
        self.mik.durdur()
        self.imu.durdur()

    def _kayit_dosyasi_hazirla(self) -> None:
        if self._csv_writer is not None:
            return
        self.kayit_dir.mkdir(parents=True, exist_ok=True)
        csv_yol = self.kayit_dir / "tahmin_log.csv"
        yeni_dosya = not csv_yol.exists() or csv_yol.stat().st_size == 0
        self._csv_f = open(csv_yol, "a", encoding="utf-8", newline="")
        self._csv_writer = csv.writer(self._csv_f)
        if yeni_dosya:
            self._csv_writer.writerow(
                [
                    "zaman",
                    "olay",
                    "oncelik",
                    "asama",
                    "dogrulama_durumu",
                    "korelasyon_modu",
                    "kanal",
                    "guven",
                    "senkron_fark_ms",
                    "ses_sinif",
                    "ses_guven",
                    "imu_ema",
                    "ritim_hz",
                    "dosya_oneki",
                ]
            )

    def kayit_degistir(self) -> bool:
        with self._lock:
            self.kayit_acik = not self.kayit_acik
            if self._son_durum:
                self._son_durum["kayit_acik"] = self.kayit_acik
            if self.kayit_acik:
                self._kayit_dosyasi_hazirla()
                self._son_loglar.append(f"{datetime.now().strftime('%H:%M:%S')} | Kayıt açıldı ({self.kayit_dir})")
            else:
                self._son_loglar.append(f"{datetime.now().strftime('%H:%M:%S')} | Kayıt kapatıldı")
            return self.kayit_acik

    def kalibrasyon_baslat(self, sure_sn: float = 3.0) -> None:
        with self._lock:
            self.kapi.sifirla()
            self.ses_takip.reset()
            self.imu_takip.reset()
            self.dogrulayici.reset()
            self._kalib_aktif = True
            self._kalib_bitis = time.perf_counter() + max(1.0, float(sure_sn))
            self._son_loglar.append(
                f"{datetime.now().strftime('%H:%M:%S')} | Ortam tabanı kalibrasyonu başlatıldı..."
            )

    def sifirla(self) -> None:
        with self._lock:
            self.ses_takip.reset()
            self.imu_takip.reset()
            self.dogrulayici.reset()
            self._son_loglar.clear()
            self._son_olaylar.clear()
            self._asama_gecmisi = deque([0] * 48, maxlen=48)

    def senaryo_ayarla(self, senaryo: str) -> str:
        if senaryo not in SIM_SENARYOLAR:
            return self.senaryo
        with self._lock:
            self.senaryo = senaryo
            if self._son_durum:
                self._son_durum["senaryo"] = senaryo
            self.mik.senaryo_ayarla(senaryo)
            self.imu.senaryo_ayarla(senaryo)
            self.ses_takip.reset()
            self.imu_takip.reset()
            self.dogrulayici.reset()
            self._son_loglar.append(f"{datetime.now().strftime('%H:%M:%S')} | Simülasyon senaryosu: {senaryo}")
            return self.senaryo

    def adim_calistir(self) -> Dict[str, Any]:
        """Tek eşzamanlı + paralel Ses V2 / IMU değerlendirme döngüsü çalıştırır."""
        adim_t0 = time.perf_counter()
        gecen = adim_t0 - self._t_bas

        # 1) Zaman damgalı eşzamanlı sensör kesitleri
        ses_16k, ses_rms_seri, ses_ts = self.mik.snapshot_zamanli()
        acc_buf, gyr_buf, imu_enerji_seri, imu_ts = self.imu.snapshot_zamanli()
        senkron_fark_ms = abs(ses_ts - imu_ts) * 1000.0
        ortak_ts = max(ses_ts, imu_ts)

        # 2) Sessizlik kapısı ve açılış kalibrasyonu
        kalib_kalan_sn = 0.0
        with self._lock:
            kalib_aktif = self._kalib_aktif
            kalib_bitis = self._kalib_bitis
        if kalib_aktif:
            if gecen >= 0.4:
                self.kapi.kalibrasyon_ornegi_ekle(ses_16k, acc_buf[-self.win_n :], fs=self.imu_model.target_fs)
            kalib_kalan_sn = max(0.0, kalib_bitis - adim_t0)
            if adim_t0 >= kalib_bitis:
                ozet = self.kapi.kalibrasyonu_tamamla()
                with self._lock:
                    self._kalib_aktif = False
                    self.ses_takip.reset()
                    self.imu_takip.reset()
                    self.dogrulayici.reset()
                    self._son_loglar.append(
                        f"{datetime.now().strftime('%H:%M:%S')} | Kalibre OK: "
                        f"ses_taban={ozet['taban_ses_tepe']:.3f}, imu_taban={ozet['taban_imu_tepe']:.3f}g"
                    )
                kalib_kalan_sn = 0.0
            kapi_durum: Dict[str, Any] = {
                "ses_aktif": False,
                "imu_aktif": False,
                "ses_rms": 0.0,
                "ses_tepe": 0.0,
                "ses_esik_tepe": self.kapi.min_ses_tepe,
                "imu_rms": 0.0,
                "imu_tepe": 0.0,
                "imu_esik_tepe": self.kapi.min_imu_tepe,
                "kalibre_edildi": False,
            }
        else:
            kapi_durum = self.kapi.degerlendir(ses_16k, acc_buf[-self.win_n :], fs=self.imu_model.target_fs)

        # 3) Ses V2 ve IMU modellerini paralel iş parçacıklarında çalıştır
        par_t0 = time.perf_counter()
        ses_fut = self._executor.submit(self.ses_model.tahmin_et, ses_16k)
        imu_fut = self._executor.submit(self.imu_model.tahmin_et, acc_buf[-self.win_n :], self.imu_model.target_fs)
        ses_out = ses_fut.result()
        imu_out = imu_fut.result()
        paralel_ms = (time.perf_counter() - par_t0) * 1000.0

        # 4) Zaman izleyici + Çift Aşamalı Doğrulama
        ses_ema = self.ses_takip.update(ses_out["olasiliklar"], ses_aktif=bool(kapi_durum["ses_aktif"]))
        imu_durum = self.imu_takip.update(
            raw_knock_prob=imu_out["olasilik_darbe"],
            rhythm_buffer_xyz=acc_buf,
            gyro_buffer_dps=gyr_buf,
            fs=self.imu_model.target_fs,
            imu_aktif=bool(kapi_durum["imu_aktif"]),
        )
        fuzyon = self.dogrulayici.degerlendir(
            audio_probs=ses_ema["dict_olasilik"],
            imu_prob=imu_durum["yumusatilmis_olasilik"],
            rhythm_info=imu_durum["ritim"],
            device_moving=imu_durum["cihaz_hareketli"],
            audio_hits=ses_ema["ardisik_isabet"],
            imu_hits=imu_durum.get("ardisik_isabet", 0),
            ses_aktif=bool(kapi_durum["ses_aktif"]),
            imu_aktif=bool(kapi_durum["imu_aktif"]),
            en_yuksek_insan_sinif=ses_ema["en_yuksek_insan_sinif"],
            arkaplan_baskin=bool(ses_ema["arkaplan_baskin"]),
            timestamp_s=ortak_ts,
            senkron_fark_ms=senkron_fark_ms,
        )

        # 5) Olay loglama ve isteğe bağlı eşzamanlı kayıt
        dosya_oneki = ""
        zaman_damgasi = datetime.now().strftime("%Y-%m-%d_%H-%M-%S.%f")[:-3]
        kisa_zaman = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            self._asama_gecmisi.append(int(fuzyon["asama"]))
            if fuzyon["oncelik"] != "YOK":
                if self.kayit_acik and (adim_t0 - self._son_kayit_zamani) >= 1.0:
                    self._kayit_dosyasi_hazirla()
                    dosya_oneki = f"{zaman_damgasi}_{fuzyon['olay'].lower()}"
                    wav_kaydet(self.kayit_dir / f"{dosya_oneki}.wav", ses_16k)
                    np.savez_compressed(
                        self.kayit_dir / f"{dosya_oneki}.npz",
                        accel=acc_buf,
                        gyro=gyr_buf,
                        fs=np.int32(self.imu_model.target_fs),
                    )
                    self._son_kayit_zamani = adim_t0
                    self._son_loglar.append(
                        f"{kisa_zaman} | A{fuzyon['asama']} [{fuzyon['oncelik']}] {fuzyon['olay']} "
                        f"%{fuzyon['guven']*100:.0f} -> {dosya_oneki}"
                    )
                elif not self._son_loglar or fuzyon["olay"] not in self._son_loglar[-1]:
                    self._son_loglar.append(
                        f"{kisa_zaman} | A{fuzyon['asama']} [{fuzyon['oncelik']}] {fuzyon['olay']} "
                        f"({fuzyon['korelasyon_modu']}) %{fuzyon['guven']*100:.0f}"
                    )
                if not self._son_olaylar or self._son_olaylar[-1]["olay"] != fuzyon["olay"]:
                    self._son_olaylar.append(
                        {
                            "zaman": kisa_zaman,
                            "asama": int(fuzyon["asama"]),
                            "olay": str(fuzyon["olay"]),
                            "oncelik": str(fuzyon["oncelik"]),
                            "kanal": str(fuzyon["kanal"]),
                            "korelasyon_modu": str(fuzyon["korelasyon_modu"]),
                            "senkron_fark_ms": round(senkron_fark_ms, 2),
                            "guven": round(float(fuzyon["guven"]), 4),
                            "aciklama": str(fuzyon["aciklama"]),
                        }
                    )

            if self.kayit_acik and self._csv_writer is not None and self._csv_f is not None:
                self._csv_writer.writerow(
                    [
                        zaman_damgasi,
                        fuzyon["olay"],
                        fuzyon["oncelik"],
                        fuzyon["asama"],
                        fuzyon["dogrulama_durumu"],
                        fuzyon["korelasyon_modu"],
                        fuzyon["kanal"],
                        f"{fuzyon['guven']:.4f}",
                        f"{senkron_fark_ms:.2f}",
                        ses_ema["sinif_adi"],
                        f"{ses_ema['guven']:.4f}",
                        f"{imu_durum['yumusatilmis_olasilik']:.4f}",
                        f"{imu_durum['ritim']['estimated_hz']:.2f}",
                        dosya_oneki,
                    ]
                )
                self._csv_f.flush()

            durum: Dict[str, Any] = {
                "calisma_sn": round(gecen, 2),
                "senaryo": self.senaryo,
                "senaryolar": list(SIM_SENARYOLAR),
                "sim_aktif": bool(self.mik.backend == "simulate" and self.imu.backend == "simulate"),
                "senkron_fark_ms": round(senkron_fark_ms, 2),
                "paralel_dongu_ms": round(paralel_ms, 2),
                "korelasyon_pencere_sn": self.dogrulayici.korelasyon_pencere_sn,
                "ses_backend": self.mik.backend,
                "ses_provider": ses_out["provider"],
                "ses_toplam_ms": round(float(ses_out["toplam_ms"]), 2),
                "ses_model_ms": round(float(ses_out["model_ms"]), 2),
                "ses_rms_seri": [round(float(v), 5) for v in ses_rms_seri],
                "ses_siniflar": list(SES_V2_SINIFLARI),
                "ses_etiketler_tr": [SES_V2_ETIKETLERI_TR[c] for c in SES_V2_SINIFLARI],
                "ses_ema_probs": [round(float(v), 4) for v in ses_ema["ema_olasiliklar"].tolist()],
                "ses_ham_probs": [round(float(v), 4) for v in np.asarray(ses_out["olasiliklar"]).tolist()],
                "ses_insan_skoru": round(float(ses_ema["dict_olasilik"]["insan_sesi"]), 4),
                "ses_insan_toplam": round(float(ses_ema["dict_olasilik"]["insan_toplam"]), 4),
                "ses_arkaplan_baskin": bool(ses_ema["arkaplan_baskin"]),
                "ses_en_yuksek_insan_sinif": str(ses_ema["en_yuksek_insan_sinif"]),
                "ses_en_yuksek_insan_tr": SES_V2_ETIKETLERI_TR.get(
                    str(ses_ema["en_yuksek_insan_sinif"]), str(ses_ema["en_yuksek_insan_sinif"])
                ),
                "ses_ardisik_isabet": dict(ses_ema["ardisik_isabet"]),
                "ses_sinif_adi": str(ses_ema["sinif_adi"]),
                "ses_guven": round(float(ses_ema["guven"]), 4),
                "kapi": {
                    "ses_aktif": bool(kapi_durum["ses_aktif"]),
                    "imu_aktif": bool(kapi_durum["imu_aktif"]),
                    "ses_rms": round(float(kapi_durum.get("ses_rms", 0.0)), 5),
                    "ses_tepe": round(float(kapi_durum.get("ses_tepe", 0.0)), 5),
                    "ses_esik_tepe": round(float(kapi_durum.get("ses_esik_tepe", 0.0)), 5),
                    "imu_rms": round(float(kapi_durum.get("imu_rms", 0.0)), 5),
                    "imu_tepe": round(float(kapi_durum.get("imu_tepe", 0.0)), 5),
                    "imu_esik_tepe": round(float(kapi_durum.get("imu_esik_tepe", 0.0)), 5),
                    "kalibre_edildi": bool(kapi_durum.get("kalibre_edildi", False)),
                },
                "kalib_kalan_sn": round(kalib_kalan_sn, 2),
                "imu_backend": self.imu.backend,
                "imu_provider": imu_out["provider"],
                "imu_toplam_ms": round(float(imu_out["toplam_ms"]), 2),
                "imu_model_ms": round(float(imu_out["model_ms"]), 2),
                "imu_gercek_fs": round(float(self.imu.gercek_fs), 1),
                "imu_enerji_seri": [round(float(v), 5) for v in imu_enerji_seri],
                "imu_ema_prob": round(float(imu_durum["yumusatilmis_olasilik"]), 4),
                "imu_ham_prob": round(float(imu_durum["ham_olasilik"]), 4),
                "imu_ardisik_isabet": int(imu_durum.get("ardisik_isabet", 0)),
                "ritim": dict(imu_durum["ritim"]),
                "cihaz_hareketli": bool(imu_durum["cihaz_hareketli"]),
                "fuzyon": fuzyon,
                "asama_gecmisi": list(self._asama_gecmisi),
                "kayit_acik": bool(self.kayit_acik),
                "son_loglar": list(self._son_loglar),
                "son_olaylar": list(reversed(list(self._son_olaylar))),
                "uyari_satiri": self._uyari_satiri,
            }
            self._son_durum = durum
            return durum

    def son_durum(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._son_durum)
