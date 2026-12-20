"""Saf NumPy tabanlı sismik/ses karar katmanı: Sessizlik Kapısı, Motion Gate, STA/LTA ritim doğrulayıcı
ve Ses V2 (8 sınıf) + IMU Çift Aşamalı Doğrulama motoru.

T3-GEM-O1 kartı üzerinde `scipy` olmadan çalışır.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.imu_onuc import DEFAULT_FS, HPF_CUTOFF_HZ, compute_magnitude, highpass_filter
from src.ses_onuc import SES_V2_ETIKETLERI_TR, SES_V2_SINIFLARI, hesapla_v2_insan_skoru

_ACIL_VOKAL_SINIFLARI = frozenset(("help_speech", "screaming"))
_ZAYIF_VOKAL_SINIFLARI = frozenset(("weak_vocalization", "groaning", "crying", "breathing"))


def _find_peaks_np(x: np.ndarray, height: float, distance: int) -> np.ndarray:
    """`scipy.signal.find_peaks` için saf NumPy eşleniği (height + minimum mesafe)."""
    n = x.shape[0]
    if n < 3:
        return np.array([], dtype=np.int64)

    # Katı yerel maksimumlar
    cand = np.where((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:]) & (x[1:-1] >= height))[0] + 1
    if cand.size == 0:
        return cand

    # Yüksekten düşüğe greedy NMS ile distance kısıtı uygula
    order = cand[np.argsort(x[cand])[::-1]]
    keep: List[int] = []
    min_dist = max(1, int(distance))
    for idx in order:
        if all(abs(int(idx) - k) >= min_dist for k in keep):
            keep.append(int(idx))
    keep.sort()
    return np.asarray(keep, dtype=np.int64)


def check_motion_gate(
    gyro_dps: Optional[np.ndarray],
    threshold_dps: float = 15.0,
    window_samples: int = 225,
) -> bool:
    """Son ~1 sn sürekli jiroskop hareketiyle (90. yüzdelik) kartın taşınıp taşınmadığını denetler.

    Tekil masa vuruşundan kaynaklanan 10–30 ms mikro-sıçramaları cihaz hareketi saymaz;
    kartın gerçekten kaldırılması, çevrilmesi veya sürüklenmesi durumunda True döndürür.
    """
    if gyro_dps is None:
        return False
    arr = np.asarray(gyro_dps, dtype=np.float32)
    if arr.size == 0:
        return False
    if arr.shape[0] > window_samples:
        arr = arr[-window_samples:]
    if arr.ndim == 1:
        rates = np.abs(arr)
    else:
        rates = np.linalg.norm(arr, axis=-1)
    sustained_rate = float(np.percentile(rates, 90))
    return sustained_rate > float(threshold_dps)


def _moving_average(x: np.ndarray, win: int) -> np.ndarray:
    w = max(1, int(win))
    if x.shape[0] < w:
        return np.full_like(x, float(np.mean(x)) if x.size else 0.0)
    kernel = np.ones(w, dtype=np.float64) / float(w)
    return np.convolve(x, kernel, mode="same")


def verify_rhythm(
    accel_xyz: np.ndarray,
    fs: int = DEFAULT_FS,
    min_hz: float = 0.5,
    max_hz: float = 4.0,
    min_peaks: int = 2,
    acorr_thresh: float = 0.16,
) -> Dict[str, Any]:
    """Ham ivmeölçer sinyalinde STA/LTA + otokorelasyon ile düzenli insan vuruşu arar."""
    arr = np.asarray(accel_xyz, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < int(fs * 1.0):
        return {
            "is_rhythmic": False,
            "rhythm_score": 0.0,
            "num_peaks": 0,
            "estimated_hz": 0.0,
        }

    hp = highpass_filter(arr, fs=fs, cutoff=HPF_CUTOFF_HZ, order=4)
    mag = compute_magnitude(hp).astype(np.float64)
    energy = mag * mag

    sta_n = max(3, int(round(0.040 * fs)))
    lta_n = max(sta_n + 1, int(round(1.000 * fs)))
    sta = _moving_average(energy, sta_n)
    lta = _moving_average(energy, lta_n)
    env = np.maximum(0.0, sta / (lta + 1e-8) - 1.0)

    min_dist = max(1, int(round(0.22 * fs)))
    max_env = float(np.max(env)) if env.size else 0.0
    if max_env < 0.7:
        return {
            "is_rhythmic": False,
            "rhythm_score": 0.0,
            "num_peaks": 0,
            "estimated_hz": 0.0,
        }

    peak_thresh = max(1.0, 0.25 * max_env)
    peaks = _find_peaks_np(env, height=peak_thresh, distance=min_dist)
    num_peaks = int(len(peaks))

    centered = env - float(np.mean(env))
    norm_energy = float(np.dot(centered, centered))
    if norm_energy <= 1e-12:
        return {
            "is_rhythmic": False,
            "rhythm_score": 0.0,
            "num_peaks": num_peaks,
            "estimated_hz": 0.0,
        }

    acorr = np.correlate(centered, centered, mode="full")[len(centered) - 1 :] / norm_energy
    lag_min = max(1, int(round(fs / float(max_hz))))
    lag_max = min(len(acorr) - 1, int(round(fs / float(min_hz))))

    if lag_max <= lag_min:
        return {
            "is_rhythmic": False,
            "rhythm_score": 0.0,
            "num_peaks": num_peaks,
            "estimated_hz": 0.0,
        }

    band = acorr[lag_min : lag_max + 1]
    best_idx = int(np.argmax(band))
    rhythm_score = float(band[best_idx])
    best_lag = lag_min + best_idx
    estimated_hz = float(fs / best_lag) if best_lag > 0 else 0.0

    is_rhythmic = bool(num_peaks >= min_peaks and rhythm_score >= acorr_thresh)
    return {
        "is_rhythmic": is_rhythmic,
        "rhythm_score": round(rhythm_score, 4),
        "num_peaks": num_peaks,
        "estimated_hz": round(estimated_hz, 3),
    }


class SessizlikKapisi:
    """Açılışta 3 sn ortam tabanını ölçer; fiziksel eşik altındaki sessizliği arka plan sayar."""

    def __init__(
        self,
        ses_rms_carpan: float = 1.9,
        min_ses_rms: float = 0.006,
        ses_tepe_carpan: float = 2.2,
        min_ses_tepe: float = 0.010,
        imu_rms_carpan: float = 1.30,
        min_imu_rms: float = 0.0035,
        imu_tepe_carpan: float = 1.35,
        min_imu_tepe: float = 0.009,
        max_taban_imu_rms: float = 0.015,
        max_taban_imu_tepe: float = 0.035,
    ) -> None:
        self.ses_rms_carpan = float(ses_rms_carpan)
        self.min_ses_rms = float(min_ses_rms)
        self.ses_tepe_carpan = float(ses_tepe_carpan)
        self.min_ses_tepe = float(min_ses_tepe)
        self.imu_rms_carpan = float(imu_rms_carpan)
        self.min_imu_rms = float(min_imu_rms)
        self.imu_tepe_carpan = float(imu_tepe_carpan)
        self.min_imu_tepe = float(min_imu_tepe)
        self.max_taban_imu_rms = float(max_taban_imu_rms)
        self.max_taban_imu_tepe = float(max_taban_imu_tepe)

        self._kalib_ses_rms: List[float] = []
        self._kalib_ses_tepe: List[float] = []
        self._kalib_imu_rms: List[float] = []
        self._kalib_imu_tepe: List[float] = []

        self.taban_ses_rms: float = 0.0
        self.taban_ses_tepe: float = 0.0
        self.taban_imu_rms: float = 0.0
        self.taban_imu_tepe: float = 0.0
        self.kalibre_edildi: bool = False

    @staticmethod
    def ses_seviye_olc(ses_16k: np.ndarray) -> Tuple[float, float]:
        """Son 1 sn sesteki genel RMS ile 50 ms blokların tepe RMS değerini döndürür."""
        arr = np.asarray(ses_16k, dtype=np.float32)
        if arr.size == 0:
            return 0.0, 0.0
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if arr.shape[0] > 16000:
            arr = arr[-16000:]
        rms_1s = float(np.sqrt(np.mean(arr * arr)))
        blok = 800  # 50 ms @ 16 kHz
        n_blok = arr.shape[0] // blok
        if n_blok >= 1:
            parcalar = arr[: n_blok * blok].reshape(n_blok, blok)
            blok_rms = np.sqrt(np.mean(parcalar * parcalar, axis=1))
            tepe_50ms = float(np.max(blok_rms))
        else:
            tepe_50ms = rms_1s
        return rms_1s, tepe_50ms

    @staticmethod
    def imu_seviye_olc(accel_xyz: np.ndarray, fs: int = DEFAULT_FS) -> Tuple[float, float]:
        """5 Hz HPF sonrası (rms_g, tepe_g) büyüklük değerlerini döndürür."""
        arr = np.asarray(accel_xyz, dtype=np.float32)
        if arr.size == 0:
            return 0.0, 0.0
        hp = highpass_filter(arr, fs=fs, cutoff=HPF_CUTOFF_HZ, order=4)
        mag = compute_magnitude(hp)
        if mag.size == 0:
            return 0.0, 0.0
        rms_g = float(np.sqrt(np.mean(mag * mag)))
        tepe_g = float(np.max(mag))
        return rms_g, tepe_g

    def sifirla(self) -> None:
        self._kalib_ses_rms.clear()
        self._kalib_ses_tepe.clear()
        self._kalib_imu_rms.clear()
        self._kalib_imu_tepe.clear()
        self.taban_ses_rms = 0.0
        self.taban_ses_tepe = 0.0
        self.taban_imu_rms = 0.0
        self.taban_imu_tepe = 0.0
        self.kalibre_edildi = False

    def kalibrasyon_ornegi_ekle(
        self,
        ses_16k: np.ndarray,
        accel_xyz: np.ndarray,
        fs: int = DEFAULT_FS,
    ) -> None:
        s_rms, s_tepe = self.ses_seviye_olc(ses_16k)
        i_rms, i_tepe = self.imu_seviye_olc(accel_xyz, fs=fs)
        self._kalib_ses_rms.append(s_rms)
        self._kalib_ses_tepe.append(s_tepe)
        self._kalib_imu_rms.append(i_rms)
        self._kalib_imu_tepe.append(i_tepe)

    def kalibrasyonu_tamamla(self) -> Dict[str, float]:
        if self._kalib_ses_rms:
            self.taban_ses_rms = float(np.percentile(self._kalib_ses_rms, 90))
            self.taban_ses_tepe = float(np.percentile(self._kalib_ses_tepe, 90))
            # IMU tabanı için medyan + fiziksel üst sınır: açılış/dokunma sıçraması kapıyı kilitlemez
            self.taban_imu_rms = min(float(np.median(self._kalib_imu_rms)), self.max_taban_imu_rms)
            self.taban_imu_tepe = min(float(np.median(self._kalib_imu_tepe)), self.max_taban_imu_tepe)
        self.kalibre_edildi = True
        return {
            "taban_ses_rms": round(self.taban_ses_rms, 5),
            "taban_ses_tepe": round(self.taban_ses_tepe, 5),
            "taban_imu_rms": round(self.taban_imu_rms, 5),
            "taban_imu_tepe": round(self.taban_imu_tepe, 5),
        }

    def degerlendir(
        self,
        ses_16k: np.ndarray,
        accel_xyz: np.ndarray,
        fs: int = DEFAULT_FS,
    ) -> Dict[str, Any]:
        ses_rms, ses_tepe = self.ses_seviye_olc(ses_16k)
        imu_rms, imu_tepe = self.imu_seviye_olc(accel_xyz, fs=fs)

        ses_esik_rms = max(self.taban_ses_rms * self.ses_rms_carpan, self.min_ses_rms)
        ses_esik_tepe = max(self.taban_ses_tepe * self.ses_tepe_carpan, self.min_ses_tepe)
        ses_aktif = bool((ses_rms >= ses_esik_rms) or (ses_tepe >= ses_esik_tepe))

        imu_esik_rms = max(self.taban_imu_rms * self.imu_rms_carpan, self.min_imu_rms)
        imu_esik_tepe = max(self.taban_imu_tepe * self.imu_tepe_carpan, self.min_imu_tepe)
        imu_aktif = bool((imu_rms >= imu_esik_rms) or (imu_tepe >= imu_esik_tepe))

        return {
            "ses_aktif": ses_aktif,
            "imu_aktif": imu_aktif,
            "ses_rms": ses_rms,
            "ses_tepe": ses_tepe,
            "ses_esik_tepe": ses_esik_tepe,
            "imu_rms": imu_rms,
            "imu_tepe": imu_tepe,
            "imu_esik_tepe": imu_esik_tepe,
            "kalibre_edildi": self.kalibre_edildi,
        }


class SeismicTemporalTracker:
    """Ardışık IMU pencere olasılıklarını EMA ile yumuşatır; Motion Gate + Ritim Doğrulayıcı uygular."""

    def __init__(
        self,
        ema_alpha: float = 0.45,
        prob_threshold: float = 0.50,
        gyro_threshold_dps: float = 15.0,
        ref_rms_g: float = 0.02,
    ) -> None:
        self.ema_alpha = float(ema_alpha)
        self.prob_threshold = float(prob_threshold)
        self.gyro_threshold_dps = float(gyro_threshold_dps)
        self.ref_rms_g = float(ref_rms_g)
        self._ema_prob: float = 0.0
        self._consecutive_hits: int = 0

    def reset(self) -> None:
        self._ema_prob = 0.0
        self._consecutive_hits = 0

    def update(
        self,
        raw_knock_prob: float,
        rhythm_buffer_xyz: np.ndarray,
        gyro_buffer_dps: Optional[np.ndarray] = None,
        fs: int = DEFAULT_FS,
        imu_aktif: bool = True,
    ) -> Dict[str, Any]:
        device_moving = check_motion_gate(gyro_buffer_dps, threshold_dps=self.gyro_threshold_dps)
        if device_moving:
            self._consecutive_hits = 0
            self._ema_prob *= 0.5
            return {
                "durum": "CIHAZ_HAREKETLI",
                "cihaz_hareketli": True,
                "imu_aktif": bool(imu_aktif),
                "ham_olasilik": round(float(raw_knock_prob), 4),
                "yumusatilmis_olasilik": round(self._ema_prob, 4),
                "ardisik_isabet": 0,
                "ritim": {"is_rhythmic": False, "rhythm_score": 0.0, "num_peaks": 0, "estimated_hz": 0.0},
                "oncelik_puani": 0.0,
                "alarm": False,
            }

        if not imu_aktif:
            self._consecutive_hits = 0
            self._ema_prob *= 0.4
            return {
                "durum": "SESSIZLIK_KAPISI",
                "cihaz_hareketli": False,
                "imu_aktif": False,
                "ham_olasilik": 0.0,
                "yumusatilmis_olasilik": round(self._ema_prob, 4),
                "ardisik_isabet": 0,
                "ritim": {"is_rhythmic": False, "rhythm_score": 0.0, "num_peaks": 0, "estimated_hz": 0.0},
                "oncelik_puani": 0.0,
                "alarm": False,
            }

        self._ema_prob = self.ema_alpha * float(raw_knock_prob) + (1.0 - self.ema_alpha) * self._ema_prob
        if self._ema_prob >= self.prob_threshold:
            self._consecutive_hits += 1
        else:
            self._consecutive_hits = max(0, self._consecutive_hits - 1)

        rhythm = verify_rhythm(rhythm_buffer_xyz, fs=fs)
        hp = highpass_filter(rhythm_buffer_xyz, fs=fs, cutoff=HPF_CUTOFF_HZ)
        rel_level = min(2.0, float(np.sqrt(np.mean(compute_magnitude(hp) ** 2))) / max(self.ref_rms_g, 1e-6))
        continuity = min(1.0, self._consecutive_hits / 4.0)
        priority = float(self._ema_prob * (0.4 + 0.6 * continuity) * max(0.25, rel_level))

        if self._ema_prob >= self.prob_threshold and rhythm["is_rhythmic"]:
            durum = "YAPISAL_RITMIK_VURUS"
            alarm = True
        elif self._ema_prob >= self.prob_threshold:
            durum = "TEKIL_DARBE_BEKLEMEDE"
            alarm = False
        else:
            durum = "ARKA_PLAN"
            alarm = False

        return {
            "durum": durum,
            "cihaz_hareketli": False,
            "imu_aktif": True,
            "ham_olasilik": round(float(raw_knock_prob), 4),
            "yumusatilmis_olasilik": round(self._ema_prob, 4),
            "ardisik_isabet": int(self._consecutive_hits),
            "ritim": rhythm,
            "oncelik_puani": round(priority, 4),
            "alarm": alarm,
        }


class AudioTemporalTracker:
    """Saf V2 (8 sınıf) ses olasılıklarını EMA ile yumuşatır ve ardışık isabet izler."""

    def __init__(
        self,
        ema_alpha: float = 0.45,
        hit_threshold: float = 0.58,
        classes: Tuple[str, ...] = SES_V2_SINIFLARI,
    ) -> None:
        self.classes: Tuple[str, ...] = tuple(classes)
        if len(self.classes) != len(SES_V2_SINIFLARI):
            raise ValueError(
                f"AudioTemporalTracker yalnızca 8 sınıflı V2 modelini destekler; gelen: {len(self.classes)}"
            )
        self.ema_alpha = float(ema_alpha)
        self.hit_threshold = float(hit_threshold)
        self._num_classes = len(self.classes)
        self._bg_idx = self._num_classes - 1  # environmental_noise
        self._ema_probs = self._bos_olasilik()
        self._baslatildi = False
        self._hits: Dict[str, int] = {"insan_sesi": 0, "acil_vokal": 0, "zayif_vokal": 0}

    def _bos_olasilik(self) -> np.ndarray:
        arr = np.zeros(self._num_classes, dtype=np.float32)
        arr[self._bg_idx] = 1.0
        return arr

    def reset(self) -> None:
        self._ema_probs = self._bos_olasilik()
        self._baslatildi = False
        self._hits = {"insan_sesi": 0, "acil_vokal": 0, "zayif_vokal": 0}

    def update(self, raw_probs: np.ndarray, ses_aktif: bool = True) -> Dict[str, Any]:
        if ses_aktif:
            p = np.asarray(raw_probs, dtype=np.float32).reshape(-1)
            if p.shape[0] != self._num_classes:
                raise ValueError(
                    f"Beklenen V2 ses olasılık boyutu {self._num_classes}, gelen: {p.shape[0]}"
                )
        else:
            p = self._bos_olasilik()

        if not self._baslatildi:
            self._ema_probs = p.copy()
            self._baslatildi = True
        else:
            self._ema_probs = self.ema_alpha * p + (1.0 - self.ema_alpha) * self._ema_probs

        skor = hesapla_v2_insan_skoru(self._ema_probs)
        p_insan = skor["insan_skoru"]
        best_h_name = skor["en_yuksek_insan_sinif"]
        arkaplan_baskin = skor["arkaplan_baskin"]

        if ses_aktif and p_insan >= self.hit_threshold and not arkaplan_baskin:
            self._hits["insan_sesi"] += 1
            if best_h_name in _ACIL_VOKAL_SINIFLARI:
                self._hits["acil_vokal"] += 1
                self._hits["zayif_vokal"] = 0
            elif best_h_name in _ZAYIF_VOKAL_SINIFLARI:
                self._hits["zayif_vokal"] += 1
                self._hits["acil_vokal"] = 0
            else:
                self._hits["acil_vokal"] = 0
                self._hits["zayif_vokal"] = 0
        else:
            self._hits = {"insan_sesi": 0, "acil_vokal": 0, "zayif_vokal": 0}

        idx = int(np.argmax(self._ema_probs))
        sinif_adi = self.classes[idx]
        return {
            "sinif_idx": idx,
            "sinif_adi": sinif_adi,
            "en_yuksek_insan_sinif": best_h_name,
            "en_yuksek_insan_guven": skor["en_yuksek_insan_guven"],
            "arkaplan_baskin": arkaplan_baskin,
            "guven": float(self._ema_probs[idx]),
            "ema_olasiliklar": self._ema_probs.copy(),
            "ardisik_isabet": dict(self._hits),
            "ses_aktif": bool(ses_aktif),
            "dict_olasilik": {
                "insan_sesi": p_insan,
                "insan_toplam": skor["insan_toplam"],
                "non_help_speech": skor["non_help_speech"],
                "environmental_noise": skor["environmental_noise"],
                "arkaplan": skor["arkaplan"],
            },
        }


def _bayes_birlesik_guven(
    p_ses: float,
    p_imu: float,
    is_rhythmic: bool = False,
    rhythm_score: float = 0.0,
    zaman_uyumu: float = 1.0,
    prior: float = 0.08,
) -> float:
    """Bağımsız sensör olabilirlik oranlarıyla (LR) Bayesyen birleşik güven hesaplar."""
    eps = 1e-4
    pr = max(eps, min(1.0 - eps, float(prior)))
    odds = pr / (1.0 - pr)

    ps = max(0.05, min(0.985, float(p_ses)))
    pi = max(0.05, min(0.985, float(p_imu)))

    lr_ses = ps / (1.0 - ps)
    lr_imu = pi / (1.0 - pi)
    if is_rhythmic:
        r_bonus = 1.35 + 1.65 * max(0.0, min(1.0, float(rhythm_score)))
        lr_imu *= r_bonus

    z_weight = max(0.35, min(1.0, float(zaman_uyumu)))
    # Tek kanalda log-LR sönümlenmez; çift kanalda zaman uyumu yüksekse katkı büyür
    log_post = math.log(odds) + math.log(lr_ses) + (z_weight * math.log(lr_imu))
    log_post = max(-12.0, min(6.0, log_post))
    post = 1.0 / (1.0 + math.exp(-log_post))
    return float(max(0.0, min(0.995, post)))


def _tek_kanal_guven(p_kanal: float, is_rhythmic: bool = False, prior: float = 0.12) -> float:
    """Tek kanal Aşama-1 tespiti için muhafazakâr Bayesyen güven (Aşama-2'den düşük kalır)."""
    eps = 1e-4
    pk = max(0.05, min(0.96, float(p_kanal)))
    pr = max(eps, min(1.0 - eps, float(prior)))
    lr = (pk / (1.0 - pk)) * (1.25 if is_rhythmic else 1.0)
    log_post = max(-10.0, min(1.85, math.log(pr / (1.0 - pr)) + 0.72 * math.log(lr)))
    return float(max(0.0, min(0.86, 1.0 / (1.0 + math.exp(-log_post)))))


class CiftAsamaliDogrulayici:
    """Ses V2 (Aşama 1A) + IMU Sismik (Aşama 1B) -> Çift Aşamalı Doğrulama (Aşama 2) motoru."""

    def __init__(
        self,
        audio_thresh: float = 0.58,
        imu_thresh: float = 0.50,
        min_voice_hits: int = 2,
        min_imu_hits: int = 1,
        korelasyon_pencere_sn: float = 6.0,
    ) -> None:
        self.audio_thresh = float(audio_thresh)
        self.imu_thresh = float(imu_thresh)
        self.min_voice_hits = max(1, int(min_voice_hits))
        self.min_imu_hits = max(1, int(min_imu_hits))
        self.korelasyon_pencere_sn = max(0.0, float(korelasyon_pencere_sn))

        self._son_ses_onay_t: Optional[float] = None
        self._son_ses_guven: float = 0.0
        self._son_ses_sinif: str = ""

        self._son_imu_onay_t: Optional[float] = None
        self._son_imu_guven: float = 0.0
        self._son_imu_ritim_skoru: float = 0.0

    def reset(self) -> None:
        self._son_ses_onay_t = None
        self._son_ses_guven = 0.0
        self._son_ses_sinif = ""
        self._son_imu_onay_t = None
        self._son_imu_guven = 0.0
        self._son_imu_ritim_skoru = 0.0

    def degerlendir(
        self,
        audio_probs: Optional[Dict[str, float]],
        imu_prob: float,
        rhythm_info: Optional[Dict[str, Any]],
        device_moving: bool = False,
        audio_hits: Optional[Dict[str, int]] = None,
        imu_hits: int = 0,
        ses_aktif: bool = True,
        imu_aktif: bool = True,
        en_yuksek_insan_sinif: str = "",
        arkaplan_baskin: bool = False,
        timestamp_s: Optional[float] = None,
        senkron_fark_ms: float = 0.0,
    ) -> Dict[str, Any]:
        now = time.monotonic() if timestamp_s is None else float(timestamp_s)
        ap = audio_probs or {}
        ri = rhythm_info or {}

        p_voice = float(ap.get("insan_sesi", 0.0))
        p_non_help = float(ap.get("non_help_speech", 0.0))
        p_env = float(ap.get("environmental_noise", 0.0))
        p_imu = float(imu_prob)
        is_rhythmic = bool(ri.get("is_rhythmic", False))
        rhythm_score = float(ri.get("rhythm_score", 0.0))
        voice_hit_n = int((audio_hits or {}).get("insan_sesi", 0))
        imu_hit_n = int(imu_hits)
        sinif_etiket = en_yuksek_insan_sinif or self._son_ses_sinif or "help_speech"
        sinif_tr = SES_V2_ETIKETLERI_TR.get(sinif_etiket, sinif_etiket)

        if audio_hits is not None:
            ses_onay_anlik = bool(
                ses_aktif
                and p_voice >= self.audio_thresh
                and not arkaplan_baskin
                and voice_hit_n >= self.min_voice_hits
            )
        else:
            ses_onay_anlik = bool(ses_aktif and p_voice >= self.audio_thresh and not arkaplan_baskin)

        ses_aday = bool(
            ses_aktif
            and not arkaplan_baskin
            and not ses_onay_anlik
            and p_voice >= max(0.38, self.audio_thresh - 0.16)
        )

        imu_onay_anlik = bool(
            (not device_moving)
            and imu_aktif
            and p_imu >= self.imu_thresh
            and is_rhythmic
            and (imu_hit_n >= self.min_imu_hits or audio_hits is None)
        )
        imu_aday = bool(
            (not device_moving)
            and imu_aktif
            and not imu_onay_anlik
            and ((p_imu >= 0.70 and imu_hit_n >= 4) or (p_imu >= self.imu_thresh and imu_hit_n >= 2))
        )

        if device_moving:
            self._son_imu_onay_t = None
            self._son_imu_guven = 0.0
            self._son_imu_ritim_skoru = 0.0

        if ses_onay_anlik:
            self._son_ses_onay_t = now
            self._son_ses_guven = p_voice
            self._son_ses_sinif = sinif_etiket

        if imu_onay_anlik:
            self._son_imu_onay_t = now
            self._son_imu_guven = p_imu
            self._son_imu_ritim_skoru = rhythm_score

        # Korelasyon tutma penceresi
        ses_kalan = 0.0
        ses_tutulan = False
        if self.korelasyon_pencere_sn > 0.0 and self._son_ses_onay_t is not None:
            dt_s = max(0.0, now - self._son_ses_onay_t)
            if dt_s <= self.korelasyon_pencere_sn:
                ses_kalan = self.korelasyon_pencere_sn - dt_s
                ses_tutulan = True
            else:
                self._son_ses_onay_t = None
                self._son_ses_guven = 0.0

        imu_kalan = 0.0
        imu_tutulan = False
        if (not device_moving) and self.korelasyon_pencere_sn > 0.0 and self._son_imu_onay_t is not None:
            dt_i = max(0.0, now - self._son_imu_onay_t)
            if dt_i <= self.korelasyon_pencere_sn:
                imu_kalan = self.korelasyon_pencere_sn - dt_i
                imu_tutulan = True
            else:
                self._son_imu_onay_t = None
                self._son_imu_guven = 0.0
                self._son_imu_ritim_skoru = 0.0

        ses_etkin = ses_onay_anlik or ses_tutulan
        imu_etkin = imu_onay_anlik or imu_tutulan

        if ses_onay_anlik:
            ses_durum = "ONAYLANDI"
            ses_etkin_guven = p_voice
        elif ses_tutulan:
            ses_durum = "ONAYLANDI"
            ses_etkin_guven = self._son_ses_guven
        elif not ses_aktif:
            ses_durum = "SESSIZ"
            ses_etkin_guven = 0.0
        elif arkaplan_baskin:
            ses_durum = "GURULTU_ELENDI"
            ses_etkin_guven = p_voice
        elif ses_aday:
            ses_durum = "ADAY"
            ses_etkin_guven = p_voice
        else:
            ses_durum = "YOK"
            ses_etkin_guven = p_voice

        if device_moving:
            imu_durum = "HAREKET_BLOK"
            imu_etkin_guven = 0.0
        elif imu_onay_anlik:
            imu_durum = "ONAYLANDI"
            imu_etkin_guven = p_imu
        elif imu_tutulan:
            imu_durum = "ONAYLANDI"
            imu_etkin_guven = self._son_imu_guven
        elif not imu_aktif:
            imu_durum = "SESSIZ"
            imu_etkin_guven = 0.0
        elif imu_aday:
            imu_durum = "ADAY"
            imu_etkin_guven = p_imu
        else:
            imu_durum = "YOK"
            imu_etkin_guven = p_imu

        asama1_ses = {
            "onay": ses_etkin,
            "anlik_onay": ses_onay_anlik,
            "durum": ses_durum,
            "guven": round(p_voice, 4),
            "etkin_guven": round(ses_etkin_guven, 4),
            "sinif": sinif_etiket,
            "sinif_tr": sinif_tr,
            "ardisik_isabet": voice_hit_n,
            "non_help_speech": round(p_non_help, 4),
            "environmental_noise": round(p_env, 4),
            "arkaplan_baskin": bool(arkaplan_baskin),
            "tutma_kalan_sn": round(ses_kalan, 2),
        }
        asama1_imu = {
            "onay": imu_etkin,
            "anlik_onay": imu_onay_anlik,
            "durum": imu_durum,
            "guven": round(p_imu, 4),
            "etkin_guven": round(imu_etkin_guven, 4),
            "ardisik_isabet": imu_hit_n,
            "ritim_ok": is_rhythmic,
            "ritim_skoru": round(rhythm_score, 4),
            "tutma_kalan_sn": round(imu_kalan, 2),
        }

        if device_moving:
            return {
                "olay": "CIHAZ_HAREKETLI",
                "kanal": "motion_gate",
                "guven": 0.0,
                "oncelik": "YOK",
                "asama": 0,
                "asama2_onay": False,
                "dogrulama_durumu": "HAREKET_BLOK",
                "korelasyon_modu": "YOK",
                "korelasyon_farki_sn": 0.0,
                "senkron_fark_ms": round(float(senkron_fark_ms), 2),
                "asama1_ses": asama1_ses,
                "asama1_imu": asama1_imu,
                "aciklama": "Jiroskop hareket kapısı devrede; kart sabitlenene kadar doğrulama askıda.",
            }

        # AŞAMA 2: Çift Kanal Doğrulama (Eşzamanlı veya korelasyon penceresi içinde)
        if ses_etkin and imu_etkin:
            if ses_onay_anlik and imu_onay_anlik:
                korelasyon_modu = "ESZAMANLI"
                korelasyon_farki_sn = 0.0
                zaman_uyumu = 1.0
            else:
                korelasyon_modu = "ZAMAN_KORELASYONLU"
                t_s = now if ses_onay_anlik else (self._son_ses_onay_t or now)
                t_i = now if imu_onay_anlik else (self._son_imu_onay_t or now)
                korelasyon_farki_sn = abs(t_s - t_i)
                pencere = max(self.korelasyon_pencere_sn, 1e-6)
                zaman_uyumu = max(0.55, 1.0 - 0.45 * (korelasyon_farki_sn / pencere))

            combined = _bayes_birlesik_guven(
                p_ses=ses_etkin_guven,
                p_imu=imu_etkin_guven,
                is_rhythmic=True,
                rhythm_score=max(rhythm_score, self._son_imu_ritim_skoru),
                zaman_uyumu=zaman_uyumu,
            )
            mod_tr = "eşzamanlı" if korelasyon_modu == "ESZAMANLI" else f"{korelasyon_farki_sn:.1f} sn arayla"
            return {
                "olay": "DOGRULANMIS_KAZAZEDE",
                "kanal": "ses_v2+imu_cift_dogrulama",
                "guven": round(combined, 4),
                "oncelik": "KRITIK",
                "asama": 2,
                "asama2_onay": True,
                "dogrulama_durumu": "CIFT_ASAMA_ONAYLANDI",
                "korelasyon_modu": korelasyon_modu,
                "korelasyon_farki_sn": round(korelasyon_farki_sn, 2),
                "senkron_fark_ms": round(float(senkron_fark_ms), 2),
                "asama1_ses": asama1_ses,
                "asama1_imu": asama1_imu,
                "aciklama": f"Ses V2 ({sinif_tr}) ve ritmik IMU darbesi {mod_tr} doğrulandı.",
            }

        # AŞAMA 1A: Yalnızca Ses V2 onayı (IMU onayı bekleniyor)
        if ses_etkin:
            g = _tek_kanal_guven(ses_etkin_guven, is_rhythmic=False)
            return {
                "olay": "ASAMA_1_SES_ON_TESPIT",
                "kanal": "ses_v2_asama1",
                "guven": round(g, 4),
                "oncelik": "YUKSEK",
                "asama": 1,
                "asama2_onay": False,
                "dogrulama_durumu": "ASAMA_2_IMU_BEKLENIYOR",
                "korelasyon_modu": "TEK_KANAL",
                "korelasyon_farki_sn": 0.0,
                "senkron_fark_ms": round(float(senkron_fark_ms), 2),
                "asama1_ses": asama1_ses,
                "asama1_imu": asama1_imu,
                "aciklama": f"Ses V2 ({sinif_tr}) tespit edildi; kesin onay için IMU darbe doğrulaması bekleniyor.",
            }

        # AŞAMA 1B: Yalnızca IMU sismik onayı (Ses V2 onayı bekleniyor)
        if imu_etkin:
            g = _tek_kanal_guven(imu_etkin_guven, is_rhythmic=True)
            return {
                "olay": "ASAMA_1_IMU_ON_TESPIT",
                "kanal": "imu_sismik_asama1",
                "guven": round(g, 4),
                "oncelik": "YUKSEK",
                "asama": 1,
                "asama2_onay": False,
                "dogrulama_durumu": "ASAMA_2_SES_BEKLENIYOR",
                "korelasyon_modu": "TEK_KANAL",
                "korelasyon_farki_sn": 0.0,
                "senkron_fark_ms": round(float(senkron_fark_ms), 2),
                "asama1_ses": asama1_ses,
                "asama1_imu": asama1_imu,
                "aciklama": "Ritmik yapısal darbe algılandı; kesin onay için Ses V2 doğrulaması bekleniyor.",
            }

        # Aday izleme (eşiğin hemen altında tekil şüphe)
        if imu_aday or ses_aday:
            aday_g = max(p_imu if imu_aday else 0.0, p_voice if ses_aday else 0.0) * 0.72
            neden = "IMU darbe şüphesi" if imu_aday else f"Ses V2 ({sinif_tr}) ön adayı"
            return {
                "olay": "TEK_KANAL_SUPHE",
                "kanal": "aday_izleme",
                "guven": round(aday_g, 4),
                "oncelik": "ORTA",
                "asama": 1,
                "asama2_onay": False,
                "dogrulama_durumu": "ADAY_IZLENIYOR",
                "korelasyon_modu": "YOK",
                "korelasyon_farki_sn": 0.0,
                "senkron_fark_ms": round(float(senkron_fark_ms), 2),
                "asama1_ses": asama1_ses,
                "asama1_imu": asama1_imu,
                "aciklama": f"{neden} izleniyor; henüz aşama doğrulaması tamamlanmadı.",
            }

        aciklama = (
            "Arka plan konuşma/gürültü bastırıldı; canlı izleme sürüyor."
            if arkaplan_baskin
            else "İki kanalda da doğrulanmış kazazede izi yok."
        )
        return {
            "olay": "ARKA_PLAN",
            "kanal": "birlesik",
            "guven": round(max(p_imu, p_voice) * 0.5, 4),
            "oncelik": "YOK",
            "asama": 0,
            "asama2_onay": False,
            "dogrulama_durumu": "TEMIZ",
            "korelasyon_modu": "YOK",
            "korelasyon_farki_sn": 0.0,
            "senkron_fark_ms": round(float(senkron_fark_ms), 2),
            "asama1_ses": asama1_ses,
            "asama1_imu": asama1_imu,
            "aciklama": aciklama,
        }


def fuse_audio_imu(
    audio_probs: Optional[Dict[str, float]],
    imu_prob: float,
    rhythm_info: Dict[str, Any],
    device_moving: bool = False,
    audio_thresh: float = 0.58,
    imu_thresh: float = 0.50,
    audio_hits: Optional[Dict[str, int]] = None,
    min_voice_hits: int = 2,
    imu_hits: int = 0,
    ses_aktif: bool = True,
    imu_aktif: bool = True,
    en_yuksek_insan_sinif: str = "",
    arkaplan_baskin: bool = False,
) -> Dict[str, Any]:
    """Durumsuz tek-pencere V2 Ses + IMU çift aşamalı doğrulama çağrısı."""
    dogrulayici = CiftAsamaliDogrulayici(
        audio_thresh=audio_thresh,
        imu_thresh=imu_thresh,
        min_voice_hits=min_voice_hits,
        korelasyon_pencere_sn=0.0,
    )
    return dogrulayici.degerlendir(
        audio_probs=audio_probs,
        imu_prob=imu_prob,
        rhythm_info=rhythm_info,
        device_moving=device_moving,
        audio_hits=audio_hits,
        imu_hits=imu_hits,
        ses_aktif=ses_aktif,
        imu_aktif=imu_aktif,
        en_yuksek_insan_sinif=en_yuksek_insan_sinif,
        arkaplan_baskin=arkaplan_baskin,
    )
