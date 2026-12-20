"""Saf NumPy + Python stdlib tabanlı ses ön işleme (V2) ve WAV I/O modülü.

T3-GEM-O1 kartı üzerinde `scipy` veya `librosa` gerektirmeden yalnızca V2
(`gemstone_audio_v2.onnx`, 8 sınıf) için 3.0 sn (48000 örnek) -> `(1, 3, 64, 301)`
Slaney Mel + PCEN + Delta tensörlerini üretir.
"""

from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np

SR: int = 16000
N_FFT: int = 512
WIN_LEN: int = 400  # 25 ms
HOP_LEN: int = 160  # 10 ms
N_MELS: int = 64
FMIN: float = 50.0
FMAX: float = 8000.0

SES_V2_SINIFLARI: Tuple[str, ...] = (
    "help_speech",
    "weak_vocalization",
    "groaning",
    "screaming",
    "crying",
    "breathing",
    "non_help_speech",
    "environmental_noise",
)
INSAN_ALT_SINIFLARI = frozenset(SES_V2_SINIFLARI[:6])
ARKAPLAN_ALT_SINIFLARI = frozenset(("non_help_speech", "environmental_noise"))
SES_V2_ETIKETLERI_TR: Dict[str, str] = {
    "help_speech": "Yardım Çağrısı",
    "weak_vocalization": "Zayıf Ses",
    "groaning": "İnilti",
    "screaming": "Çığlık",
    "crying": "Ağlama",
    "breathing": "Nefes",
    "non_help_speech": "Yardım Dışı Konuşma",
    "environmental_noise": "Çevresel Gürültü",
}
SES_SINIFLARI: Tuple[str, ...] = SES_V2_SINIFLARI


def hesapla_v2_insan_skoru(probs: np.ndarray) -> Dict[str, Any]:
    """8 sınıflı V2 olasılık vektöründen arka plan bastırılmış insan sesi skoru üretir.

    6 insan sınıfının toplamı tek başına 2 arka plan sınıfına karşı öncül yanlılık
    yaratabildiğinden, toplam olasılık en baskın insan/arka plan oranıyla birleştirilir.
    """
    p = np.asarray(probs, dtype=np.float32).reshape(-1)
    if p.shape[0] != len(SES_V2_SINIFLARI):
        raise ValueError(f"Beklenen V2 sınıf sayısı {len(SES_V2_SINIFLARI)}, gelen: {p.shape[0]}")

    p_insan_ham = float(np.sum(p[:6]))
    p_non_help = float(p[6])
    p_env = float(p[7])
    p_arkaplan = float(p_non_help + p_env)

    en_yuksek_insan_idx = int(np.argmax(p[:6]))
    en_yuksek_insan = float(p[en_yuksek_insan_idx])
    en_yuksek_arkaplan = float(max(p_non_help, p_env))
    baskinlik = en_yuksek_insan / max(en_yuksek_insan + en_yuksek_arkaplan, 1e-6)

    insan_skoru = float(np.clip(0.55 * p_insan_ham + 0.45 * baskinlik, 0.0, 1.0))
    arkaplan_baskin = bool(en_yuksek_arkaplan > en_yuksek_insan and en_yuksek_arkaplan >= 0.40)

    return {
        "insan_skoru": insan_skoru,
        "insan_toplam": p_insan_ham,
        "non_help_speech": p_non_help,
        "environmental_noise": p_env,
        "arkaplan": p_arkaplan,
        "en_yuksek_insan_sinif": SES_V2_SINIFLARI[en_yuksek_insan_idx],
        "en_yuksek_insan_guven": en_yuksek_insan,
        "arkaplan_baskin": arkaplan_baskin,
    }

_F_SP: float = 200.0 / 3.0
_MIN_LOG_HZ: float = 1000.0
_MIN_LOG_MEL: float = _MIN_LOG_HZ / _F_SP
_LOGSTEP: float = float(np.log(6.4) / 27.0)


def _slaney_hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    f = np.asarray(hz, dtype=np.float64)
    return np.where(
        f >= _MIN_LOG_HZ,
        _MIN_LOG_MEL + np.log(np.maximum(f, 1e-10) / _MIN_LOG_HZ) / _LOGSTEP,
        f / _F_SP,
    )


def _slaney_mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    m = np.asarray(mel, dtype=np.float64)
    return np.where(
        m >= _MIN_LOG_MEL,
        _MIN_LOG_HZ * np.exp(_LOGSTEP * (m - _MIN_LOG_MEL)),
        _F_SP * m,
    )


def build_slaney_mel_filterbank(
    sr: int = SR,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = FMIN,
    fmax: float = FMAX,
) -> np.ndarray:
    """Slaney mel ölçeği ve alan normalizasyonlu mel filtre bankası."""
    fft_freqs = np.linspace(0.0, float(sr) / 2.0, n_fft // 2 + 1)
    mel_pts = _slaney_mel_to_hz(np.linspace(_slaney_hz_to_mel(fmin), _slaney_hz_to_mel(fmax), n_mels + 2))
    fdiff = np.diff(mel_pts)
    ramps = mel_pts[:, None] - fft_freqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    w = np.maximum(0.0, np.minimum(lower, upper))
    w *= (2.0 / (mel_pts[2 : n_mels + 2] - mel_pts[:n_mels]))[:, None]
    return w.astype(np.float32)


def build_centered_hann_window(n_fft: int = N_FFT, win_length: int = WIN_LEN) -> np.ndarray:
    """`n_fft` içine ortalanmış periyodik Hann penceresi (`inference_edge_v2.py` ile birebir)."""
    w = np.zeros(n_fft, dtype=np.float32)
    hann = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(win_length) / float(win_length))).astype(np.float32)
    off = (n_fft - win_length) // 2
    w[off : off + win_length] = hann
    return w


def _pcen(
    mel_enerji: np.ndarray,
    s: float = 0.04,
    eps: float = 1e-6,
    alpha: float = 0.98,
    delta: float = 2.0,
    r: float = 0.5,
) -> np.ndarray:
    """Kanal başına enerji normalizasyonu (durağan gürültüyü bastırır)."""
    m_arr = np.empty_like(mel_enerji)
    m_arr[:, 0] = mel_enerji[:, 0]
    one_minus_s = 1.0 - s
    for t in range(1, mel_enerji.shape[1]):
        m_arr[:, t] = one_minus_s * m_arr[:, t - 1] + s * mel_enerji[:, t]
    return ((mel_enerji / ((eps + m_arr) ** alpha) + delta) ** r - (delta ** r)).astype(np.float32)


def fix_length(x: np.ndarray, n: int) -> np.ndarray:
    """1B sesi ortaya sıfır dolgusu veya merkez kesimi ile tam `n` örneğe getirir."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if len(arr) >= n:
        s = (len(arr) - n) // 2
        return arr[s : s + n]
    out = np.zeros(n, dtype=np.float32)
    s = (n - len(arr)) // 2
    out[s : s + len(arr)] = arr
    return out


def sliding_windows(x: np.ndarray, clip_samples: int = 48000, hop_samples: int = 16000) -> List[np.ndarray]:
    """Ses kaydını sabit `clip_samples` pencerelere ayırır (kısa ise merkez sıfır dolgusu)."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if len(arr) <= clip_samples:
        return [fix_length(arr, clip_samples)]
    starts = list(range(0, len(arr) - clip_samples + 1, hop_samples))
    if starts[-1] != len(arr) - clip_samples:
        starts.append(len(arr) - clip_samples)
    return [arr[s : s + clip_samples] for s in starts]


class EdgeAudio3Ch:
    """`config_v2.json` ile bit-birebir (1, 3, 64, 301) float32 öznitelik çıkarıcı."""

    def __init__(self, config_or_path: Union[Dict[str, Any], str, Path]) -> None:
        if isinstance(config_or_path, (str, Path)):
            cfg = json.loads(Path(config_or_path).read_text(encoding="utf-8"))
        else:
            cfg = config_or_path
        a, f = cfg["audio"], cfg["features"]
        self.cfg = cfg
        self.sr: int = int(a["sample_rate"])
        self.clip_samples: int = int(a["clip_samples"])
        self.n_fft: int = int(f["n_fft"])
        self.hop: int = int(f["hop_length"])
        self.eps: float = float(f["log_eps"])
        self.n_frames: int = int(f["n_frames"])
        self.pcen_cfg: Dict[str, float] = dict(f["pcen"])
        self.clip_val: float = float(f.get("norm_clip", 6.0))
        self.window = build_centered_hann_window(self.n_fft, int(f["win_length"]))
        self.fb = build_slaney_mel_filterbank(
            self.sr, self.n_fft, int(f["n_mels"]), float(f["fmin"]), float(f["fmax"])
        )
        self.mean = np.asarray(cfg["normalization"]["mean"], dtype=np.float32)[:, :, None]
        self.std = np.asarray(cfg["normalization"]["std"], dtype=np.float32)[:, :, None]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if len(arr) != self.clip_samples:
            arr = fix_length(arr, self.clip_samples)
        pad = self.n_fft // 2
        padded = np.pad(arr, (pad, pad), mode="reflect")
        n = 1 + (len(padded) - self.n_fft) // self.hop
        idx = np.arange(self.n_fft)[None, :] + self.hop * np.arange(n)[:, None]
        frames = padded[idx] * self.window[None, :]
        spec = np.fft.rfft(frames, n=self.n_fft, axis=1)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        mel = (self.fb @ power.T).astype(np.float32)
        ch0 = np.log(mel + self.eps).astype(np.float32)
        ch1 = _pcen(mel, **self.pcen_cfg)
        ch2 = np.diff(ch0, axis=1, prepend=ch0[:, :1]).astype(np.float32)
        feat = np.stack([ch0, ch1, ch2], axis=0)
        feat = np.clip((feat - self.mean) / self.std, -self.clip_val, self.clip_val)
        return np.nan_to_num(feat[None], nan=0.0, posinf=self.clip_val, neginf=-self.clip_val).astype(np.float32)


def wav_oku_16k(yol: str | Path) -> np.ndarray:
    """16-bit/32-bit/8-bit PCM WAV dosyasını okur, mono ve 16 kHz float32 dizisine çevirir."""
    with wave.open(str(yol), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sw == 2:
        ham = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        ham = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        ham = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Desteklenmeyen WAV örnek genişliği ({sw} bayt): {yol}")

    if ch > 1:
        ham = ham.reshape(-1, ch).mean(axis=1)
    if sr != SR and len(ham) > 1:
        yeni_uzunluk = max(1, int(round(len(ham) * SR / float(sr))))
        ham = np.interp(
            np.linspace(0.0, len(ham) - 1, yeni_uzunluk, dtype=np.float64),
            np.arange(len(ham), dtype=np.float64),
            ham.astype(np.float64),
        ).astype(np.float32)
    return ham.astype(np.float32)


def wav_kaydet(dosya_yolu: str | Path, float_ses: np.ndarray, sr: int = SR) -> None:
    """[-1, 1] aralığındaki float32 sesi 16-bit mono WAV dosyası olarak kaydeder."""
    p = Path(dosya_yolu)
    p.parent.mkdir(parents=True, exist_ok=True)
    int16_ses = np.clip(np.asarray(float_ses, dtype=np.float32) * 32768.0, -32768, 32767).astype(np.int16)
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(int16_ses.tobytes())
