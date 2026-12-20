#!/usr/bin/env python3
"""Train the KulakNöbet CNN (docs/04). Runs in Colab (GPU) or locally on CPU for smoke tests.

Inputs: one or more manifest CSVs (file,label,split,group,source,licence[,...]); `file` is relative to the
manifest's folder. Labels: 'drone' / 'arka_plan'. Splits: train / val / test (test is only reported).
Features: src/ozellik.py (the board's NumPy front-end) -> exactly the same features as on the O1.

Outputs (in --cikis): model.pt, model.onnx, normalizasyon.json, esik.json, calib_200.npy, egitim_log.json,
karisiklik_val.json, karisiklik_test.json, manifest_kullanilan.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

BURASI = Path(__file__).resolve().parent
sys.path.insert(0, str(BURASI.parent / "src"))
sys.path.insert(0, str(BURASI))
import ozellik  # noqa: E402
from metrikler import fa_butcesi_esigi, kaynak_esigi, kaynak_raporu, karisiklik, ozet_metrikler, softmax  # noqa: E402
from model import KulakNobetCNN, kucuk_model, onnx_aktar, parametre_sayisi  # noqa: E402

W = ozellik.PENCERE
ETIKET = {"arka_plan": 0, "drone": 1}
ZOR_NEGATIF_KAYNAKLARI = {"fsd50k", "own", "own_bg"}      # oversampled background sources (hard negatives)
# Our USB mic on the O1 (kendi_veri_hazirla.py). hall_b is test/demo only and must never reach training.
KENDI_MIC_KAYNAKLARI = {"own", "own_bg", "own_rerecord", "hall_a"}
SADECE_TEST_KAYNAKLARI = {"hall_b"}
# 18 Dec two-device sessions: source = <place>_<device>, e.g. icsalon_iphone / icsalon_dji (one source per device, so
# --kaynak-denge balances per source AND per device). acikhava_* (outdoor) is test-only, never training/threshold.
KENDI_MIC_ONEKLERI = ("icsalon_", "arka_", "oda_")   # arka_/oda_<device>: stage-3 drone-off backgrounds (own mics)
SADECE_TEST_ONEKLERI = ("acikhava",)


def kendi_mic(kaynak: str) -> bool:
    return kaynak in KENDI_MIC_KAYNAKLARI or kaynak.startswith(KENDI_MIC_ONEKLERI)


def sadece_test(kaynak: str) -> bool:
    return kaynak in SADECE_TEST_KAYNAKLARI or kaynak.startswith(SADECE_TEST_ONEKLERI)


# ----------------------------------------------------------------------------- data

class Klip:
    __slots__ = ("ses", "etiket", "split", "grup", "kaynak", "dosya")

    def __init__(self, ses, etiket, split, grup, kaynak, dosya):
        self.ses, self.etiket, self.split, self.grup, self.kaynak, self.dosya = ses, etiket, split, grup, kaynak, dosya


def manifestleri_yukle(yollar: list[Path], log) -> list[Klip]:
    klipler, atlanan = [], Counter()
    for yol in yollar:
        kok = yol.parent
        with open(yol, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r["label"] not in ETIKET:
                    atlanan["label:" + r["label"]] += 1
                    continue
                x, sr = ozellik.wav_oku(kok / r["file"])
                if sr != ozellik.SR:
                    x = ozellik.yeniden_ornekle(x, sr, ozellik.SR)
                ses = np.clip(np.round(x * 32767.0), -32768, 32767).astype(np.int16)   # int16 in RAM
                klipler.append(Klip(ses, ETIKET[r["label"]], r["split"], r["group"], r["source"], str(kok / r["file"])))
    log(f"[veri] {len(klipler)} clips loaded; skipped {dict(atlanan)}")
    # leakage guard: a group must not appear in two splits
    g_split = defaultdict(set)
    for k in klipler:
        g_split[(k.kaynak, k.grup)].add(k.split)
    sizan = [g for g, s in g_split.items() if len(s) > 1]
    if sizan:
        raise ValueError(f"groups present in more than one split (leakage): {sizan[:5]}")
    return klipler


def f32(k: Klip) -> np.ndarray:
    return k.ses.astype(np.float32) / 32768.0


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


class Havuz:
    """Weighted clip pool: choose a source (balanced), then a clip weighted by min(duration, 10 s)."""

    def __init__(self, klipler: list[Klip], kaynak_agirlik: dict | None = None, tavan_s: float = 10.0):
        self.kaynaklar = defaultdict(list)
        for k in klipler:
            self.kaynaklar[k.kaynak].append(k)
        self.adlar = sorted(self.kaynaklar)
        a = np.array([(kaynak_agirlik or {}).get(s, 1.0) for s in self.adlar], dtype=np.float64)
        self.kaynak_p = a / a.sum() if len(a) else a
        self.klip_p = {}
        for s in self.adlar:
            # clip weight = duration capped at tavan_s (10 s default; a high cap ~ duration-proportional, so a few long
            # real recordings are not outweighed by many short clips of the same source)
            d = np.array([min(len(k.ses), tavan_s * ozellik.SR) for k in self.kaynaklar[s]], dtype=np.float64)
            self.klip_p[s] = d / d.sum()

    def __len__(self):
        return sum(len(v) for v in self.kaynaklar.values())

    def kaynaktan(self, rng, s: str) -> Klip:
        return self.kaynaklar[s][rng.choice(len(self.kaynaklar[s]), p=self.klip_p[s])]

    def sec(self, rng) -> Klip:
        return self.kaynaktan(rng, self.adlar[rng.choice(len(self.adlar), p=self.kaynak_p)])


def kirp(rng, x: np.ndarray, n: int = W) -> np.ndarray:
    if len(x) <= n:
        return x
    b = rng.integers(0, len(x) - n + 1)
    return x[b:b + n]


def arka_plan_penceresi(rng, havuz: Havuz) -> np.ndarray:
    """A real background bed of exactly W samples (tiles nothing; short clips are layered on a longer bed)."""
    for _ in range(20):
        k = havuz.sec(rng)
        if len(k.ses) >= W:
            return kirp(rng, f32(k))
    raise RuntimeError("no background clip >= 0.96 s available")


def yerlestir(rng, kisa: np.ndarray, yatak: np.ndarray) -> np.ndarray:
    """Mix a short clip into a background bed at a random offset (never zero-pad one class)."""
    y = yatak.copy()
    b = rng.integers(0, W - len(kisa) + 1)
    y[b:b + len(kisa)] += kisa
    return y


def snr_karistir(rng, sinyal: np.ndarray, yatak: np.ndarray, snr_db: float) -> np.ndarray:
    olcek = rms(sinyal) / (rms(yatak) * 10 ** (snr_db / 20.0))
    return sinyal + olcek * yatak


def rastgele_eq(rng, x: np.ndarray) -> np.ndarray:
    """1-3 peak/shelf-like gain bumps (+-6 dB) applied in the FFT domain (mic-response robustness)."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1.0 / ozellik.SR)
    lf = np.log2(np.maximum(f, 20.0))
    kazanc_db = np.zeros_like(f)
    for _ in range(rng.integers(1, 4)):
        merkez = rng.uniform(np.log2(60), np.log2(7000))
        g = rng.uniform(-6, 6)
        if rng.random() < 0.25:   # shelf
            kazanc_db += g / (1 + np.exp(-(lf - merkez) * 4 * rng.choice([-1, 1])))
        else:
            kazanc_db += g * np.exp(-0.5 * ((lf - merkez) / rng.uniform(0.3, 1.5)) ** 2)
    return np.fft.irfft(X * 10 ** (kazanc_db / 20.0), len(x)).astype(np.float32)


def rastgele_rir(rng, x: np.ndarray) -> np.ndarray:
    """Synthetic room impulse response: direct path + exponentially decaying noise tail (RT60 0.15-0.8 s)."""
    rt60 = rng.uniform(0.15, 0.8)
    n = int(rt60 * ozellik.SR)
    t = np.arange(n) / ozellik.SR
    h = rng.standard_normal(n) * np.exp(-6.9 * t / rt60) * rng.uniform(0.1, 0.5)
    h[0] = 1.0
    y = np.fft.irfft(np.fft.rfft(x, len(x) + n) * np.fft.rfft(h, len(x) + n), len(x) + n)[:len(x)]
    return (y * rms(x) / max(rms(y), 1e-9)).astype(np.float32)


def mikrofon_transfer(rng, x: np.ndarray) -> np.ndarray:
    """Microphone/channel transfer-function simulation (after Reuter et al., arXiv 2605.31329): random band limit
    (soft high-pass 60-400 Hz, soft low-pass 3-8 kHz) plus a gentle random tilt (+-3 dB/octave around 1 kHz)."""
    X = np.fft.rfft(x)
    f = np.maximum(np.fft.rfftfreq(len(x), 1.0 / ozellik.SR), 1.0)
    fh, fl = rng.uniform(60, 400), rng.uniform(3000, 8000)
    nh, nl = rng.integers(1, 4), rng.integers(1, 4)            # filter "orders" (slopes)
    h = 1.0 / np.sqrt(1.0 + (fh / f) ** (2 * nh)) / np.sqrt(1.0 + (f / fl) ** (2 * nl))
    egim = rng.uniform(-3, 3) * np.log2(f / 1000.0)
    return np.fft.irfft(X * h * 10 ** (egim / 20.0), len(x)).astype(np.float32)


def cihaz_tepkisi(rng, x: np.ndarray) -> np.ndarray:
    """Stronger synthetic DEVICE response (stand-in for device-impulse-response augmentation; no freely licensed
    device-IR set was used): random band limit (high-pass 40-600 Hz, low-pass 2.5-7.5 kHz, slopes 1-4), 2-5 random
    peaks/notches (+-10 dB, Q 0.7-6), a broad tilt (+-4 dB/oct) and, rarely, a soft limiter (cheap-preamp
    compression). Training only; features and the on-board graph are unchanged."""
    X = np.fft.rfft(x)
    f = np.maximum(np.fft.rfftfreq(len(x), 1.0 / ozellik.SR), 1.0)
    lf = np.log2(f)
    fh, fl = np.exp(rng.uniform(np.log(40), np.log(600))), rng.uniform(2500, 7500)
    h_db = -10 * np.log10(1.0 + (fh / f) ** (2 * rng.integers(1, 5))) - 10 * np.log10(1.0 + (f / fl) ** (2 * rng.integers(1, 5)))
    for _ in range(rng.integers(2, 6)):
        fc = np.log2(rng.uniform(100, 6000))
        bw = 1.0 / rng.uniform(0.7, 6.0)                       # bandwidth in octaves ~ 1/Q
        h_db += rng.uniform(-10, 10) * np.exp(-0.5 * ((lf - fc) / bw) ** 2)
    h_db += rng.uniform(-4, 4) * (lf - np.log2(1000.0))
    h_db = np.clip(h_db, -40, 12)
    y = np.fft.irfft(X * 10 ** (h_db / 20.0), len(x))
    y = y * rms(x) / max(rms(y), 1e-9)
    if rng.random() < 0.15:
        k = rng.uniform(2, 8)
        tepe = max(float(np.abs(y).max()), 1e-6)
        y = np.tanh(k * y / tepe)
        y = y * rms(x) / max(rms(y), 1e-9)
    return y.astype(np.float32)


def freq_mixstyle(xb: torch.Tensor, p: float, alfa: float = 0.3, eps: float = 1e-6) -> torch.Tensor:
    """Freq-MixStyle (Schmid et al., DCASE 2022): per-sample, per-MEL-BIN statistics over time are mixed with those
    of a random other sample in the batch (Beta(alfa, alfa)), for a random subset (prob p) of samples. Input
    (B, 1, T=96, F=64) normalised log-mel. Removes device/channel colouring from what the network can rely on."""
    if p <= 0:
        return xb
    B = xb.size(0)
    mu = xb.mean(dim=2, keepdim=True)                          # (B,1,1,F)
    sig = (xb.var(dim=2, keepdim=True) + eps).sqrt()
    xn = (xb - mu) / sig
    lam = torch.distributions.Beta(alfa, alfa).sample((B, 1, 1, 1)).to(xb.device)
    perm = torch.randperm(B, device=xb.device)
    mu2 = lam * mu + (1 - lam) * mu[perm]
    sig2 = lam * sig + (1 - lam) * sig[perm]
    uygula = (torch.rand(B, 1, 1, 1, device=xb.device) < p).float()
    return uygula * (xn * sig2 + mu2) + (1 - uygula) * xb


def perde_kaydir(rng, x: np.ndarray, en_fazla_yarim_ton: float = 1.0) -> np.ndarray:
    """Small pitch shift (+-1 semitone) by resampling with linear interpolation (also changes rotor rate/duration
    slightly, which is the variation we want)."""
    r = 2.0 ** (rng.uniform(-en_fazla_yarim_ton, en_fazla_yarim_ton) / 12.0)
    n = int(len(x) / r)
    return np.interp(np.arange(n) * r, np.arange(len(x)), x).astype(np.float32)


def spec_augment(rng, g: np.ndarray) -> np.ndarray:
    g = g.copy()
    for _ in range(2):
        w = rng.integers(0, 9)
        b = rng.integers(0, 64 - w + 1)
        g[:, b:b + w] = 0.0
    for _ in range(2):
        w = rng.integers(0, 13)
        b = rng.integers(0, 96 - w + 1)
        g[b:b + w, :] = 0.0
    return g


class EgitimKumesi(Dataset):
    """Infinite-style sampler: index only seeds the RNG (deterministic, worker-independent)."""

    def __init__(self, drone: Havuz, arka: Havuz, norm, n_ornek: int, tohum: int, artirma: bool = True,
                 kendi_arka: Havuz | None = None, kendi_karisim: float = 0.0, denge: dict | None = None,
                 cihaz_aug: float = 0.0, genel_arka: Havuz | None = None, kendi_gurultu: float = 0.0):
        self.drone, self.arka, self.norm, self.n, self.tohum, self.artirma = drone, arka, norm, n_ornek, tohum, artirma
        self.cihaz_aug = cihaz_aug        # prob. of the stronger device-response augmentation (0 = old behaviour)
        self.kendi_arka, self.kendi_karisim = kendi_arka, kendi_karisim   # our-mic backgrounds for noise mixing
        # stage 2b: with probability kendi_gurultu an OUR-mic clip (drone AND background) is mixed into a PUBLIC
        # background (FSD50K / DJI Flip / ITU) at SNR -10..+20 dB. Our only own-mic negatives are a quiet hall, so
        # without this the model can learn "our mic + not silent = drone"; here our mic + loud real noise is seen
        # with both labels, and only the propeller comb separates them. 0 = old behaviour (RNG stream unchanged).
        self.genel_arka, self.kendi_gurultu = genel_arka, kendi_gurultu
        self.epok = 0
        # per-source balance (--kaynak-denge): choose the SOURCE first (weights = denge), then 50/50 drone/background
        # inside every source that has both labels (background-only sources give background). A source/site/mic can
        # then never predict the label: e.g. "DJI Flip site = drone" or "hall acoustics = drone".
        self.denge_adlar, self.denge_p = None, None
        if denge:
            self.denge_adlar = sorted(set(drone.adlar) | set(arka.adlar))
            a = np.array([denge.get(s, 1.0) for s in self.denge_adlar], dtype=np.float64)
            self.denge_p = a / a.sum()

    def etiket_ve_klip(self, rng) -> tuple[int, Klip]:
        """(label, clip). Background clip None = draw a bed from the whole background pool (default scheme; keeps the
        RNG stream of earlier runs unchanged)."""
        if self.denge_adlar is None:
            etiket = int(rng.random() < 0.5)
            return etiket, (self.drone.sec(rng) if etiket else None)
        s = self.denge_adlar[rng.choice(len(self.denge_adlar), p=self.denge_p)]
        d, a = s in self.drone.kaynaklar, s in self.arka.kaynaklar
        etiket = int(rng.random() < 0.5) if (d and a) else int(d)
        if etiket:
            return 1, self.drone.kaynaktan(rng, s)
        for _ in range(20):
            k = self.arka.kaynaktan(rng, s)
            if len(k.ses) >= W:
                return 0, k
        return 0, None

    def etiket_paylari(self) -> dict:
        """Expected share of training windows per (source, label) under the current sampling scheme."""
        if self.denge_adlar is None:
            p = {f"{s}:drone": 0.5 * q for s, q in zip(self.drone.adlar, self.drone.kaynak_p)}
            p.update({f"{s}:arka_plan": 0.5 * q for s, q in zip(self.arka.adlar, self.arka.kaynak_p)})
        else:
            p = {}
            for s, q in zip(self.denge_adlar, self.denge_p):
                d, a = s in self.drone.kaynaklar, s in self.arka.kaynaklar
                if d:
                    p[f"{s}:drone"] = q * (0.5 if a else 1.0)
                if a:
                    p[f"{s}:arka_plan"] = q * (0.5 if d else 1.0)
        return {k: round(float(v), 4) for k, v in sorted(p.items())}

    def karisim_yatagi(self, rng) -> np.ndarray:
        """Background used for SNR mixing: with probability kendi_karisim from OUR mic's backgrounds."""
        if self.kendi_arka is not None and len(self.kendi_arka) and rng.random() < self.kendi_karisim:
            return arka_plan_penceresi(rng, self.kendi_arka)
        return arka_plan_penceresi(rng, self.arka)

    def __len__(self):
        return self.n

    def genel_gurultu(self, rng, x: np.ndarray, klip) -> np.ndarray | None:
        """Our-mic window mixed into a public background (see __init__), or None when the rule does not apply."""
        if not (self.artirma and self.kendi_gurultu > 0 and self.genel_arka is not None and klip is not None
                and kendi_mic(klip.kaynak) and len(x) == W and rng.random() < self.kendi_gurultu):
            return None
        return snr_karistir(rng, x, arka_plan_penceresi(rng, self.genel_arka), rng.uniform(-10, 20))

    def pencere(self, rng) -> tuple[np.ndarray, int]:
        etiket, klip = self.etiket_ve_klip(rng)
        if etiket:
            x = f32(klip)
            x = kirp(rng, x, int(W * 1.07) if self.artirma else W)       # a bit longer: room for pitch shift
            if self.artirma and rng.random() < 0.3:
                x = perde_kaydir(rng, x)
            x = x[:W]
            g = self.genel_gurultu(rng, x, klip)
            if g is not None:
                x = g
            elif len(x) < W:
                x = yerlestir(rng, x, self.karisim_yatagi(rng))
            elif self.artirma and rng.random() < 0.5:
                x = snr_karistir(rng, x, self.karisim_yatagi(rng), rng.uniform(-10, 20))
        else:
            x = kirp(rng, f32(klip)) if klip is not None else arka_plan_penceresi(rng, self.arka)
            g = self.genel_gurultu(rng, x, klip)
            if g is not None:
                x = g
            elif self.artirma and rng.random() < 0.3:
                x = x + self.karisim_yatagi(rng) * rng.uniform(0.1, 1.0)
        if self.artirma:
            x = x * 10 ** (rng.uniform(-12, 12) / 20.0)
            if rng.random() < 0.3:
                x = mikrofon_transfer(rng, x)
            if rng.random() < 0.5:
                x = rastgele_eq(rng, x)
            if rng.random() < 0.3:
                x = rastgele_rir(rng, x)
            if self.cihaz_aug > 0 and rng.random() < self.cihaz_aug:
                x = cihaz_tepkisi(rng, x)
            x = np.clip(x, -1.0, 1.0)
        return x.astype(np.float32), etiket

    def __getitem__(self, i):
        rng = np.random.default_rng([self.tohum, self.epok, i])
        x, etiket = self.pencere(rng)
        g = ozellik.normalize(ozellik.log_mel(x), *self.norm)
        if self.artirma:
            g = spec_augment(rng, g)
        return torch.from_numpy(g[None]), etiket


def sabit_pencereler(klipler: list[Klip], en_fazla: int = 20) -> tuple[list[np.ndarray], list[int], list[str]]:
    """Deterministic non-overlapping windows for val/test (clips shorter than W are centred on nothing: skipped)."""
    X, y, kaynak = [], [], []
    for k in klipler:
        x = f32(k)
        if len(x) < W:
            continue
        ws = ozellik.pencereler(x, W)
        if len(ws) > en_fazla:
            ws = ws[np.linspace(0, len(ws) - 1, en_fazla).round().astype(int)]
        for w in ws:
            X.append(w)
            y.append(k.etiket)
            kaynak.append(k.kaynak)
    return X, y, kaynak


def normalizasyon_hesapla(kume: EgitimKumesi, n: int, tohum: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng([tohum, 999])
    eski = kume.artirma
    kume.artirma = False
    lm = np.stack([ozellik.log_mel(kume.pencere(rng)[0]) for _ in range(n)]).astype(np.float64)
    kume.artirma = eski
    return lm.reshape(-1, 64).mean(0), lm.reshape(-1, 64).std(0)


# ----------------------------------------------------------------------------- train / eval

@torch.no_grad()
def tahmin(model, G: np.ndarray, cihaz, batch=256) -> np.ndarray:
    model.eval()
    cikis = []
    for i in range(0, len(G), batch):
        cikis.append(model(torch.from_numpy(G[i:i + batch]).to(cihaz)).float().cpu().numpy())
    return np.concatenate(cikis) if cikis else np.zeros((0, 2), np.float32)


def degerlendir(logit: np.ndarray, y: np.ndarray, esik: float) -> dict:
    p = softmax(logit)[:, 1]
    return ozet_metrikler(y, p, esik)


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=BURASI, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, nargs="+", required=True)
    ap.add_argument("--cikis", type=Path, required=True)
    ap.add_argument("--epok", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--ornek-epok", type=int, default=20000, help="training windows drawn per epoch")
    ap.add_argument("--mixup", type=float, default=0.2)
    ap.add_argument("--fa-butce", type=float, default=0.02, help="false-positive-rate budget on val negatives")
    ap.add_argument("--zor-negatif-agirlik", type=float, default=2.0)
    ap.add_argument("--cihaz", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--isci", type=int, default=2)
    ap.add_argument("--tohum", type=int, default=1234)
    ap.add_argument("--kucuk", action="store_true", help="ablation: 16/32/64/128 channels")
    ap.add_argument("--norm-ornek", type=int, default=4000)
    ap.add_argument("--devam", action="store_true", help="resume from <cikis>/checkpoint.pt (after a disconnect)")
    ap.add_argument("--asama", type=int, choices=(1, 2), default=1,
                    help="1: public data only (zero-shot model); 2: fine-tune on our-mic data (needs --baslangic)")
    ap.add_argument("--baslangic", type=Path, help="stage 2: stage-1 run folder (model.pt + normalizasyon.json)")
    ap.add_argument("--kaynak-agirlik", default="",
                    help="per-source sampling weights, e.g. own_rerecord=3,hall_a=3; label-specific: dji_flip:arka_plan=2 "
                         "(with --kaynak-denge: weight of choosing the source)")
    ap.add_argument("--kaynak-denge", action="store_true",
                    help="choose the source first, then 50/50 drone/background inside every source with both labels "
                         "(no source/site/mic can predict the label)")
    ap.add_argument("--klip-tavan-s", type=float, default=10.0,
                    help="clip sampling weight = min(duration, this) seconds; high (e.g. 600) = duration-proportional")
    ap.add_argument("--esik-modu", choices=("havuz", "kaynak"), default="havuz",
                    help="havuz: FPR budget on all val negatives pooled; kaynak: budget must hold for EVERY val source "
                         "with >= --esik-min-negatif negatives (also used for best-epoch selection)")
    ap.add_argument("--esik-min-negatif", type=int, default=100)
    ap.add_argument("--val-pencere", type=int, default=20, help="max fixed windows per val clip (test stays 20)")
    ap.add_argument("--freq-mixstyle", type=float, default=0.0,
                    help="probability per sample of Freq-MixStyle (training only; 0 = off, e.g. 0.6)")
    ap.add_argument("--mixstyle-alfa", type=float, default=0.3)
    ap.add_argument("--cihaz-aug", type=float, default=0.0,
                    help="probability of the stronger synthetic device-response augmentation (0 = off, e.g. 0.5)")
    ap.add_argument("--kendi-karisim", type=float, default=0.5,
                    help="probability that the SNR-mixing background comes from our mic (if such clips exist)")
    ap.add_argument("--kendi-gurultu", type=float, default=0.0,
                    help="probability that an our-mic training window (drone or background) is mixed into a PUBLIC "
                         "background at SNR -10..+20 dB (needs --kaynak-denge for the background side)")
    ap.add_argument("--secim", choices=("f1", "makro"), default="f1",
                    help="model selection on val: f1 = pooled F1 at the budget threshold; makro = mean recall over "
                         "ALL val drone sources at the threshold that keeps every background source within budget "
                         "(forgetting a public source costs as much as missing our own drone)")
    ap.add_argument("--sabir", type=int, default=0, help="early stopping: epochs without a better val score (0 = off)")
    ap.add_argument("--dondur", type=int, default=0, help="freeze the first N CNN stages (weights + BN statistics)")
    args = ap.parse_args()

    args.cikis.mkdir(parents=True, exist_ok=True)
    kayit = []

    def log(s):
        print(s, flush=True)
        kayit.append(s)

    random.seed(args.tohum)
    np.random.seed(args.tohum)
    torch.manual_seed(args.tohum)
    cihaz = torch.device(args.cihaz)
    log(f"[ortam] python {platform.python_version()} torch {torch.__version__} numpy {np.__version__} cihaz {cihaz} "
        f"tohum {args.tohum}")

    klipler = manifestleri_yukle(args.manifest, log)
    sayim = Counter((k.split, k.kaynak, k.etiket) for k in klipler)
    sure = defaultdict(float)
    for k in klipler:
        sure[(k.split, k.kaynak, k.etiket)] += len(k.ses) / ozellik.SR
    veri_ozeti = [{"split": s, "kaynak": src, "etiket": e, "klip": n, "saat": round(sure[(s, src, e)] / 3600, 3)}
                  for (s, src, e), n in sorted(sayim.items())]
    for r in veri_ozeti:
        log(f"[veri] {r}")
    with open(args.cikis / "manifest_kullanilan.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "label", "split", "group", "source"])
        for k in klipler:
            w.writerow([k.dosya, k.etiket, k.split, k.grup, k.kaynak])

    sizinti = [k.dosya for k in klipler if sadece_test(k.kaynak) and k.split != "test"]
    if sizinti:
        raise ValueError(f"test-only sources (hall B / acikhava) outside the test split: {sizinti[:3]}")
    if args.asama == 1:
        # stage 1 = zero-shot model: public data only; our-mic clips may be EVALUATED (val/test) but never trained on
        kendi_egitim = [k.dosya for k in klipler if k.split == "train" and kendi_mic(k.kaynak)]
        if kendi_egitim:
            raise ValueError(f"stage 1 must not train on our-mic data ({len(kendi_egitim)} clips, e.g. {kendi_egitim[0]})")
    elif not args.baslangic:
        raise ValueError("stage 2 needs --baslangic <stage-1 run folder>")
    tr = [k for k in klipler if k.split == "train"]
    va = [k for k in klipler if k.split == "val"]
    te = [k for k in klipler if k.split == "test"]
    tr_d, tr_a = [k for k in tr if k.etiket == 1], [k for k in tr if k.etiket == 0]
    if not tr_d or not tr_a or not va:
        raise ValueError("need train drone, train background and val clips")
    ek_agirlik = {a.split("=")[0].strip(): float(a.split("=")[1]) for a in args.kaynak_agirlik.split(",") if "=" in a}
    arka_agirlik = {s: ek_agirlik.get(f"{s}:arka_plan", ek_agirlik.get(
                        s, args.zor_negatif_agirlik if s in ZOR_NEGATIF_KAYNAKLARI else 1.0))
                    for s in {k.kaynak for k in tr_a}}
    drone_agirlik = {s: ek_agirlik.get(f"{s}:drone", ek_agirlik.get(s, 1.0)) for s in {k.kaynak for k in tr_d}}
    denge = None
    if args.kaynak_denge:
        if any(":" in a for a in ek_agirlik):
            raise ValueError("--kaynak-denge takes plain per-source weights (label balance is fixed at 50/50 per source)")
        denge = {s: ek_agirlik.get(s, 1.0) for s in {k.kaynak for k in tr}}
    kendi_arka = [k for k in tr_a if kendi_mic(k.kaynak)]
    genel_arka = [k for k in tr_a if not kendi_mic(k.kaynak)]
    log(f"[veri] stage {args.asama}; source weights drone {drone_agirlik} background {arka_agirlik}; "
        f"our-mic backgrounds for mixing: {len(kendi_arka)} clips (p={args.kendi_karisim})")
    kume = EgitimKumesi(Havuz(tr_d, drone_agirlik, args.klip_tavan_s), Havuz(tr_a, arka_agirlik, args.klip_tavan_s), None,
                        args.ornek_epok, args.tohum, kendi_arka=Havuz(kendi_arka, None, args.klip_tavan_s) if kendi_arka else None,
                        kendi_karisim=args.kendi_karisim, denge=denge, cihaz_aug=args.cihaz_aug,
                        genel_arka=Havuz(genel_arka, arka_agirlik, args.klip_tavan_s) if genel_arka else None,
                        kendi_gurultu=args.kendi_gurultu)
    if args.kendi_gurultu > 0:
        log(f"[artirma] our-mic windows mixed into public backgrounds p={args.kendi_gurultu} "
            f"({len(genel_arka)} clips from {sorted({k.kaynak for k in genel_arka})})")
    log(f"[artirma] freq-mixstyle p={args.freq_mixstyle} alfa={args.mixstyle_alfa}; device-response aug p={args.cihaz_aug}")
    log(f"[veri] sampling {'per-source balanced' if denge else 'label-first'}; clip cap {args.klip_tavan_s} s; "
        f"expected training share per source:label {kume.etiket_paylari()}")

    ckpt_yolu = args.cikis / "checkpoint.pt"
    ckpt = torch.load(ckpt_yolu, map_location="cpu", weights_only=False) if args.devam and ckpt_yolu.exists() else None
    if ckpt is not None:
        kimlik = ckpt["kimlik"]
        ort, std = np.asarray(ckpt["norm"][0]), np.asarray(ckpt["norm"][1])
        log(f"[devam] resuming {kimlik} after epoch {ckpt['epok']}")
    elif args.asama == 2:
        # keep stage-1 normalisation: the fine-tuned network expects the same input statistics
        kimlik = f"kn-{time.strftime('%Y%m%d%H%M%S')}-s{args.tohum}-a2"
        n1 = json.loads((args.baslangic / "normalizasyon.json").read_text(encoding="utf-8"))
        ort, std = np.asarray(n1["ortalama"], np.float64), np.asarray(n1["std"], np.float64)
        log(f"[asama2] normalisation and initial weights from {args.baslangic} ({n1.get('model_kimligi')})")
    else:
        kimlik = f"kn-{time.strftime('%Y%m%d%H%M%S')}-s{args.tohum}-a1"
        ort, std = normalizasyon_hesapla(kume, args.norm_ornek, args.tohum)
        std = np.maximum(std, 1e-5)
    kume.norm = (ort, std)
    (args.cikis / "normalizasyon.json").write_text(json.dumps(
        {"model_kimligi": kimlik, "ortalama": [float(v) for v in ort], "std": [float(v) for v in std],
         "aciklama": f"per-mel-bin mean/std of log-mel over {args.norm_ornek} unaugmented training windows"},
        indent=1) + "\n", encoding="utf-8")

    def esik_bul(y, p):
        if args.esik_modu == "kaynak":
            return kaynak_esigi(y, p, kv, args.fa_butce, args.esik_min_negatif)[0]
        return fa_butcesi_esigi(y, p, args.fa_butce)

    def ozellikler(X):
        return np.stack([ozellik.normalize(ozellik.log_mel(x), ort, std)[None] for x in X]).astype(np.float32) \
            if X else np.zeros((0, 1, 96, 64), np.float32)

    Xv, yv, kv = sabit_pencereler(va, args.val_pencere)
    Gv, yv = ozellikler(Xv), np.array(yv)
    Xt, yt, kt = sabit_pencereler(te)
    Gt, yt = ozellikler(Xt), np.array(yt)
    log(f"[veri] val windows {len(yv)} (drone {int(yv.sum())}), test windows {len(yt)} (drone {int(yt.sum()) if len(yt) else 0})")

    model = (kucuk_model() if args.kucuk else KulakNobetCNN()).to(cihaz)
    if args.asama == 2 and ckpt is None:
        model.load_state_dict(torch.load(args.baslangic / "model.pt", map_location=cihaz, weights_only=True))
    log(f"[model] params {parametre_sayisi(model)}")
    donuk = list(model.govde[:args.dondur]) if args.dondur > 0 else []
    for asama in donuk:
        for prm in asama.parameters():
            prm.requires_grad_(False)
    if donuk:
        log(f"[model] frozen: first {len(donuk)} stage(s), trainable params "
            f"{sum(q.numel() for q in model.parameters() if q.requires_grad)}")
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr, weight_decay=args.wd)
    adim_epok = math.ceil(args.ornek_epok / args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epok * adim_epok)
    yukleyici = DataLoader(kume, batch_size=args.batch, shuffle=False, num_workers=args.isci,
                           drop_last=True, pin_memory=cihaz.type == "cuda")
    beta = torch.distributions.Beta(args.mixup, args.mixup) if args.mixup > 0 else None

    gecmis, en_iyi, en_iyi_durum, en_iyi_epok, bas_epok = [], (-1.0, -1.0), None, -1, 0
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        torch.set_rng_state(ckpt["torch_rng"])
        gecmis, en_iyi, en_iyi_durum, en_iyi_epok = ckpt["gecmis"], tuple(ckpt["en_iyi"]), ckpt["en_iyi_durum"], ckpt["en_iyi_epok"]
        bas_epok = ckpt["epok"] + 1
    for epok in range(bas_epok, args.epok):
        kume.epok = epok
        model.train()
        for asama in donuk:
            asama.eval()               # frozen stages keep their BatchNorm running statistics
        t0, kayip_top, n = time.time(), 0.0, 0
        for xb, yb in yukleyici:
            xb, yb = xb.to(cihaz, non_blocking=True), yb.to(cihaz)
            hedef = F.one_hot(yb, 2).float()
            xb = freq_mixstyle(xb, args.freq_mixstyle, args.mixstyle_alfa)
            if beta is not None:
                lam = float(beta.sample())
                perm = torch.randperm(xb.size(0), device=cihaz)
                xb = lam * xb + (1 - lam) * xb[perm]
                hedef = lam * hedef + (1 - lam) * hedef[perm]
            kayip = -(hedef * F.log_softmax(model(xb), 1)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            opt.step()
            sched.step()
            kayip_top += kayip.item() * xb.size(0)
            n += xb.size(0)
        lv = tahmin(model, Gv, cihaz)
        pv = softmax(lv)[:, 1]
        esik = esik_bul(yv, pv)
        m = ozet_metrikler(yv, pv, esik)
        vk = kaynak_raporu(yv, pv, kv, esik)
        makro = float(np.mean([v["duyarlilik"] for v in vk.values() if v["duyarlilik"] is not None]))
        satir = {"epok": epok, "kayip": kayip_top / max(n, 1), "val_f1_butce": m["f1"], "val_esik": esik,
                 "val_fpr": m["yanlis_pozitif_orani"], "val_duyarlilik": m["duyarlilik"], "val_auc": m["roc_auc"],
                 "val_makro_duyarlilik": makro, "sure_s": round(time.time() - t0, 1),
                 # source-level check: per val source [FPR, recall] at this epoch's threshold
                 "val_kaynak": {k: [v["fpr"], v["duyarlilik"]] for k, v in vk.items()}}
        gecmis.append(satir)
        log("[epok] " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in satir.items()}))
        puan = (makro, m["roc_auc"]) if args.secim == "makro" else (m["f1"], m["roc_auc"])
        if puan > en_iyi:
            en_iyi = puan
            en_iyi_durum = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            en_iyi_epok = epok
        gecici = ckpt_yolu.with_suffix(".tmp")
        torch.save({"epok": epok, "kimlik": kimlik, "norm": (ort.tolist(), std.tolist()), "model": model.state_dict(),
                    "opt": opt.state_dict(), "sched": sched.state_dict(), "torch_rng": torch.get_rng_state(),
                    "gecmis": gecmis, "en_iyi": list(en_iyi), "en_iyi_durum": en_iyi_durum,
                    "en_iyi_epok": en_iyi_epok, "args": vars(args)}, gecici)
        gecici.replace(ckpt_yolu)      # atomic: a disconnect never leaves a half-written checkpoint
        if args.sabir > 0 and epok - en_iyi_epok >= args.sabir:
            log(f"[erken] no better val score for {args.sabir} epochs (best epoch {en_iyi_epok}); stopping")
            break

    model.load_state_dict(en_iyi_durum)
    torch.save(en_iyi_durum, args.cikis / "model.pt")
    lv = tahmin(model, Gv, cihaz)
    pv = softmax(lv)[:, 1]
    t_on = esik_bul(yv, pv)
    t_off = round(0.6 * t_on, 6)     # decision 16 Dec: t_off = 0.6*t_on (a fixed floor broke t_off < t_on for low t_on)
    assert 0 < t_off < t_on, f"invalid hysteresis thresholds t_on={t_on} t_off={t_off}"
    esik_json = {"model_kimligi": kimlik, "esik": t_on, "t_on": t_on, "t_off": t_off, "k": 3, "n": 4, "kapatma": 4,
                 "fa_butce": args.fa_butce,
                 "esik_modu": args.esik_modu,
                 "aciklama": ("t_on: smallest threshold with val FPR <= fa_butce " +
                              ("for EVERY val source with >= %d negatives (worst source decides)" % args.esik_min_negatif
                               if args.esik_modu == "kaynak" else "on all val negatives pooled") +
                              " (best epoch); t_off = 0.6*t_on heuristic until continuous validation streams exist. "
                              "Never tuned on test-seti/.")}
    (args.cikis / "esik.json").write_text(json.dumps(esik_json, indent=1) + "\n", encoding="utf-8")
    mv = ozet_metrikler(yv, pv, t_on)
    (args.cikis / "karisiklik_val.json").write_text(json.dumps(mv, indent=1) + "\n", encoding="utf-8")
    ozet = {"model_kimligi": kimlik, "asama": args.asama, "baslangic": str(args.baslangic or ""), "en_iyi_epok": en_iyi_epok, "val": {k: mv[k] for k in ("f1", "kesinlik", "duyarlilik", "dengeli_dogruluk",
                                                                   "roc_auc", "yanlis_pozitif_orani")},
            "esik": t_on, "esik_modu": args.esik_modu, "val_kaynak": kaynak_raporu(yv, pv, kv, t_on)}
    if args.esik_modu == "kaynak":
        ozet["val_kaynak_esikleri"] = kaynak_esigi(yv, pv, kv, args.fa_butce, args.esik_min_negatif)[1]
    if len(yt):
        lt = tahmin(model, Gt, cihaz)
        pt = softmax(lt)[:, 1]
        mt = ozet_metrikler(yt, pt, t_on)
        (args.cikis / "karisiklik_test.json").write_text(json.dumps(mt, indent=1) + "\n", encoding="utf-8")
        ozet["test"] = {k: mt[k] for k in ("f1", "kesinlik", "duyarlilik", "dengeli_dogruluk", "roc_auc")}
        ozet["test_kaynak"] = {}
        for s in sorted(set(kt)):
            i = np.array([k == s for k in kt])
            ozet["test_kaynak"][s] = {"n": int(i.sum()), **{k: v for k, v in
                                      ozet_metrikler(yt[i], pt[i], t_on).items() if k in ("f1", "dengeli_dogruluk",
                                                                                          "tp", "fp", "tn", "fn")}}
        ozet["test_kaynak_fpr"] = kaynak_raporu(yt, pt, kt, t_on)
    log("[ozet] " + json.dumps(ozet))

    # ONNX export (+ check against PyTorch on CPU if onnxruntime is available)
    try:
        onnx_yolu = onnx_aktar(model.cpu(), args.cikis / "model.onnx", meta={"model_kimligi": kimlik})
    except ImportError as hata:
        onnx_yolu = None
        log(f"[onnx] export SKIPPED ({hata}); install onnx (Colab/WSL) and re-export from model.pt")
    try:
        if onnx_yolu is None:
            raise ImportError("no model.onnx")
        import onnxruntime as ort_rt
        s = ort_rt.InferenceSession(str(onnx_yolu), providers=["CPUExecutionProvider"])
        n_k = min(32, len(Gv))
        lo = np.concatenate([s.run(None, {"giris": Gv[i:i + 1]})[0] for i in range(n_k)])
        fark = float(np.abs(lo - tahmin(model, Gv[:n_k], torch.device("cpu"))).max())
        log(f"[onnx] max |onnx - torch| logit diff on {n_k} val windows: {fark:.2e}")
        ozet["onnx_torch_fark"] = fark
    except ImportError:
        log("[onnx] onnxruntime/model.onnx not available; skipped ONNX-vs-torch check")

    # 200 real calibration windows from TRAINING data: ~70 drone, ~70 noise, ~60 quiet (lowest RMS of 2000 bg)
    rng = np.random.default_rng([args.tohum, 200])
    kume.artirma = False
    drone_w, gurultu_w = [], []
    while len(drone_w) < 70 or len(gurultu_w) < 2000:
        x, e = kume.pencere(rng)
        if e and len(drone_w) < 70:
            drone_w.append(x)
        elif not e and len(gurultu_w) < 2000:
            gurultu_w.append(x)
    sira = np.argsort([rms(x) for x in gurultu_w])
    sessiz = [gurultu_w[i] for i in sira[:60]]
    gurultu = [gurultu_w[i] for i in rng.choice(sira[60:], 70, replace=False)]
    calib = ozellikler(drone_w + gurultu + sessiz)
    assert calib.shape == (200, 1, 96, 64)
    np.save(args.cikis / "calib_200.npy", calib.astype(np.float32), allow_pickle=False)
    log(f"[calib] calib_200.npy {calib.shape} (70 drone / 70 noise / 60 quiet, training split)")

    (args.cikis / "egitim_log.json").write_text(json.dumps(
        {"args": {k: str(v) for k, v in vars(args).items()}, "git_commit": git_commit(), "veri": veri_ozeti,
         "gecmis": gecmis, "ozet": ozet, "kayit": kayit}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"[bitti] outputs in {args.cikis}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
