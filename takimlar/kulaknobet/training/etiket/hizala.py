"""Offset between two devices of the same session: coarse (energy envelope xcorr, +-max_s) then fine (waveform xcorr
on 60 s segments near the start and the end -> drift). Positive offset = event at ref time t is at t + offset in
the other file.  usage: python hizala.py <ref_16k.wav> <other_16k.wav> [max_s]"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import ozellik as oz  # noqa: E402

SR = 16000


def zarf(x, hz=100):
    sos = butter(4, [150, 4000], "bandpass", fs=SR, output="sos")
    y = sosfiltfilt(sos, x)
    h = SR // hz
    e = np.log10(np.add.reduceat(y[: len(y) // h * h] ** 2, np.arange(0, len(y) // h * h, h)) + 1e-10)
    return (e - e.mean()) / (e.std() + 1e-9)


def xc(a, b):
    """lag L maximising sum a[n] b[n+L]"""
    c = fftconvolve(b, a[::-1], mode="full")
    lags = np.arange(-len(a) + 1, len(b))
    return c, lags


def main():
    r, _ = oz.wav_oku(sys.argv[1])
    o, _ = oz.wav_oku(sys.argv[2])
    mx = float(sys.argv[3]) if len(sys.argv) > 3 else 120
    er, eo = zarf(r), zarf(o)
    c, lags = xc(er, eo)
    m = np.abs(lags) <= mx * 100
    L = lags[m][np.argmax(c[m])]
    kaba = L / 100
    cm = c[m]
    tepe = (cm.max() - np.median(cm)) / (cm.std() + 1e-9)
    sonuc = {"coarse_offset_s": kaba, "coarse_peak_z": round(float(tepe), 1)}
    sos = butter(4, [150, 4000], "bandpass", fs=SR, output="sos")
    rf, of = sosfiltfilt(sos, r), sosfiltfilt(sos, o)
    for ad, t0 in (("start", 0.15), ("end", 0.85)):
        a0 = int(t0 * min(len(r), len(o) - kaba * SR))
        seg = rf[a0:a0 + 60 * SR]
        b0 = int(a0 + kaba * SR) - SR
        hedef = of[max(b0, 0):b0 + 62 * SR]
        cc, lg = xc(seg / (np.linalg.norm(seg) + 1e-9), hedef / (np.linalg.norm(hedef) + 1e-9))
        ok = (lg >= 0) & (lg <= 2 * SR)
        k = np.argmax(np.abs(cc[ok]))
        ince = (max(b0, 0) + lg[ok][k] - a0) / SR
        sonuc[f"fine_{ad}"] = {"ref_t": round(a0 / SR, 1), "offset_s": round(float(ince), 4),
                               "corr": round(float(np.abs(cc[ok][k])), 3)}
    s, e = sonuc["fine_start"], sonuc["fine_end"]
    sonuc["drift_ppm"] = round((e["offset_s"] - s["offset_s"]) / max(e["ref_t"] - s["ref_t"], 1) * 1e6, 1)
    print(json.dumps(sonuc))


if __name__ == "__main__":
    main()
