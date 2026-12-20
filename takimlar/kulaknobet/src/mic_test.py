#!/usr/bin/env python3
"""USB microphone check on the O1 (docs/03 "Mic check first"). NumPy + stdlib only; matplotlib optional.

  python3 src/mic_test.py --listele                                   # ALSA devices
  python3 src/mic_test.py --cihaz hw:1,0 --sure 60 --cikis mic.wav    # record (48 kHz, falls back 44.1/16 kHz) + analyse
  python3 src/mic_test.py --analiz mic.wav                            # analyse an existing file (also works on the PC)

Flags: clipping, DC offset, mains hum (50 Hz + harmonics), narrow-band whine/tones (USB, fan, coil), noise floor.
Writes <file>.rapor.json, <file>.spektrum.csv and, if matplotlib is installed, <file>.spektrum.png.
Audio stays local; nothing is uploaded. Record silence (no speech) for this test.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ozellik  # noqa: E402

ORANLAR = (48000, 44100, 16000)


def listele() -> None:
    for komut in (["arecord", "-l"], ["arecord", "-L"]):
        print("$", " ".join(komut))
        try:
            print(subprocess.run(komut, capture_output=True, text=True, timeout=10).stdout)
        except (OSError, subprocess.TimeoutExpired) as hata:
            print("  failed:", hata)
    if Path("/proc/asound/cards").exists():
        print("$ cat /proc/asound/cards\n" + Path("/proc/asound/cards").read_text())


def kaydet(cihaz: str, sure: int, cikis: Path, sr: int | None) -> int:
    if shutil.which("arecord") is None:
        raise SystemExit("arecord not found (alsa-utils)")
    for oran in ([sr] if sr else ORANLAR):
        komut = ["arecord", "-D", cihaz, "-f", "S16_LE", "-r", str(oran), "-c", "1", "-d", str(sure), str(cikis)]
        print("$", " ".join(komut), flush=True)
        r = subprocess.run(komut, capture_output=True, text=True)
        if r.returncode == 0 and cikis.exists() and cikis.stat().st_size > 1000:
            _, gercek = ozellik.wav_oku(cikis)
            if gercek != oran:
                print(f"[uyari] asked {oran} Hz, device delivered {gercek} Hz (plug resampling?)")
            return gercek
        print(f"[uyari] {oran} Hz failed: {r.stderr.strip()[-300:]}")
    raise SystemExit("recording failed at every sample rate")


def welch(x: np.ndarray, sr: int, n: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    n = min(n, len(x))
    pencere = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    adim = n // 2
    kareler = [x[i:i + n] * pencere for i in range(0, len(x) - n + 1, adim)]
    P = np.mean([np.abs(np.fft.rfft(k)) ** 2 for k in kareler], axis=0) / (np.sum(pencere ** 2) * sr)
    P[1:-1] *= 2
    return np.fft.rfftfreq(n, 1.0 / sr), 10 * np.log10(P + 1e-20)


def belirginlik(f: np.ndarray, db: np.ndarray, hedef: float, yan_hz: float, dar_hz: float) -> float:
    """Peak level near `hedef` minus the median level of its neighbourhood (dB)."""
    tepe = np.abs(f - hedef) <= dar_hz
    komsu = (np.abs(f - hedef) <= yan_hz) & ~(np.abs(f - hedef) <= 3 * dar_hz)
    if not tepe.any() or not komsu.any():
        return 0.0
    return float(db[tepe].max() - np.median(db[komsu]))


def analiz(yol: Path) -> dict:
    x, sr = ozellik.wav_oku(yol)
    x = x.astype(np.float64)
    tam = 32767.0 / 32768.0
    kirpik = np.abs(x) >= tam * 0.999
    f, db = welch(x - x.mean(), sr)
    cozunurluk = f[1] - f[0]
    ugultu = {int(h): round(belirginlik(f, db, h, 25.0, max(2.0, cozunurluk)), 1) for h in range(50, 550, 50)}
    # narrow-band tones above 1 kHz: local prominence over a +-200 Hz median
    tonlar = []
    bant = (f > 1000) & (f < min(sr / 2 - 200, 20000))
    adim = max(1, int(round(50 / cozunurluk)))
    for i in np.where(bant)[0][::adim]:
        b = belirginlik(f, db, f[i], 200.0, 25.0)
        if b > 15.0:
            tonlar.append((round(float(f[np.argmax(np.where(np.abs(f - f[i]) <= 25, db, -1e9))]), 1), round(b, 1)))
    tonlar = sorted(dict(tonlar).items(), key=lambda t: -t[1])[:5]
    ses_bandi = (f >= 100) & (f <= 8000)
    rapor = {
        "dosya": str(yol), "ornekleme_hz": sr, "sure_s": round(len(x) / sr, 2),
        "tepe_dbfs": round(20 * np.log10(np.max(np.abs(x)) + 1e-12), 1),
        "rms_dbfs": round(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12), 1),
        "dc_ofset": round(float(x.mean()), 5),
        "kirpilma_orani": round(float(kirpik.mean()), 6),
        "ugultu_50hz_belirginlik_db": ugultu,
        "dar_bant_tonlar_hz_db": tonlar,
        "gurultu_tabani_db_hz_100_8000_medyan": round(float(np.median(db[ses_bandi])), 1),
    }
    bayrak = []
    if rapor["kirpilma_orani"] > 1e-4:
        bayrak.append("CLIPPING: lower the gain")
    if abs(rapor["dc_ofset"]) > 0.01:
        bayrak.append("DC OFFSET > 1 % FS")
    if max(ugultu.values()) > 10:
        bayrak.append(f"MAINS HUM: harmonics {[h for h, v in ugultu.items() if v > 10]} Hz (>10 dB): check cable/USB hub/ground")
    if tonlar:
        bayrak.append(f"NARROW-BAND TONES (whine/fan): {[t[0] for t in tonlar]} Hz")
    if rapor["tepe_dbfs"] < -60:
        bayrak.append("VERY LOW LEVEL: wrong device, muted, or gain at 0")
    rapor["bayraklar"] = bayrak or ["OK"]
    # the feature pipeline must work on this audio (sanity)
    x16 = ozellik.yeniden_ornekle(x, sr) if sr != ozellik.SR else x.astype(np.float32)
    if len(x16) >= ozellik.PENCERE:
        rapor["ozellik_sekli"] = list(ozellik.log_mel(x16[:ozellik.PENCERE]).shape)

    kok = yol.with_suffix("")
    Path(f"{kok}.rapor.json").write_text(json.dumps(rapor, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    with open(f"{kok}.spektrum.csv", "w", encoding="utf-8") as fo:
        fo.write("hz,db_per_hz\n")
        fo.writelines(f"{a:.2f},{b:.2f}\n" for a, b in zip(f, db))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.semilogx(np.maximum(f, 1), db, lw=0.7)
        for h in ugultu:
            ax.axvline(h, color="r", alpha=0.15, lw=0.5)
        ax.set_xlim(20, sr / 2)
        ax.set_xlabel("Hz")
        ax.set_ylabel("dB/Hz")
        ax.set_title(f"{yol.name}: {', '.join(rapor['bayraklar'])}"[:120])
        ax.grid(True, which="both", alpha=0.3)
        fig.tight_layout()
        fig.savefig(f"{kok}.spektrum.png", dpi=110)
    except ImportError:
        rapor["grafik"] = "matplotlib not installed: plot spektrum.csv on the PC"
    return rapor


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--listele", action="store_true")
    ap.add_argument("--cihaz", help="ALSA device, e.g. hw:1,0 (from --listele)")
    ap.add_argument("--sure", type=int, default=60)
    ap.add_argument("--sr", type=int, help="force a sample rate (default: try 48000, 44100, 16000)")
    ap.add_argument("--cikis", type=Path, default=Path("mic_test.wav"))
    ap.add_argument("--analiz", type=Path, help="analyse an existing WAV instead of recording")
    a = ap.parse_args()
    if a.listele:
        listele()
        return 0
    yol = a.analiz
    if yol is None:
        if not a.cihaz:
            raise SystemExit("--cihaz required for recording (see --listele)")
        kaydet(a.cihaz, a.sure, a.cikis, a.sr)
        yol = a.cikis
    r = analiz(yol)
    print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
