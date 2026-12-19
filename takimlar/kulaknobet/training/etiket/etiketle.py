"""Proposed labels from PHYSICAL cues on both devices (the model is not the labeller).

Per 0.5 s frame and device: harmonic-comb strength hs (harmonik.py, level-independent dB prominence), median-smoothed
over SMOOTH s. drone if hs >= ON_DB, background if hs <= OFF_DB, otherwise uncertain. Reference clock = DJI file;
iPhone mapped with the measured offset (hizala.py). A frame is labelled only if BOTH devices agree; uncertain /
disagreeing frames and Silero-VAD speech (either device) are dropped; manifest_yap.py then drops +-3 s around every
band edge and every drop interval. full_01/02 scores are NOT used here (plotted only, as a secondary hint).

20 Dec: any number of devices (e.g. dji + iphone + usbc): a frame is labelled only if ALL devices agree. Sessions can
come from a JSON file {"<session>": {"place": "...", "files": {"<dev>": ["<analiz name>", offset_s], ...}}}; the
device with offset 0 is the reference clock.

usage: python etiketle.py <analiz_dir> <out labels.json> <out plot_labels.json> [sessions.json]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harmonik import harmonic_sum  # noqa: E402

HOP = 0.5
SMOOTH = 3.0
ON_DB, OFF_DB = 6.5, 5.0
MIN_BAND = 8.0

OTURUMLAR = {
    "icsalon-1": {"place": "icsalon", "files": {"dji": ("dji_10_122342", 0.0), "iphone": ("icsalon_iphone_1", -24.80)}},
    "icsalon-2": {"place": "icsalon", "files": {"dji": ("dji_16_153450", 0.0), "iphone": ("icsalon_iphone_2", 6.63)}},
    "acikhava": {"place": "acikhava", "files": {"dji": ("dji_17_161818", 0.0), "iphone": ("acikhava_iphone", -15.00)}},
}


def konusma(wav):
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    import ozellik as oz
    m = load_silero_vad()
    x = torch.from_numpy(oz.wav_oku(wav)[0].astype(np.float32))
    ts = get_speech_timestamps(x, m, sampling_rate=16000, threshold=0.5, min_speech_duration_ms=250,
                               return_seconds=True)
    return [(float(t["start"]), float(t["end"])) for t in ts]


def kosular(maske, t):
    out, bas = [], None
    for i, v in enumerate(maske):
        if v and bas is None:
            bas = t[i]
        if not v and bas is not None:
            out.append((bas, t[i]))
            bas = None
    if bas is not None:
        out.append((bas, t[-1] + HOP))
    return out


def main():
    d, out, out_plot = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    labels, plot, ozet = {"sessions": {}}, {}, {}
    oturumlar = json.loads(Path(sys.argv[4]).read_text(encoding="utf-8")) if len(sys.argv) > 4 else OTURUMLAR
    for ses, s in oturumlar.items():
        durum, konus, sure = {}, [], {}
        for dev, (ad, off) in s["files"].items():
            z = np.load(d / f"{ad}.npz")
            hs, _ = harmonic_sum(z["db"], z["f"])
            hs = median_filter(hs, size=int(SMOOTH / HOP) | 1, mode="nearest")
            sure[dev] = (len(hs) * HOP, off)
            durum[dev] = (hs, off)
            konus += [(a - off, b - off) for a, b in konusma(d / f"{ad}_16k.wav")]   # -> reference clock
        T = min(L - off for (L, off) in sure.values())
        t0 = max(-off for (L, off) in sure.values() if off < 0) if any(off < 0 for _, off in sure.values()) else 0.0
        t = np.arange(np.ceil(t0 / HOP) * HOP, T, HOP)
        lab = {}
        for dev, (hs, off) in durum.items():
            i = np.clip(((t + off) / HOP).round().astype(int), 0, len(hs) - 1)
            v = hs[i]
            lab[dev] = np.where(v >= ON_DB, 1, np.where(v <= OFF_DB, 0, -1))
        M = np.stack(list(lab.values()))                     # devices x frames
        belli = (M >= 0).all(0)
        drone = (M == 1).all(0)
        arka = (M == 0).all(0)
        farkli = belli & (M.max(0) != M.min(0))
        bands = [[round(x, 1), round(y, 1), "drone"] for x, y in kosular(drone, t) if y - x >= MIN_BAND]
        bands += [[round(x, 1), round(y, 1), "arka"] for x, y in kosular(arka, t) if y - x >= MIN_BAND]
        bands.sort()
        ayrisma = kosular(farkli, t)
        drop = [[round(x, 2), round(y, 2), "konusma"] for x, y in konus]
        drop += [[round(x, 1), round(y, 1), "ayrisma"] for x, y in ayrisma]
        labels["sessions"][ses] = {"place": s["place"],
                                   "files": {dev: {"name": ad, "offset_s": off} for dev, (ad, off) in s["files"].items()},
                                   "bands": bands, "drop": sorted(drop), "common_span_s": [float(t[0]), float(T)]}
        for dev, (ad, off) in s["files"].items():
            plot[ad] = {"offset_s": off, "bands": [[x, y, k] for x, y, k in bands] +
                        [[x, y, "konusma" if k == "konusma" else "drop"] for x, y, k in drop]}
        ozet[ses] = {"agree_drone_min": round(drone.sum() * HOP / 60, 2), "agree_bg_min": round(arka.sum() * HOP / 60, 2),
                     "disagree_min": round(farkli.sum() * HOP / 60, 2),
                     "uncertain_min": round((~belli).sum() * HOP / 60, 2),
                     "speech_segments": len(konus), "speech_s": round(sum(y - x for x, y in konus), 1),
                     **{f"{dev}_on_frac": round(float((v == 1).mean()), 3) for dev, v in lab.items()}}
    out.write_text(json.dumps(labels, indent=1), encoding="utf-8")
    out_plot.write_text(json.dumps(plot, indent=1), encoding="utf-8")
    print(json.dumps(ozet, indent=1))


if __name__ == "__main__":
    main()
