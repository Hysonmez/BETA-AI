"""Stage 3 (20 Dec): the 'arka-oda' background session, three devices recorded at once (DJI / iPhone / Lark).

Everything here is background (no drone). Times are on the DJI clock; other devices: t_dev = t_dji + OFFSET[dev].

  python oda20.py skor   <analiz_dir>                 stage2b FP32 scores (0.96 s windows, 0.25 s hop) + Silero VAD
  python oda20.py ciz    <analiz_dir> <segments.json>  3-device aligned spectrogram PNGs with segments, VAD, p(drone)
  python oda20.py kes    <analiz_dir> <segments.json> <out_dir>   clips + manifest.csv (sources oda_<dev>)

segments.json: {"segments": [[t0, t1, kind, split], ...]} with kind in quiet / fan / dryer / replay / drop and
split in train / val / drop. Speech (VAD on ANY device, +-1 s) is dropped on all devices; so are +-KENAR_S around
every segment edge. Clips are cut on fixed 30 s slots of the DJI clock, so every device has the same moments in
the same split. Nothing here touches test-seti/.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

KOK = Path(__import__("os").environ.get("KN_STAGING", "."))   # working folder with _colab_geri/ and _data/ (not in the repo)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ozellik as oz  # noqa: E402

CIHAZ = ("dji", "iphone", "lark")
OFFSET = {"dji": 0.0, "iphone": -5.94, "lark": -11.79}   # hizala.py, drift < 13 ppm
SR, HOP_S, KENAR_S, KONUSMA_PAY_S, KLIP_S, MIN_S = 16000, 0.25, 2.0, 1.0, 30.0, 2.0
MODEL = KOK / "_colab_geri" / "stage2b_01"


def skor(an: Path):
    import onnxruntime as ort
    from etiketle import konusma
    s = ort.InferenceSession(str(MODEL / "model.onnx"), providers=["CPUExecutionProvider"])
    nm = s.get_inputs()[0].name
    norm = oz.normalizasyon_yukle(MODEL / "normalizasyon.json")
    for d in CIHAZ:
        x, sr = oz.wav_oku(an / f"oda_{d}_16k.wav")
        hop = int(HOP_S * SR)
        n = 1 + (len(x) - oz.PENCERE) // hop
        feats = np.stack([oz.ozellik(x[i * hop:i * hop + oz.PENCERE], norm) for i in range(n)])
        p = []
        for b in range(0, n, 64):
            for f in feats[b:b + 64]:
                lg = s.run(None, {nm: f})[0].reshape(-1)
                e = np.exp(lg - lg.max())
                p.append(e[1] / e.sum())
        t = np.arange(n) * HOP_S + oz.PENCERE / SR / 2 - OFFSET[d]        # window centre, DJI clock
        ks = np.asarray(konusma(an / f"oda_{d}_16k.wav"), float).reshape(-1, 2) - OFFSET[d]
        np.savez(an / f"oda_{d}_s2b.npz", t=t, p=np.asarray(p, np.float32), konusma=ks)
        print(d, "windows", n, "speech segments", len(ks), "speech s", round(float((ks[:, 1] - ks[:, 0]).sum()), 1))


def yukle(an):
    return {d: np.load(an / f"oda_{d}_s2b.npz") for d in CIHAZ}


def konusma_maske(S, grid):
    m = np.zeros(len(grid), bool)
    for d in CIHAZ:
        for b, e in S[d]["konusma"]:
            m |= (grid >= b - KONUSMA_PAY_S) & (grid < e + KONUSMA_PAY_S)
    return m


def ciz(an: Path, segf: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seg = json.loads(segf.read_text(encoding="utf-8"))["segments"]
    S = yukle(an)
    renk = {"quiet": "#2ca02c", "fan": "#1f77b4", "dryer": "#ff7f0e", "replay": "#9467bd", "drop": "#7f7f7f"}
    out = an / "png"
    out.mkdir(exist_ok=True)
    Z = {d: np.load(an / f"oda_{d}.npz") for d in CIHAZ}
    T = 1020
    satir = 120
    for r0 in range(0, T, satir):
        fig, ax = plt.subplots(7, 1, figsize=(22, 14), gridspec_kw={"height_ratios": [3, 3, 3, 1, 1, 1, 0.5]},
                               sharex=True)
        for i, d in enumerate(CIHAZ):
            z = Z[d]
            db, f, h = z["db"].astype(np.float32), z["f"], float(z["hop_s"])
            fm = f <= 4000
            t = np.arange(len(db)) * h - OFFSET[d]
            m = (t >= r0) & (t < r0 + satir)
            img = db[m][:, fm]
            img = img - np.percentile(db[:, fm], 20, axis=0, keepdims=True)
            ax[i].imshow(img.T, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=40,
                         extent=[t[m][0], t[m][-1] + h, 0, f[fm][-1]])
            ax[i].set_ylabel(f"{d} Hz")
            s = S[d]
            mm = (s["t"] >= r0) & (s["t"] < r0 + satir)
            ax[3 + i].plot(s["t"][mm], s["p"][mm], lw=0.8)
            ax[3 + i].axhline(0.617, color="r", lw=0.6)
            ax[3 + i].set_ylim(0, 1)
            ax[3 + i].set_ylabel(f"p {d}")
            for b, e in s["konusma"]:
                if e > r0 and b < r0 + satir:
                    ax[3 + i].axvspan(b, e, color="#9467bd", alpha=0.4)
        for t0, t1, k, sp in seg:
            if t1 > r0 and t0 < r0 + satir:
                ax[6].axvspan(max(t0, r0), min(t1, r0 + satir), color=renk[k], alpha=0.8 if sp == "val" else 0.4)
                ax[6].text(max(t0, r0) + 1, 0.3, f"{k}/{sp}", fontsize=9)
        ax[6].set_yticks([])
        ax[6].set_xlim(r0, r0 + satir)
        ax[6].set_xlabel("s (DJI clock)")
        fig.tight_layout()
        fig.savefig(out / f"oda_{r0:04d}.png", dpi=70)
        plt.close(fig)
    print("png ->", out)


def kes(an: Path, segf: Path, cikti: Path):
    seg = json.loads(segf.read_text(encoding="utf-8"))["segments"]
    S = yukle(an)
    grid = np.arange(0, 1020, 0.1)
    konus = konusma_maske(S, grid)
    (cikti / "audio").mkdir(parents=True, exist_ok=True)
    rows, ozet = [], {}
    X = {d: oz.wav_oku(an / f"oda_{d}_16k.wav")[0] for d in CIHAZ}
    for t0, t1, kind, sp in seg:
        if sp == "drop" or kind == "drop":
            continue
        iyi = (grid >= t0 + KENAR_S) & (grid < t1 - KENAR_S) & ~konus
        for d in CIHAZ:      # every device must cover the moment
            iyi &= (grid + OFFSET[d] >= 0.5) & (grid + OFFSET[d] < len(X[d]) / SR - 0.5)
        i = 0
        while i < len(grid):
            if not iyi[i]:
                i += 1
                continue
            sl = int(grid[i] // KLIP_S)
            j = i
            while j < len(grid) and iyi[j] and int(grid[j] // KLIP_S) == sl:
                j += 1
            a, b = grid[i], grid[j - 1] + 0.1
            if b - a >= MIN_S:
                for d in CIHAZ:
                    x = X[d]
                    rel = f"audio/oda_{kind}_{d}_{int(a * 10):05d}.wav"
                    oz.wav_yaz(cikti / rel, x[int((a + OFFSET[d]) * SR):int((b + OFFSET[d]) * SR)], SR)
                    rows.append([rel, "arka_plan", sp, f"oda20_{kind}_s{sl:03d}", f"oda_{d}", "own recording (MIT)",
                                 round(b - a, 2), f"oda_{kind}"])
                    k = (d, kind, sp)
                    ozet[k] = ozet.get(k, 0) + (b - a)
            i = j
    with open(cikti / "manifest.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["file", "label", "split", "group", "source", "licence", "duration_s", "place"])
        w.writerows(rows)
    dropped = float(konus[(grid >= 0) & (grid < 1014)].sum() / 10)
    tab = {f"{d}/{k}/{sp}": round(v / 60, 2) for (d, k, sp), v in sorted(ozet.items())}
    (cikti / "ozet.json").write_text(json.dumps({"minutes": tab, "speech_dropped_s": dropped}, indent=1) + "\n",
                                     encoding="utf-8")
    print(json.dumps(tab, indent=1), "\nspeech dropped (any device, +-1 s):", round(dropped, 1), "s")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "skor":
        skor(Path(sys.argv[2]))
    elif cmd == "ciz":
        ciz(Path(sys.argv[2]), Path(sys.argv[3]))
    elif cmd == "kes":
        kes(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
