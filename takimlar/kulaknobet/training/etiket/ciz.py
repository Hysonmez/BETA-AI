"""Multi-row spectrogram PNG with physical cue (comb), model hints and proposed label bands.

usage: python ciz.py <analiz_dir> <name> [labels.json] [--satir 180]
labels.json: {"<name>": {"offset_s": 0, "bands": [[t0, t1, "drone"|"arka"|"drop"|"konusma"], ...]}}
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FMAX = float(__import__("os").environ.get("FMAX", "1500"))
RENK = {"drone": "#d62728", "arka": "#2ca02c", "drop": "#7f7f7f", "konusma": "#9467bd"}


def main():
    d, name = Path(sys.argv[1]), sys.argv[2]
    lab = {}
    if len(sys.argv) > 3 and sys.argv[3].endswith(".json") and Path(sys.argv[3]).is_file():
        lab = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8")).get(name, {})
    satir = float(sys.argv[sys.argv.index("--satir") + 1]) if "--satir" in sys.argv else 180.0
    z = np.load(d / f"{name}.npz")
    db, f, comb, hop = z["db"].astype(np.float32), z["f"], z["comb"], float(z["hop_s"])
    s01, s02 = z["s01"], z["s02"]
    sys.path.insert(0, str(Path(__file__).parent))
    from harmonik import harmonic_sum
    dbz = z["db"].astype(np.float32)
    hs, f0 = harmonic_sum(dbz - np.median(dbz, axis=0, keepdims=True), f)   # steady hum floor removed
    np.save(d / f"{name}_hs.npy", np.stack([hs, f0]))
    comb = hs / 8.0
    T = len(comb) * hop
    nrow = int(np.ceil(T / satir))
    fig, axes = plt.subplots(nrow * 2, 1, figsize=(24, 5.0 * nrow),
                             gridspec_kw={"height_ratios": [4, 1] * nrow}, squeeze=False)
    fm = f <= FMAX
    db, f = db[:, fm], f[fm]
    db = db - np.percentile(db, 20, axis=0, keepdims=True)     # rise above each bin's floor
    vmin, vmax = 0.0, np.percentile(db, 99.5)
    for r in range(nrow):
        a, b = axes[2 * r, 0], axes[2 * r + 1, 0]
        t0, t1 = r * satir, min(T, (r + 1) * satir)
        i0, i1 = int(t0 / hop), int(t1 / hop)
        a.imshow(db[i0:i1].T, origin="lower", aspect="auto", extent=[t0, t1, f[0], f[-1]], vmin=vmin, vmax=vmax,
                 cmap="magma", interpolation="nearest")
        a.set_ylim(0, FMAX)
        a.set_ylabel("Hz")
        a.set_xlim(r * satir, (r + 1) * satir)
        tt = np.arange(len(comb)) * hop
        from scipy.ndimage import uniform_filter1d
        b.plot(tt, np.clip(comb, 0, 1.05), color="0.6", lw=0.5)
        b.plot(tt, np.clip(uniform_filter1d(comb, 5), 0, 1.05), color="k", lw=0.9, label="harmonic sum /8 dB (file median removed)")
        on = (comb > 0.4)
        a.scatter(tt[on], f0[on], s=2, c="cyan")
        tw = (np.arange(len(s02)) + 0.5) * 0.96
        b.plot(tw, s02, color="tab:blue", lw=0.7, alpha=0.8, label="full_02 p")
        b.plot(tw, s01, color="tab:orange", lw=0.6, alpha=0.6, label="full_01 p")
        b.set_xlim(r * satir, (r + 1) * satir)
        b.set_ylim(0, 1.05)
        for (u0, u1, k) in lab.get("bands", []):
            u0, u1 = u0 + lab.get("offset_s", 0), u1 + lab.get("offset_s", 0)
            if u1 < t0 or u0 > t1:
                continue
            b.axvspan(max(u0, t0), min(u1, t1), color=RENK.get(k, "y"), alpha=0.25, lw=0)
            a.axvspan(max(u0, t0), min(u1, t1), ymin=0.97, ymax=1.0, color=RENK.get(k, "y"), alpha=0.9, lw=0)
        b.set_xticks(np.arange(np.ceil(t0 / 10) * 10, t1 + 1, 10), minor=True)
        b.grid(True, which="both", axis="x", alpha=0.3)
        if r == 0:
            b.legend(loc="upper right", fontsize=7, ncol=3)
    fig.suptitle(f"{name}  (top bar: red drone / green background / grey dropped / purple speech)", fontsize=11)
    fig.tight_layout()
    out = d / "png" / f"{name}.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=75)
    print(out)


if __name__ == "__main__":
    main()
