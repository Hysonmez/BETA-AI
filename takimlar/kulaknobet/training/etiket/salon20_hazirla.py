"""20 Dec hall session recorded with THREE devices at once (dji + iphone + usbc): inventory, alignment, 3-device
labels, held-out tail, spectrogram PNGs. One command; the manifest is built only after the recordist's OK.

Input: files `salon-<device>.<ext>` in <dir> (device = dji, iphone, usbc). The DJI file is the reference clock.
Steps: analiz.py per file -> hizala.py (dji vs each other device) -> etiketle.py (a frame is labelled only if ALL
devices agree; speech on any device dropped) -> "test_after_s" = start of the last TEST_DRONE_S seconds of labelled
drone time: everything after it (drone tail + the final drone-off part) is TEST ONLY for every device ->
ciz.py PNGs -> summary. Then, after the OK:
    python manifest_yap.py <out>/labels.json <out>/analiz <out>/own20

usage: python salon20_hazirla.py <dir> <out_dir> [--test-drone-s 180]
"""
import json
import re
import subprocess
import sys
from pathlib import Path

B = Path(__file__).resolve().parent
PY = sys.executable


def calistir(*a):
    r = subprocess.run([PY, *map(str, a)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"FAILED {a[0]}: {r.stderr[-800:]}")
    return r.stdout


def main():
    girdi, out = Path(sys.argv[1]), Path(sys.argv[2])
    test_s = float(sys.argv[sys.argv.index("--test-drone-s") + 1]) if "--test-drone-s" in sys.argv else 180.0
    an = out / "analiz"
    an.mkdir(parents=True, exist_ok=True)
    dosya = {}
    for f in sorted(girdi.iterdir()):
        m = re.fullmatch(r"salon-([a-z0-9]+)\.[a-z0-9]+", f.name.lower())
        if m:
            dosya[m.group(1)] = f
    if "dji" not in dosya or len(dosya) < 2:
        raise SystemExit(f"need salon-dji.* (reference) and at least one more device; found {sorted(dosya)}")
    hizalama = {}
    for dev, f in dosya.items():
        print(calistir(B / "analiz.py", f, f"salon20_{dev}", an)[-600:])
    files = {"dji": ["salon20_dji", 0.0]}
    for dev in dosya:
        if dev == "dji":
            continue
        h = json.loads(calistir(B / "hizala.py", an / "salon20_dji_16k.wav", an / f"salon20_{dev}_16k.wav", 300).strip().splitlines()[-1])
        hizalama[dev] = h
        ince = h["fine_start"]
        files[dev] = [f"salon20_{dev}", round(ince["offset_s"] if ince["corr"] >= 0.2 else h["coarse_offset_s"], 3)]
        print(dev, h)
    ses = {"icsalon-3": {"place": "icsalon", "files": files}}
    (out / "sessions.json").write_text(json.dumps(ses, indent=1), encoding="utf-8")
    ozet = calistir(B / "etiketle.py", an, out / "labels.json", out / "plot_labels.json", out / "sessions.json")
    lab = json.loads((out / "labels.json").read_text(encoding="utf-8"))
    s = lab["sessions"]["icsalon-3"]
    kalan, T = test_s, None
    for a, b, k in sorted((x for x in s["bands"] if x[2] == "drone"), reverse=True):
        if b - a >= kalan:
            T = round(b - kalan, 1)
            break
        kalan -= b - a
    s["test_after_s"] = T
    s["alignment"] = hizalama
    (out / "labels.json").write_text(json.dumps(lab, indent=1), encoding="utf-8")
    plot = json.loads((out / "plot_labels.json").read_text(encoding="utf-8"))
    for ad, p in plot.items():
        if T is not None:
            p["bands"].append([T - 3, T + 3, "drop"])
    (out / "plot_labels.json").write_text(json.dumps(plot, indent=1), encoding="utf-8")
    for dev in dosya:
        calistir(B / "ciz.py", an, f"salon20_{dev}", out / "plot_labels.json")
    d_once = sum(min(b, T) - a for a, b, k in s["bands"] if k == "drone" and T is not None and a < T)
    print(ozet)
    print(json.dumps({"devices": sorted(dosya), "offsets_s": {d: v[1] for d, v in files.items()},
                      "test_after_s": T, "drone_before_test_min": round(d_once / 60, 1),
                      "drone_test_min": round(test_s / 60, 1) if T is not None else 0,
                      "bg_min": round(sum(b - a for a, b, k in s["bands"] if k == "arka") / 60, 1)}, indent=1))
    if T is None:
        print("WARNING: less labelled drone time than the requested test tail; no held-out tail set")


if __name__ == "__main__":
    main()
