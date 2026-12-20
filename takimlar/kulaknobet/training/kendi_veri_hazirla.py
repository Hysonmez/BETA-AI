#!/usr/bin/env python3
"""Our own recordings (kayit_oturumu.sh / yeniden_kayit.py on the O1 with our USB mic) -> 16 kHz clips + manifest.

  python training/kendi_veri_hazirla.py --kayit ~/kulaknobet_kayit --cikis ~/t3/data/own

Input: <kayit>/sessions.csv (one row per recording) + per recording either
  * <x>.olaylar.csv   (zaman_s,olay with drone_on / drone_off, kayit_oturumu.sh), or
  * <x>.etiketler.csv (start_s,end_s,label,..., yeniden_kayit.py, already in recording time).
Sources and split rules (decision 16 Dec 2026), enforced here and again in egit.py / test_seti_olustur.py:
  type=rerecord            -> source own_rerecord, split train (never test: playback of public train clips)
  venue hall-a*            -> source hall_a,       split train (stage-2 fine-tuning) or val if split_plan=val
  venue hall-b*            -> source hall_b,       split test  (test-seti/ + demo only, NEVER training)
  anything else            -> source own_bg,       split from split_plan (train/val/test), default train
  split_plan=ayri          -> skipped entirely (held-out hall-A a02 for the threshold check, 17 Dec)
Drone intervals are trimmed by --kenar-s at both ends (label uncertainty at ENTER presses); background is taken only
from parts at least --guvenlik-s away from any drone interval. One group per recording session (leakage guard).
Recordings with "aligned=False" in notes (unreliable chirp alignment) are skipped.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

BURASI = Path(__file__).resolve().parent
sys.path.insert(0, str(BURASI.parent / "src"))
import ozellik  # noqa: E402

SR = ozellik.SR
EGITIM_DISI = {"hall_b"}             # never train/val
TEST_DISI = {"own_rerecord", "hall_a"}  # never test


def sessions_oku(yol: Path) -> list[dict]:
    """Read sessions.csv. Repairs rows written before 17 Dec by kayit_oturumu.sh / yeniden_kayit.py, which put the
    ALSA device (e.g. hw:1,0) into the file UNQUOTED: the comma shifted every later column, so events_file was
    read from the wrong field and flight recordings looked like pure background."""
    with open(yol, encoding="utf-8", newline="") as f:
        satirlar = list(csv.reader(f))
    if not satirlar:
        return []
    bas, cikis = satirlar[0], []
    i_dev = bas.index("device") if "device" in bas else -1
    for s in satirlar[1:]:
        if not s:
            continue
        if (len(s) == len(bas) + 1 and i_dev >= 0 and re.fullmatch(r"(plug)?hw:[^,]*", s[i_dev])
                and s[i_dev + 1].isdigit()):
            s = s[:i_dev] + [s[i_dev] + "," + s[i_dev + 1]] + s[i_dev + 2:]
        if len(s) != len(bas):
            raise SystemExit(f"{yol}: row has {len(s)} fields, header {len(bas)}: {s}")
        cikis.append(dict(zip(bas, s)))
    return cikis


def kaynak_ve_split(r: dict) -> tuple[str, str]:
    tur, mekan, plan = r.get("type", ""), r.get("venue", "").lower(), (r.get("split_plan") or "").strip().lower()
    if tur == "rerecord":
        return "own_rerecord", "train"
    if mekan.startswith("hall-a"):
        return "hall_a", "val" if plan == "val" else "train"
    if mekan.startswith("hall-b"):
        return "hall_b", "test"
    return "own_bg", plan if plan in ("train", "val", "test") else "train"


def drone_araliklari(r: dict, kok: Path, sure_s: float) -> list[tuple[float, float]] | None:
    """Drone intervals in recording time; None = labels missing/unreadable."""
    ef = (r.get("events_file") or "").strip()
    if not ef or not (kok / ef).exists():
        return [] if r.get("type") not in ("rerecord",) else None
    yol = kok / ef
    satir = list(csv.DictReader(open(yol, encoding="utf-8", newline="")))
    if yol.name.endswith(".etiketler.csv"):
        return [(float(s["start_s"]), float(s["end_s"])) for s in satir if s["label"] == "drone"]
    aralik, acik = [], None
    for s in satir:
        t, olay = float(s["zaman_s"]), s["olay"]
        if olay == "drone_on" and acik is None:
            acik = t
        elif olay == "drone_off" and acik is not None:
            aralik.append((acik, t))
            acik = None
    if acik is not None:
        aralik.append((acik, sure_s))
    return aralik


def parcala(x: np.ndarray, araliklar: list[tuple[float, float]], kenar: float, guvenlik: float, tur: str,
            en_az: float = 1.0):
    """Yield (label, start, end) in seconds."""
    sure = len(x) / SR
    for a, b in araliklar:
        a2, b2 = a + kenar, b - kenar
        if b2 - a2 >= en_az:
            yield "drone", a2, b2
    if tur == "rerecord":
        return      # background of a re-recording = playlist background items (in .etiketler.csv), handled below
    maske = np.ones(int(np.ceil(sure * 10)), bool)            # 0.1 s grid
    for a, b in araliklar:
        maske[max(0, int((a - guvenlik) * 10)):int(np.ceil((b + guvenlik) * 10))] = False
    i = 0
    while i < len(maske):
        if maske[i]:
            j = i
            while j < len(maske) and maske[j]:
                j += 1
            if (j - i) / 10 >= en_az:
                yield "arka_plan", i / 10, min(j / 10, sure)
            i = j
        else:
            i += 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kayit", type=Path, required=True, help="folder with sessions.csv and the recordings")
    ap.add_argument("--cikis", type=Path, required=True)
    ap.add_argument("--kenar-s", type=float, default=0.5)
    ap.add_argument("--guvenlik-s", type=float, default=2.0)
    ap.add_argument("--en-uzun-s", type=float, default=60.0, help="split long intervals into clips of at most this")
    a = ap.parse_args()

    rows = sessions_oku(a.kayit / "sessions.csv")
    manifest, atlanan = [], []
    for r in rows:
        if "aligned=False" in (r.get("notes") or ""):
            atlanan.append((r["id"], "unreliable alignment"))
            continue
        if (r.get("split_plan") or "").strip().lower() == "ayri":
            atlanan.append((r["id"], "held out (split_plan=ayri): threshold-check data, never trained on"))
            continue
        kaynak, split = kaynak_ve_split(r)
        if kaynak in EGITIM_DISI and split != "test" or kaynak in TEST_DISI and split == "test":
            raise SystemExit(f"split rule violated for {r['id']}: {kaynak} -> {split}")
        yol = a.kayit / r["file"]
        if not yol.exists():
            atlanan.append((r["id"], "file missing"))
            continue
        x, sr = ozellik.wav_oku(yol)
        x = ozellik.yeniden_ornekle(x, sr, SR) if sr != SR else x
        araliklar = drone_araliklari(r, a.kayit, len(x) / SR)
        if araliklar is None:
            atlanan.append((r["id"], "labels missing"))
            continue
        parcalar = list(parcala(x, araliklar, a.kenar_s, a.guvenlik_s, r.get("type", "")))
        if r.get("type") == "rerecord":
            ef = a.kayit / r["events_file"]
            parcalar += [("arka_plan", float(s["start_s"]) + a.kenar_s, float(s["end_s"]) - a.kenar_s)
                         for s in csv.DictReader(open(ef, encoding="utf-8", newline="")) if s["label"] != "drone"
                         and float(s["end_s"]) - float(s["start_s"]) - 2 * a.kenar_s >= 0.96]
        n = 0
        for etiket, bas, son in parcalar:
            t = bas
            while son - t >= 0.96:
                u = min(son, t + a.en_uzun_s)
                parca = x[int(t * SR):int(u * SR)]
                dosya = f"audio/{split}/{etiket}/{kaynak}_{r['id']}_{n:04d}.wav"
                (a.cikis / dosya).parent.mkdir(parents=True, exist_ok=True)
                ozellik.wav_yaz(a.cikis / dosya, parca, SR)
                manifest.append({"file": dosya, "label": etiket, "split": split, "group": f"{kaynak}_{r['id']}",
                                 "source": kaynak, "licence": "own recording (team)", "duration_s": round(len(parca) / SR, 2),
                                 "session": r["id"], "venue": r.get("venue", ""), "type": r.get("type", ""),
                                 "start_s": round(t, 2)})
                n += 1
                t = u
    if not manifest:
        raise SystemExit(f"no clips produced; skipped: {atlanan}")
    a.cikis.mkdir(parents=True, exist_ok=True)
    with open(a.cikis / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    ozet = Counter((m["source"], m["split"], m["label"]) for m in manifest)
    sure = Counter()
    for m in manifest:
        sure[(m["source"], m["split"], m["label"])] += m["duration_s"]
    print(f"[own] {len(manifest)} clips -> {a.cikis / 'manifest.csv'}")
    for k in sorted(ozet):
        print(f"  {k[0]:13s} {k[1]:5s} {k[2]:9s} {ozet[k]:5d} clips {sure[k] / 60:7.1f} min")
    for i, neden in atlanan:
        print(f"  skipped {i}: {neden}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
