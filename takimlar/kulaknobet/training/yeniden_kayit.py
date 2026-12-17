#!/usr/bin/env python3
"""Loudspeaker re-recording: public drone/background clips played through a speaker, recorded with OUR USB mic on
the O1, with aligned labels. Puts our microphone's channel into the training data. TRAINING ONLY: re-recorded audio
must never go into test-seti/ (kendi_veri_hazirla.py and test_seti_olustur.py enforce this).

1) On the PC / WSL / Colab (where the manifests are):
     python training/yeniden_kayit.py hazirla --manifest ~/t3/data/itu_aris/manifest.csv <dji_flip>/manifest.csv \
         --cikis ~/t3/yeniden_liste --dakika 45
   -> liste.wav (16 kHz mono int16), liste.csv (label intervals), liste.json (sync chirps, sha256).
   Only TRAIN-split clips are used; varied sources/drones/levels (-18..0 dB, distance-like); 1.5 s gaps.
2) On the board (pure NumPy + stdlib + alsa-utils):
     python3 training/yeniden_kayit.py kaydet --liste ~/yeniden_liste --mic plughw:1,0 --hoparlor plughw:2,0 \
         --oturum r01 [--dizin ~/kulaknobet_kayit] [--kazanc 60%]
   or play liste.wav from any other device (laptop + good speaker) and record only:
     python3 training/yeniden_kayit.py kaydet --liste ~/yeniden_liste --mic plughw:1,0 --oynatma-yok --oturum r01
   -> <dizin>/r01_rerecord.wav (+ .etiketler.csv in recording time, + .hizalama.json), one row in sessions.csv.
   Alignment: a sweep (chirp) before and after the playlist; start offset by cross-correlation, the end chirp gives
   the clock drift between speaker DAC and mic ADC (linear time map).
3) Re-align an existing recording (e.g. if the run was interrupted):  ... hizala --liste DIR --kayit FILE.wav

SPEAKER: use a decent full-range speaker (bookshelf / PA / good Bluetooth box at fixed volume). Small phone or
laptop speakers lose almost everything below ~300 Hz, where much drone energy is. Place the mic 1-3 m away, vary
position/angle between runs, keep the room quiet, no people talking. Volume: drone peaks around -12 dBFS at the mic.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

BURASI = Path(__file__).resolve().parent
sys.path.insert(0, str(BURASI.parent / "src"))
import ozellik  # noqa: E402

SR = ozellik.SR
CHIRP_S, CHIRP_F0, CHIRP_F1 = 0.6, 200.0, 6000.0
SESSIZ_S = 1.5
YASAK_SPLIT = {"val", "test"}          # only training clips may be played (re-recordings are training data)


def chirp(sr: int = SR) -> np.ndarray:
    t = np.arange(int(CHIRP_S * sr)) / sr
    k = (CHIRP_F1 - CHIRP_F0) / CHIRP_S
    x = np.sin(2 * np.pi * (CHIRP_F0 * t + 0.5 * k * t * t))
    pencere = np.minimum(1.0, np.minimum(t, CHIRP_S - t) / 0.02)     # 20 ms fades
    return (0.5 * x * pencere).astype(np.float32)


def sha256(yol: Path) -> str:
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for p in iter(lambda: f.read(1 << 20), b""):
            h.update(p)
    return h.hexdigest()


# ---------------------------------------------------------------- hazirla (PC side)
def hazirla(a) -> int:
    rng = np.random.default_rng(a.tohum)
    satirlar = []
    for m in a.manifest:
        kok = Path(m).parent
        for r in csv.DictReader(open(m, encoding="utf-8", newline="")):
            if r["split"] != "train":
                continue
            if r.get("source", "") in ("fsd50k", "own", "own_bg", "own_rerecord", "hall_a", "hall_b"):
                continue                # public drone datasets only (FSD50K negatives stay digital)
            r["_yol"] = kok / r["file"]
            satirlar.append(r)
    if not satirlar:
        raise SystemExit("no train-split clips found in the manifests")
    drone = [r for r in satirlar if r["label"] == "drone"]
    arka = [r for r in satirlar if r["label"] != "drone"]
    print(f"[hazirla] train clips: drone {len(drone)}, background {len(arka)}")
    hedef_s = a.dakika * 60.0
    parcalar, etiketler, t = [], [], 0.0
    sessiz = np.zeros(int(SESSIZ_S * SR), np.float32)
    ch = chirp()
    bas = [np.zeros(SR, np.float32), ch, np.zeros(SR, np.float32)]
    parcalar += bas
    chirp_bas = 1.0
    t = sum(len(p) for p in bas) / SR
    # round-robin over (source, group) so many drones/sessions appear, not one long recording
    def gruplar(lst):
        g = {}
        for r in lst:
            g.setdefault((r.get("source", ""), r.get("group", "")), []).append(r)
        anahtar = list(g)
        rng.shuffle(anahtar)
        return g, anahtar
    gd, ad = gruplar(drone)
    ga, aa = gruplar(arka)
    i_d = i_a = 0
    while t < hedef_s:
        if (rng.random() < a.drone_orani or not aa) and ad:
            g = gd[ad[i_d % len(ad)]]; i_d += 1; etiket = "drone"
        else:
            g = ga[aa[i_a % len(aa)]]; i_a += 1; etiket = "arka_plan"
        r = g[rng.integers(len(g))]
        x, sr = ozellik.wav_oku(r["_yol"])
        if sr != SR:
            x = ozellik.yeniden_ornekle(x, sr, SR)
        uz = int(rng.uniform(a.min_s, a.max_s) * SR)
        if len(x) > uz:
            b = rng.integers(0, len(x) - uz)
            x = x[b:b + uz]
        if len(x) < int(0.96 * SR):
            continue
        tepe = float(np.max(np.abs(x))) or 1.0
        kazanc_db = float(rng.uniform(-18.0, 0.0))
        x = (x / tepe * 0.7 * 10 ** (kazanc_db / 20)).astype(np.float32)
        f = np.minimum(1.0, np.minimum(np.arange(len(x)), np.arange(len(x))[::-1]) / (0.02 * SR))   # 20 ms fades
        parcalar += [x * f, sessiz]
        etiketler.append({"start_s": round(t, 4), "end_s": round(t + len(x) / SR, 4), "label": etiket,
                          "source": r.get("source", ""), "group": r.get("group", ""), "file": r["file"],
                          "gain_db": round(kazanc_db, 2)})
        t += (len(x) + len(sessiz)) / SR
    parcalar += [np.zeros(SR, np.float32)]
    t += 1.0
    chirp_son = t
    parcalar += [ch[::-1].copy(), np.zeros(SR, np.float32)]     # end marker = down-sweep (distinct from start)
    liste = np.concatenate(parcalar)
    a.cikis.mkdir(parents=True, exist_ok=True)
    ozellik.wav_yaz(a.cikis / "liste.wav", liste, SR)
    with open(a.cikis / "liste.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(etiketler[0]))
        w.writeheader()
        w.writerows(etiketler)
    meta = {"sr": SR, "sure_s": len(liste) / SR, "chirp_bas_s": chirp_bas, "chirp_son_s": chirp_son,
            "chirp": {"sure_s": CHIRP_S, "f0": CHIRP_F0, "f1": CHIRP_F1, "son": "down-sweep"}, "sha256": sha256(a.cikis / "liste.wav"),
            "parca": len(etiketler), "drone_s": round(sum(e["end_s"] - e["start_s"] for e in etiketler if e["label"] == "drone"), 1),
            "arka_plan_s": round(sum(e["end_s"] - e["start_s"] for e in etiketler if e["label"] != "drone"), 1),
            "kaynaklar": sorted({e["source"] for e in etiketler}), "split": "train only"}
    (a.cikis / "liste.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"[hazirla] {a.cikis}/liste.wav: {meta['sure_s'] / 60:.1f} min, {meta['parca']} items "
          f"(drone {meta['drone_s'] / 60:.1f} min, background {meta['arka_plan_s'] / 60:.1f} min), sources {meta['kaynaklar']}")
    return 0


# ---------------------------------------------------------------- alignment (board side, NumPy only)
def _bul(kayit16: np.ndarray, sablon: np.ndarray, bas: int, son: int) -> tuple[float, float]:
    """Cross-correlate the template in kayit16[bas:son]; return (sample index of best match, peak/median ratio)."""
    bas, son = max(0, bas), min(len(kayit16), son)
    seg = kayit16[bas:son]
    if len(seg) < len(sablon):
        return float("nan"), 0.0
    n = 1 << int(np.ceil(np.log2(len(seg) + len(sablon))))
    c = np.fft.irfft(np.fft.rfft(seg, n) * np.conj(np.fft.rfft(sablon, n)), n)[:len(seg) - len(sablon) + 1]
    c = np.abs(c)
    i = int(np.argmax(c))
    return float(bas + i), float(c[i] / (np.median(c) + 1e-12))


def hizala(kayit_yolu: Path, liste: Path, cikti_taban: Path) -> dict:
    meta = json.loads((liste / "liste.json").read_text(encoding="utf-8"))
    x, sr = ozellik.wav_oku(kayit_yolu)
    x16 = ozellik.yeniden_ornekle(x, sr, SR) if sr != SR else x
    ch = chirp()
    beklenen = meta["chirp_son_s"] - meta["chirp_bas_s"]
    # start up-sweep: within the first min(120 s, 60 % of the playlist); end down-sweep: around start + expected
    # distance (+-2 % drift, +-5 s)
    i0, q0 = _bul(x16, ch, 0, int(min(120.0, 0.6 * beklenen + 5) * SR))
    pay = int((0.02 * beklenen + 5) * SR)
    m = int(i0 + beklenen * SR)
    i1, q1 = _bul(x16, ch[::-1].copy(), m - pay, m + pay + len(ch))
    oran = (i1 - i0) / SR / beklenen if np.isfinite(i1) else 1.0
    guvenilir = bool(q0 > 8 and q1 > 8 and abs(oran - 1) < 0.01)
    t0 = i0 / SR

    def harita(tp: float) -> float:
        return t0 + (tp - meta["chirp_bas_s"]) * oran

    etiketler = list(csv.DictReader(open(liste / "liste.csv", encoding="utf-8", newline="")))
    with open(f"{cikti_taban}.etiketler.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["start_s", "end_s", "label", "source", "group", "file", "gain_db"])
        w.writeheader()
        for e in etiketler:
            e["start_s"] = f"{harita(float(e['start_s'])):.4f}"
            e["end_s"] = f"{harita(float(e['end_s'])):.4f}"
            w.writerow(e)
    sonuc = {"kayit": str(kayit_yolu), "liste_sha256": meta["sha256"], "baslangic_s": round(t0, 4),
             "saat_orani": oran, "kayma_ppm": round((oran - 1) * 1e6, 1), "chirp_kalite": [round(q0, 1), round(q1, 1)],
             "guvenilir": guvenilir, "kayit_sure_s": round(len(x16) / SR, 2)}
    Path(f"{cikti_taban}.hizalama.json").write_text(json.dumps(sonuc, indent=1) + "\n", encoding="utf-8")
    print(f"[hizala] start {t0:.3f} s, drift {sonuc['kayma_ppm']} ppm, chirp quality {sonuc['chirp_kalite']} -> "
          f"{'OK' if guvenilir else 'NOT RELIABLE (check speaker volume / chirps audible / whole playlist recorded)'}")
    return sonuc


# ---------------------------------------------------------------- kaydet (board side)
def kaydet(a) -> int:
    meta = json.loads((a.liste / "liste.json").read_text(encoding="utf-8"))
    if sha256(a.liste / "liste.wav") != meta["sha256"]:
        raise SystemExit("liste.wav does not match liste.json (copy both again)")
    if not shutil.which("arecord") or (not a.oynatma_yok and not shutil.which("aplay")):
        raise SystemExit("alsa-utils (arecord/aplay) not found")
    a.dizin.mkdir(parents=True, exist_ok=True)
    taban = a.dizin / f"{a.oturum}_rerecord"
    i = 1
    while Path(f"{taban}.wav").exists():
        taban = a.dizin / f"{a.oturum}_rerecord_{i:02d}"
        i += 1
    kayit = Path(f"{taban}.wav")
    sure = int(np.ceil(meta["sure_s"] + (8 if not a.oynatma_yok else a.bekleme + 15)))
    if a.kazanc:
        kart = a.mic.split(":")[-1].split(",")[0]
        for kontrol in ("Mic", "Capture"):
            subprocess.run(["amixer", "-q", "-c", kart, "sset", kontrol, a.kazanc], check=False)
    print(f"[kaydet] recording {sure} s from {a.mic} at {a.sr} Hz -> {kayit}")
    bas_iso = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    rec = subprocess.Popen(["arecord", "-q", "-D", a.mic, "-f", "S16_LE", "-c", "1", "-r", str(a.sr), "-d", str(sure),
                            str(kayit)])
    try:
        time.sleep(2.0)
        if a.oynatma_yok:
            print(f"[kaydet] START PLAYBACK of liste.wav NOW on the other device (within {a.bekleme} s). "
                  f"Playlist {meta['sure_s'] / 60:.1f} min; recording stops by itself.")
        else:
            print(f"[kaydet] playing liste.wav on {a.hoparlor} ({meta['sure_s'] / 60:.1f} min) - leave the room quiet")
            subprocess.run(["aplay", "-q", "-D", a.hoparlor, str(a.liste / "liste.wav")], check=True)
        rec.wait()
    except KeyboardInterrupt:
        rec.terminate()
        rec.wait()
        print("[kaydet] interrupted; the partial recording is kept (re-align with `hizala` if the end chirp is in it)")
    x, sr = ozellik.wav_oku(kayit)
    tepe = float(20 * np.log10(np.max(np.abs(x)) + 1e-12))
    kirp = float(np.mean(np.abs(x) > 0.999))
    print(f"[kaydet] peak {tepe:.1f} dBFS, clipped samples {kirp * 100:.3f} %"
          + ("  WARNING: lower speaker volume/gain" if kirp > 1e-4 else "")
          + ("  WARNING: very quiet - raise speaker volume" if tepe < -30 else ""))
    h = hizala(kayit, a.liste, taban)
    sessions = a.dizin / "sessions.csv"
    yeni = not sessions.exists()
    with open(sessions, "a", encoding="utf-8", newline="") as f:
        if yeni:
            f.write("id,date,venue,type,distance,file,device,sample_rate,gain,start_time,duration_s,peak_dbfs,"
                    "clip_ratio,events_file,split_plan,notes\n")
        # csv.writer quotes fields with commas (ALSA names like plughw:1,0); a plain join shifted every later column
        csv.writer(f, lineterminator="\n").writerow(
            [taban.name, time.strftime("%F"), a.mekan, "rerecord", a.mesafe, kayit.name, a.mic, str(sr),
             a.kazanc or "unknown", bas_iso, f"{len(x) / sr:.1f}", f"{tepe:.1f}", f"{kirp:.6f}",
             f"{taban.name}.etiketler.csv", "train",
             f"speaker={'external' if a.oynatma_yok else a.hoparlor};aligned={h['guvenilir']}"])
    return 0 if h["guvenilir"] else 4


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    alt = ap.add_subparsers(dest="komut", required=True)
    h = alt.add_parser("hazirla")
    h.add_argument("--manifest", type=Path, nargs="+", required=True)
    h.add_argument("--cikis", type=Path, required=True)
    h.add_argument("--dakika", type=float, default=45.0)
    h.add_argument("--drone-orani", type=float, default=0.7)
    h.add_argument("--min-s", type=float, default=4.0)
    h.add_argument("--max-s", type=float, default=12.0)
    h.add_argument("--tohum", type=int, default=7)
    k = alt.add_parser("kaydet")
    k.add_argument("--liste", type=Path, required=True)
    k.add_argument("--mic", required=True, help="ALSA capture device, e.g. plughw:1,0")
    k.add_argument("--hoparlor", default="default", help="ALSA playback device on the board")
    k.add_argument("--oynatma-yok", action="store_true", help="playlist is played from another device")
    k.add_argument("--bekleme", type=int, default=30, help="seconds allowed to start external playback")
    k.add_argument("--oturum", required=True)
    k.add_argument("--dizin", type=Path, default=Path(os.path.expanduser("~/kulaknobet_kayit")))
    k.add_argument("--sr", type=int, default=48000)
    k.add_argument("--kazanc", default="", help="fixed mic gain for amixer, e.g. 60%% (same as other sessions)")
    k.add_argument("--mekan", default="room-r")
    k.add_argument("--mesafe", default="2m")
    z = alt.add_parser("hizala")
    z.add_argument("--liste", type=Path, required=True)
    z.add_argument("--kayit", type=Path, required=True)
    a = ap.parse_args()
    if a.komut == "hazirla":
        return hazirla(a)
    if a.komut == "kaydet":
        for p in ("oturum",):
            if not all(c.isalnum() or c == "-" for c in getattr(a, p)):
                raise SystemExit(f"--{p} may only contain letters, digits and '-'")
        return kaydet(a)
    return 0 if hizala(a.kayit, a.liste, a.kayit.with_suffix(""))["guvenilir"] else 4


if __name__ == "__main__":
    sys.exit(main())
