#!/usr/bin/env python3
"""Recording session on a Windows/Linux LAPTOP with the project USB mic: same output as kayit_oturumu.sh (board),
for days without the board. One call = one file.

  python training/kayit_oturumu_pc.py --listele
  python training/kayit_oturumu_pc.py --sinama --cihaz "BY-LM40"            # 20 s live level meter, nothing saved
  python training/kayit_oturumu_pc.py --oturum a00 --tur hall-bg --mekan hall-a --sure 450 --cihaz "BY-LM40" \
      --kazanc win-60 --dizin <folder>        [--mesafe 5m] [--not "..."]

Output (identical layout to kayit_oturumu.sh, so kendi_veri_hazirla.py / salon_kalibrasyon.py read it unchanged):
<oturum>_<tur>_<mesafe>[_NN].wav (48 kHz mono 16-bit), <same>.olaylar.csv (ENTER toggles drone on/off, times in
RECORDING time = samples captured, not wall clock), <same>.rapor.json (level/clipping/hum), one row in sessions.csv
(notes: recorder=pc-...). ENTER = toggle drone on/off, q + ENTER = stop early.

Audio path: WASAPI EXCLUSIVE mode is tried first (bypasses the Windows mixer, resampler and "audio enhancements"
= closest to ALSA hw: on the board); if the device refuses, shared mode is used and the notes say so. The mic's own
DSP is the same as on the board. Gain: set the mic level ONCE in Windows Sound settings, write it as --kazanc
(e.g. win-60) and never touch it between a00, flights and a02.
NO SPEECH near the mic; nobody under 18 in any recording.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import queue
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np

BURASI = Path(__file__).resolve().parent
sys.path.insert(0, str(BURASI.parent / "src"))
import mic_test  # noqa: E402
import ozellik  # noqa: E402

sys.path.insert(0, str(BURASI))

SR = 48000
KOLONLAR = ("id,date,venue,type,distance,file,device,sample_rate,gain,start_time,duration_s,peak_dbfs,clip_ratio,"
            "events_file,split_plan,notes").split(",")
AD = re.compile(r"^[a-z0-9-]+$")


def sd_yukle():
    try:
        import sounddevice as sd
        import soundfile  # noqa: F401
    except ImportError as hata:
        raise SystemExit(f"{hata}: pip install sounddevice soundfile (staging/.venv has both)")
    return sd


def cihaz_bul(sd, ad: str | None) -> tuple[int, str, str]:
    """(index, name, host API) of an input device; WASAPI preferred on Windows."""
    apiler = sd.query_hostapis()
    adaylar = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] < 1 or (ad and ad.lower() not in d["name"].lower()):
            continue
        api = apiler[d["hostapi"]]["name"]
        adaylar.append((0 if "WASAPI" in api else 1, i, d["name"], api))
    if not adaylar:
        raise SystemExit(f"no input device matching {ad!r}; see --listele")
    _, i, n, api = sorted(adaylar)[0]
    return i, n, api


def cikis_bul(sd, ad: str | None) -> tuple[int, str, int]:
    """(index, name, default rate) of an OUTPUT device for playback; WASAPI preferred."""
    apiler = sd.query_hostapis()
    adaylar = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_output_channels"] < 1 or (ad and ad.lower() not in d["name"].lower()):
            continue
        adaylar.append((0 if "WASAPI" in apiler[d["hostapi"]]["name"] else 1, i, d["name"], int(d["default_samplerate"])))
    if not adaylar:
        raise SystemExit(f"no output device matching {ad!r}; see --listele")
    _, i, n, sr = sorted(adaylar)[0]
    return i, n, sr


def listele(sd) -> None:
    apiler = sd.query_hostapis()
    for i, d in enumerate(sd.query_devices()):
        tur = ("in " if d["max_input_channels"] > 0 else "") + ("out" if d["max_output_channels"] > 0 else "")
        print(f"{i:3d}  {tur:6s} {d['name'][:56]:56s} {apiler[d['hostapi']]['name']:22s} default {d['default_samplerate']:.0f} Hz")


def akis_ac(sd, idx: int, api: str, geri):
    """Try WASAPI exclusive (48 kHz mono int16), then shared; returns (stream, mode)."""
    kanal = int(sd.query_devices(idx)["max_input_channels"])
    denemeler = []
    if "WASAPI" in api:   # exclusive needs the native format: mono first, then the device's channel count
        for k in sorted({1, kanal}):
            denemeler.append(("wasapi-exclusive", k, sd.WasapiSettings(exclusive=True)))
    denemeler.append((("wasapi-shared" if "WASAPI" in api else api.lower().replace(" ", "-")), 1, None))
    son = None
    for mod, k, ayar in denemeler:
        try:
            # channel 0 only (the USB mic is mono; a stereo report duplicates it)
            s = sd.InputStream(device=idx, samplerate=SR, channels=k, dtype="int16", extra_settings=ayar,
                               blocksize=0, callback=lambda d, f, t, st: geri(d[:, :1], f, t, st))
            s.start()
            return s, mod + (f"-{k}ch" if k > 1 else "")
        except Exception as hata:  # noqa: BLE001
            son = hata
            print(f"[kayit] {mod} ({k} ch) refused: {type(hata).__name__}: {hata}")
    raise SystemExit(f"could not open the device at {SR} Hz mono: {son}")


def kaydet(a, sd) -> int:
    for ad in ("oturum", "tur", "mesafe", "mekan"):
        if not AD.match(getattr(a, ad) or ""):
            raise SystemExit(f"--{ad} {getattr(a, ad)!r}: use only a-z 0-9 '-'")
    import soundfile as sf
    idx, cihaz_adi, api = cihaz_bul(sd, a.cihaz)
    dizin = Path(a.dizin).expanduser()
    dizin.mkdir(parents=True, exist_ok=True)
    taban = f"{a.oturum}_{a.tur}_{a.mesafe}"
    dosya, i = dizin / f"{taban}.wav", 1
    while dosya.exists():
        dosya, i = dizin / f"{taban}_{i:02d}.wav", i + 1
    olay = dosya.with_name(dosya.stem + ".olaylar.csv")

    oynat, hop_adi = None, ""
    if a.liste or a.sessiz_oynat:
        hop_idx, hop_adi, hop_sr = cikis_bul(sd, a.hoparlor)
        if a.liste:
            import yeniden_kayit
            liste = Path(a.liste).expanduser()
            meta = json.loads((liste / "liste.json").read_text(encoding="utf-8"))
            if yeniden_kayit.sha256(liste / "liste.wav") != meta["sha256"]:
                raise SystemExit("liste.wav sha256 does not match liste.json: copy the whole playlist folder again")
            x16, sr16 = ozellik.wav_oku(liste / "liste.wav")
            sinyal = ozellik.yeniden_ornekle(x16, sr16, hop_sr) if sr16 != hop_sr else x16
            a.sure = int(np.ceil(len(x16) / sr16 + 2 * a.bekleme_s + 5))
            print(f"== re-recording: playlist {len(x16) / sr16 / 60:.1f} min on '{hop_adi}' at {hop_sr} Hz; "
                  f"recording {a.sure} s")
        else:
            sinyal = np.zeros(int(hop_sr * (a.sure + 2 * a.bekleme_s)), dtype=np.float32)
            print(f"== speaker ON playing digital silence on '{hop_adi}' (room tone)")
        oynat = (hop_idx, hop_sr, np.ascontiguousarray(sinyal, dtype=np.float32))

    kuyruk: queue.Queue = queue.Queue()
    sayac = {"n": 0}
    durum = {"hata": None}

    def geri(indata, frames, _t, status):
        if status:
            durum["hata"] = str(status)
        kuyruk.put(indata.copy())
        sayac["n"] += frames

    olaylar, dur = [], threading.Event()

    def klavye():
        acik = False
        for satir in sys.stdin:
            if satir.strip().lower() == "q":
                dur.set()
                return
            t = sayac["n"] / SR
            acik = not acik
            olaylar.append((round(t, 2), "drone_on" if acik else "drone_off"))
            print(f"  [{t:7.2f} s] drone_{'on' if acik else 'off'}", flush=True)

    print(f"== recording {a.sure} s from '{cihaz_adi}' ({api}) at {SR} Hz -> {dosya}\n"
          "   ENTER = toggle drone on/off, q + ENTER = stop.  NO SPEECH near the mic.", flush=True)
    bas_iso = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    akis, mod = akis_ac(sd, idx, api, geri)
    threading.Thread(target=klavye, daemon=True).start()
    if oynat:
        time.sleep(a.bekleme_s if a.liste else 0)       # a few seconds of room before the start chirp
        sd.play(oynat[2], samplerate=oynat[1], device=oynat[0])
    hedef, son_rapor = a.sure * SR, time.monotonic()
    tepe_sn = 0
    try:
        with sf.SoundFile(dosya, "w", samplerate=SR, channels=1, subtype="PCM_16") as f:
            yazilan = 0
            while yazilan < hedef and not dur.is_set():
                try:
                    blok = kuyruk.get(timeout=0.5)
                except queue.Empty:
                    continue
                blok = blok[: hedef - yazilan]
                f.write(blok)
                yazilan += len(blok)
                tepe_sn = max(tepe_sn, int(np.abs(blok).max()) if len(blok) else 0)
                if time.monotonic() - son_rapor >= 5:
                    print(f"   {yazilan / SR:6.0f} s  peak(5 s) {20 * np.log10(tepe_sn / 32768 + 1e-9):6.1f} dBFS",
                          flush=True)
                    son_rapor, tepe_sn = time.monotonic(), 0
    finally:
        akis.stop()
        akis.close()
        if oynat:
            sd.stop()
    if durum["hata"]:
        print(f"[uyari] audio driver reported: {durum['hata']} (overflow = samples lost; check the WAV)")
    with open(olay, "w", encoding="utf-8", newline="") as fo:
        fo.write("zaman_s,olay\n" + "".join(f"{t:.2f},{o}\n" for t, o in olaylar))

    if sayac["n"] < SR:
        print(f"!! only {sayac['n'] / SR:.2f} s recorded: {dosya.name} NOT added to sessions.csv (delete it by hand)")
        return 1
    r = mic_test.analiz(dosya)
    print(f"== done: {r['sure_s']} s, peak {r['tepe_dbfs']} dBFS, clip {r['kirpilma_orani']}, flags: "
          f"{'|'.join(r['bayraklar'])}, audio path {mod}")
    if r["tepe_dbfs"] > -3:
        print("!! peak above -3 dBFS: lower the gain BEFORE the next session of this hall (then keep it fixed)")
    if a.mekan.startswith("hall") and a.tur != "hall-bg" and not a.liste and not olaylar:
        print("!! flight-type recording without ENTER presses: salon_kalibrasyon.py will refuse it "
              "(add the toggles to the .olaylar.csv by hand if you noted the times)")
    olay_adi, plan, notlar = olay.name, a.split_plan, f"recorder=pc-{mod}"
    if a.liste:
        import yeniden_kayit
        h = yeniden_kayit.hizala(dosya, Path(a.liste).expanduser(), dosya.with_suffix(""))
        olay.unlink(missing_ok=True)                     # labels come from the aligned playlist, not ENTER presses
        olay_adi, plan = dosya.stem + ".etiketler.csv", "train"
        notlar += f";speaker={hop_adi.replace(',', ' ')};aligned={h['guvenilir']}"
        if not h["guvenilir"]:
            print("!! alignment NOT reliable: kendi_veri_hazirla.py will skip this recording (raise the volume, "
                  "make sure both chirps are recorded) - redo the run")
    elif a.sessiz_oynat:
        notlar += f";speaker-silence={hop_adi.replace(',', ' ')}"
    csv_yol = dizin / "sessions.csv"
    yeni = not csv_yol.exists()
    with open(csv_yol, "a", encoding="utf-8", newline="") as fo:
        wr = csv.writer(fo, lineterminator="\n")
        if yeni:
            wr.writerow(KOLONLAR)
        wr.writerow([dosya.stem, dt.date.today().isoformat(), a.mekan, a.tur, a.mesafe, dosya.name,
                     f"{cihaz_adi} ({api})", r["ornekleme_hz"], a.kazanc or "unknown", bas_iso, r["sure_s"],
                     r["tepe_dbfs"], r["kirpilma_orani"], olay_adi, plan,
                     f"{notlar};{(a.not_ or '').replace(',', ';')}"])
    print(f"row appended to {csv_yol}")
    return 0


def sinama(a, sd) -> int:
    idx, cihaz_adi, api = cihaz_bul(sd, a.cihaz)
    kuyruk: queue.Queue = queue.Queue()
    akis, mod = akis_ac(sd, idx, api, lambda d, f, t, s: kuyruk.put(d.copy()))
    print(f"level test '{cihaz_adi}' ({api}, {mod}): target peaks about -12 dBFS with the drone at 5 m")
    try:
        bitis = time.monotonic() + a.sure
        while time.monotonic() < bitis:
            time.sleep(1)
            bloklar = []
            while not kuyruk.empty():
                bloklar.append(kuyruk.get())
            if bloklar:
                x = np.concatenate(bloklar).astype(np.float64) / 32768
                tepe = 20 * np.log10(np.abs(x).max() + 1e-9)
                print(f"  peak {tepe:6.1f} dBFS  rms {20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9):6.1f} dBFS  "
                      + "#" * max(0, int((tepe + 60) / 2)), flush=True)
    finally:
        akis.stop()
        akis.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--listele", action="store_true")
    ap.add_argument("--sinama", action="store_true", help="live level meter for --sure s (default 20), no file")
    ap.add_argument("--cihaz", help="part of the input device name (default: first WASAPI input)")
    ap.add_argument("--oturum")
    ap.add_argument("--tur")
    ap.add_argument("--mesafe", default="na")
    ap.add_argument("--mekan")
    ap.add_argument("--sure", type=int)
    ap.add_argument("--kazanc", default="", help="the fixed mic level you set, e.g. win-60")
    ap.add_argument("--dizin", default=str(Path.home() / "kulaknobet_kayit"))
    ap.add_argument("--not", dest="not_", default="")
    ap.add_argument("--split-plan", default="", choices=("", "train", "val", "test", "ayri"),
                    help="sessions.csv split_plan: test = FA/h set; ayri = held out of training (hall-A a02)")
    ap.add_argument("--liste", help="re-recording mode: playlist folder (liste.wav/.csv/.json); plays it on "
                    "--hoparlor while recording, then aligns labels (type rerecord, train only)")
    ap.add_argument("--hoparlor", help="part of the OUTPUT device name for --liste / --sessiz-oynat")
    ap.add_argument("--sessiz-oynat", action="store_true", help="speaker ON playing digital silence (room tone)")
    ap.add_argument("--bekleme-s", type=float, default=3.0, help="silence before/after the playlist")
    a = ap.parse_args()
    sd = sd_yukle()
    if a.listele:
        listele(sd)
        return 0
    if a.sinama:
        a.sure = a.sure or 20
        return sinama(a, sd)
    if a.liste:
        a.tur, a.sure = "rerecord", a.sure or 1      # duration comes from the playlist
    eksik = [k for k in ("oturum", "tur", "mekan", "sure") if not getattr(a, k)]
    if eksik:
        ap.error("missing " + ", ".join("--" + k for k in eksik))
    return kaydet(a, sd)


if __name__ == "__main__":
    sys.exit(main())
