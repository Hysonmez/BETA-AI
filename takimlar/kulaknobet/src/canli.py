#!/usr/bin/env python3
"""KulakNöbet live app: USB microphone -> drone alarm, entirely on the T3-GEM-O1 (docs/06).

  sudo su; source /opt/t3-edgeai-env; cd takimlar/kulaknobet
  python3 src/canli.py                         # first USB capture card, 48 kHz
  python3 src/canli.py --cihaz plughw:1,0 --gpio gpiochip1:7    # + LED/buzzer on a GPIO line
  python3 src/canli.py --dosya kayit.wav       # replay a WAV at real-time pace (tests / PC without the board)

Every 0.25 s: last 0.96 s of audio -> log-mel (NumPy, CPU) -> CNN on the C7x/MMA (TIDL; CPU fallback is shown in
red) -> softmax -> k-of-n + hysteresis alarm (src/yumusatma.py, the same code the evaluation uses, thresholds from
src/esik.json). Audio is kept only in a 4 s RAM ring buffer: NOTHING is written to disk or sent anywhere.
Energy gate: a window whose RMS is below --sessiz-esik (default -60 dBFS) is not sent to the model and counts as
p=0; this removes quiet-room false alarms at very low input level (--sessiz-esik -200 turns the gate off).
Ctrl-C stops cleanly (session released, GPIO off).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np  # noqa: E402

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import ozellik  # noqa: E402
from metrikler import softmax  # noqa: E402
from yumusatma import Alarm, esik_yukle  # noqa: E402

HOP_S = 0.25
TAMPON_S = 4.0
KIRMIZI, YESIL, SARI, SIFIRLA = "\033[41;97;1m", "\033[32m", "\033[33m", "\033[0m"


class Halka:
    """Lock-protected ring buffer of int16 samples at the capture rate."""

    def __init__(self, n: int):
        self.x = np.zeros(n, dtype=np.int16)
        self.yaz = 0          # total samples written
        self.kilit = threading.Lock()

    def ekle(self, blok: np.ndarray) -> None:
        with self.kilit:
            n = len(self.x)
            blok = blok[-n:]
            i = self.yaz % n
            k = min(len(blok), n - i)
            self.x[i:i + k] = blok[:k]
            self.x[:len(blok) - k] = blok[k:]
            self.yaz += len(blok)

    def son(self, m: int) -> np.ndarray | None:
        with self.kilit:
            if self.yaz < m:
                return None
            n = len(self.x)
            i = self.yaz % n
            return np.concatenate([self.x[i:], self.x[:i]])[-m:].copy()


def usb_kart() -> str | None:
    try:
        cikti = subprocess.run(["arecord", "-l"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    for satir in cikti.splitlines():
        if satir.startswith("card ") and "USB" in satir:
            return f"plughw:{satir.split(':')[0].split()[1]},0"
    return None


class Yakalama(threading.Thread):
    """arecord (ALSA) -> ring buffer; or a WAV file replayed at real-time pace."""

    def __init__(self, halka: Halka, sr: int, cihaz: str | None, dosya: Path | None, blok_ms: int = 20):
        super().__init__(daemon=True)
        self.halka, self.sr, self.cihaz, self.dosya = halka, sr, cihaz, dosya
        self.blok = int(sr * blok_ms / 1000)
        self.dur = threading.Event()
        self.kayip = 0           # short reads / underruns
        self.bitti = False
        self.hata = None
        self.proc = None

    def run(self) -> None:
        try:
            if self.dosya:
                self._dosyadan()
            else:
                self._alsadan()
        except Exception as h:  # noqa: BLE001
            self.hata = f"{type(h).__name__}: {h}"
        self.bitti = True

    def _alsadan(self) -> None:
        komut = ["arecord", "-q", "-D", self.cihaz, "-f", "S16_LE", "-r", str(self.sr), "-c", "1", "-t", "raw",
                 "--buffer-time=200000", "--period-time=20000"]
        self.proc = subprocess.Popen(komut, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        bayt = self.blok * 2
        while not self.dur.is_set():
            veri = self.proc.stdout.read(bayt)
            if not veri:
                err = self.proc.stderr.read().decode(errors="replace").strip()
                raise RuntimeError(f"arecord stopped: {err or 'no data'}")
            if len(veri) < bayt:
                self.kayip += 1
            self.halka.ekle(np.frombuffer(veri[: len(veri) // 2 * 2], dtype="<i2"))

    def _dosyadan(self) -> None:
        with wave.open(str(self.dosya), "rb") as w:
            if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getframerate() != self.sr:
                raise ValueError(f"{self.dosya}: need mono 16-bit {self.sr} Hz (use --sr {w.getframerate()})")
            t0, n = time.monotonic(), 0
            while not self.dur.is_set():
                veri = w.readframes(self.blok)
                if not veri:
                    return
                self.halka.ekle(np.frombuffer(veri, dtype="<i2"))
                n += len(veri) // 2
                bekle = t0 + n / self.sr - time.monotonic()
                if bekle > 0:
                    time.sleep(bekle)

    def durdur(self) -> None:
        self.dur.set()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


class Gpio:
    """LED/buzzer on one GPIO line ('chip:line'); python gpiod if present, else the gpioset CLI. Optional."""

    def __init__(self, tanim: str | None):
        self.hat = self.proc = None
        self.tanim = tanim
        if not tanim:
            return
        chip, hat = tanim.split(":")
        self.chip, self.no = (chip if chip.startswith("/dev/") or chip.startswith("gpiochip") else f"gpiochip{chip}"), int(hat)
        try:
            import gpiod  # libgpiod v1 python binding on Ubuntu 22.04
            self.hat = gpiod.Chip(self.chip).get_line(self.no)
            self.hat.request(consumer="kulaknobet", type=gpiod.LINE_REQ_DIR_OUT, default_vals=[0])
        except Exception:  # noqa: BLE001
            self.hat = None
            if not shutil.which("gpioset"):
                raise SystemExit(f"--gpio {tanim}: neither python gpiod nor gpioset available")

    def ayarla(self, acik: bool) -> None:
        if not self.tanim:
            return
        if self.hat is not None:
            self.hat.set_value(int(acik))
        elif acik and self.proc is None:       # gpioset holds the value while it runs (libgpiod v1 --mode=signal)
            self.proc = subprocess.Popen(["gpioset", "--mode=signal", self.chip, f"{self.no}=1"])
        elif not acik and self.proc is not None:
            self.proc.terminate()
            self.proc.wait(timeout=2)
            self.proc = None
            subprocess.run(["gpioset", self.chip, f"{self.no}=0"], check=False)

    def kapat(self) -> None:
        try:
            self.ayarla(False)
            if self.hat is not None:
                self.hat.release()
        except Exception:  # noqa: BLE001
            pass


def internet_var() -> bool:
    """True if the kernel has a default route (IPv4 or IPv6). Cheap: reads /proc, sends nothing."""
    try:
        for satir in Path("/proc/net/route").read_text().splitlines()[1:]:
            alan = satir.split()
            if len(alan) > 2 and alan[1] == "00000000":
                return True
        for satir in Path("/proc/net/ipv6_route").read_text().splitlines():
            alan = satir.split()
            if alan and alan[0] == "0" * 32 and alan[1] == "00" and alan[-1] != "lo":
                return True
    except OSError:
        pass
    return False


def seviye_dbfs(w: np.ndarray) -> float:
    """RMS level of a float window (full scale = 1.0) in dBFS; never below -200."""
    return 20.0 * float(np.log10(np.sqrt(np.mean(np.square(w, dtype=np.float64))) + 1e-10))


def pencere_karari(w: np.ndarray, sessiz_esik: float, model) -> tuple[float, float, bool]:
    """Energy gate + model for one window -> (p, level dBFS, gated).

    Far below the training levels the model is unreliable, so a window quieter than sessiz_esik (dBFS) is not sent
    to the model and counts as p=0. sessiz_esik <= -200 turns the gate off (the level is never below -200).
    """
    seviye = seviye_dbfs(w)
    kapili = bool(seviye < sessiz_esik)
    return (0.0 if kapili else float(model(w))), seviye, kapili


def ekran(p: float, aktif: bool, ayar: dict, saglayici: str, gec_ms: float, fps: float, kayip: int,
          sure_s: float, alarm_sayisi: int, renk: bool, cihaz: str = "", net: bool = False,
          seviye: float = 0.0, kapili: bool = False) -> str:
    dolu = int(round(p * 40))
    esik = int(round(ayar["t_on"] * 40))
    bar = "".join("|" if i == esik else ("#" if i < dolu else ".") for i in range(41))
    tidl = saglayici == "TIDLExecutionProvider"
    durum = " DRONE ALARM " if aktif else " sessiz      "
    if renk:
        durum = (KIRMIZI if aktif else YESIL) + durum + SIFIRLA
        prov = (YESIL if tidl else KIRMIZI) + ("TIDL C7x" if tidl else "CPU (TIDL YOK!)") + SIFIRLA
    else:
        prov = "TIDL C7x" if tidl else "CPU (TIDL YOK!)"
    ag = "INTERNET VAR" if net else "Internet yok"
    if renk:
        ag = (SARI if net else YESIL) + ag + SIFIRLA
    kapi = " gate" if kapili else "     "
    return (f"\r{sure_s:7.1f}s [{bar}] p={p:4.2f} {seviye:4.0f} dBFS{kapi} {durum} {prov} {gec_ms:5.1f} ms {fps:4.1f}/s "
            f"alarm:{alarm_sayisi} xrun:{kayip} {cihaz} {ag} | Ses kaydedilmiyor ")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cihaz", help="ALSA capture device (default: first USB card, plughw:N,0)")
    ap.add_argument("--sr", type=int, default=48000, help="capture rate (resampled to 16 kHz like the training data)")
    ap.add_argument("--dosya", type=Path, help="replay a mono 16-bit WAV at real-time pace instead of the mic")
    ap.add_argument("--gpio", help="alarm output line 'chip:line', e.g. gpiochip1:7 (pin map: T3 O1 docs)")
    ap.add_argument("--cpu", action="store_true", help="force CPU (debug)")
    ap.add_argument("--esik", type=Path, default=SRC / "esik.json")
    ap.add_argument("--sure", type=float, default=0, help="stop after N seconds (0 = until Ctrl-C / end of file)")
    ap.add_argument("--olay-log", type=Path, help="append alarm on/off times (no audio) to this text file")
    ap.add_argument("--sessiz-esik", type=float, default=-60.0,
                    help="energy gate: windows with RMS below this (dBFS) skip the model and count as p=0 "
                         "(default -60; -200 or lower disables the gate)")
    ap.add_argument("--renksiz", action="store_true")
    a = ap.parse_args()

    from cikarim import Cikarici, ortam_bilgisi
    ayar = esik_yukle(a.esik)
    norm = ozellik.normalizasyon_yukle(SRC / "normalizasyon.json")
    takim = SRC.parent
    art = takim / "model" / "tidl_artifacts"
    print(f"[canli] {ortam_bilgisi()}")
    cik = Cikarici(takim / "model" / "model.onnx", art if art.is_dir() else None, tidl=not a.cpu, cekirdek=1)
    print(f"[canli] provider {cik.saglayici}, model {cik.meta.get('model_kimligi', '?')}, t_on {ayar['t_on']:.3f} "
          f"t_off {ayar['t_off']:.3f} k={ayar['k']}/{ayar['n']} kapatma {ayar['kapatma']}, energy gate "
          + (f"{a.sessiz_esik:.1f} dBFS" if a.sessiz_esik > -200 else "off"))
    cihaz = None
    if not a.dosya:
        cihaz = a.cihaz or usb_kart()
        if not cihaz:
            raise SystemExit("no USB capture card found (arecord -l); pass --cihaz")
    halka = Halka(int(TAMPON_S * a.sr))
    yak = Yakalama(halka, a.sr, cihaz, a.dosya)
    gpio = Gpio(a.gpio)
    alarm = Alarm.ayarlardan(ayar)
    # window at the capture rate + 0.1 s margin so the resampling filter's edge transient falls outside the window
    m = int(round(ozellik.PENCERE * a.sr / ozellik.SR)) + int(0.1 * a.sr)
    print(f"[canli] listening on {a.dosya or cihaz} at {a.sr} Hz; window 0.96 s every {HOP_S} s. Ctrl-C to stop.")
    yak.start()
    t_bas = time.monotonic()
    sonraki = t_bas + ozellik.PENCERE / ozellik.SR
    son_aktif, alarm_sayisi, gecikmeler, zamanlar, kapili_sayisi = False, 0, [], [], 0
    olay_f = open(a.olay_log, "a", encoding="utf-8") if a.olay_log else None
    renk = sys.stdout.isatty() and not a.renksiz
    kaynak_adi = a.dosya.name if a.dosya else cihaz
    net, net_t = internet_var(), time.monotonic()
    print(f"[canli] internet: {'VAR' if net else 'yok'} | audio stays in a {TAMPON_S:.0f} s RAM buffer, never saved")
    try:
        while True:
            simdi = time.monotonic()
            if sonraki > simdi:
                time.sleep(sonraki - simdi)
            sonraki += HOP_S
            if yak.hata:
                raise SystemExit(f"[canli] capture error: {yak.hata}")
            if a.sure and time.monotonic() - t_bas > a.sure:
                break
            if yak.bitti and (a.dosya or yak.hata):   # end of the replayed file (or capture died): stop
                break
            x = halka.son(m)
            if x is None:
                continue
            t0 = time.perf_counter()
            x = x.astype(np.float32) / 32768.0
            if a.sr != ozellik.SR:
                x = ozellik.yeniden_ornekle(x, a.sr, ozellik.SR)
            w = x[-ozellik.PENCERE:]
            p, seviye, kapili = pencere_karari(w, a.sessiz_esik,
                                               lambda v: softmax(cik(ozellik.ozellik(v, norm)))[1])
            kapili_sayisi += kapili
            aktif = alarm.guncelle(p)
            gecikmeler.append((time.perf_counter() - t0) * 1e3)
            zamanlar.append(time.monotonic())
            zamanlar = zamanlar[-20:]
            fps = (len(zamanlar) - 1) / (zamanlar[-1] - zamanlar[0]) if len(zamanlar) > 1 else 0.0
            if aktif != son_aktif:
                gpio.ayarla(aktif)
                alarm_sayisi += aktif
                t_ev = time.monotonic() - t_bas
                if olay_f:
                    olay_f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')},{t_ev:.2f},{'alarm_on' if aktif else 'alarm_off'}\n")
                    olay_f.flush()
                if not renk:
                    print(f"\n[canli] {t_ev:7.2f} s {'ALARM ON' if aktif else 'alarm off'}")
                son_aktif = aktif
            if time.monotonic() - net_t > 2.0:
                net, net_t = internet_var(), time.monotonic()
            sys.stdout.write(ekran(p, aktif, ayar, cik.saglayici, gecikmeler[-1], fps, yak.kayip,
                                   time.monotonic() - t_bas, alarm_sayisi, renk, kaynak_adi, net, seviye, kapili))
            sys.stdout.flush()
    except KeyboardInterrupt:
        pass
    finally:
        yak.durdur()
        gpio.kapat()
        cik.kapat()
        if olay_f:
            olay_f.close()
    if gecikmeler:
        g = np.array(gecikmeler)
        print(f"\n[canli] {len(g)} decisions, gated {kapili_sayisi}, alarms {alarm_sayisi}, processing per window mean "
              f"{g.mean():.1f} ms p95 {np.percentile(g, 95):.1f} ms max {g.max():.1f} ms, xruns {yak.kayip}, provider {cik.saglayici}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
