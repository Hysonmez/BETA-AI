#!/usr/bin/env python3
"""Live show-and-teach inspection, operated with a keyboard on the board; picture on the HDMI monitor.

    sudo ./demo.sh                                                    # the usual way
    sudo python3 src/live.py --camera 2 --model model
    python3 src/live.py --camera test-seti/ornekler --ui web          # browser instead of the monitor

Space  teach: show a good product, 12-15 times, moving it slightly each time
Enter  finish: the first taught images build the memory, the last few set the threshold
       then show products; defects turn red
Up/Down  more / less sensitive (threshold x0.9 / x1.1)
R  forget everything (twice)    H  heat map on / off    K  adjust the camera again
M  next monitor resolution      Esc  quit (twice)
The same keys work in the terminal. T F A Z Q are the older names of Space, Enter, Up, Down, Esc.

The camera frame is cropped to a centred square (--crop) before anything else, so the product
fills the network input instead of being one small part of a squashed 16:9 frame. Decisions use
the median of the last --smooth scores with hysteresis, so the verdict does not flicker. Every
frame is logged to runs/live_<time>.csv (score, threshold, verdict, timings).
"""

from __future__ import annotations

import argparse
import csv
import os
import signal
import sys
import time
from collections import deque
from pathlib import Path

# Three cores for the memory search, one for camera and display (must be set before numpy is loaded). With
# four the search is no faster and the picture on the monitor drops from 11 to 3 frames per second.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gosterogret import overlay  # noqa: E402
from gosterogret.camera import Camera  # noqa: E402
from gosterogret.features import FeatureExtractor  # noqa: E402
from gosterogret.inspector import EMPTY, READY, Inspector  # noqa: E402
from gosterogret.keyboard import Keyboard  # noqa: E402

cv2.setNumThreads(1)

TEAM_DIR = Path(__file__).resolve().parents[1]
MESSAGE_S = 6.0             # how long a message stays on screen
CONFIRM_S = 3.0             # second press of R / Esc must follow within this time
ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")      # cv2.putText knows no Turkish letters


def center_crop(frame, fraction):
    """Centred square whose side is `fraction` of the shorter frame side (fraction <= 0: no crop)."""
    if fraction <= 0:
        return frame
    h, w = frame.shape[:2]
    side = int(min(h, w) * min(fraction, 1.0))
    y, x = (h - side) // 2, (w - side) // 2
    return frame[y:y + side, x:x + side]


def for_network(img, input_size):
    """Halves the image with cv2.pyrDown (Gaussian, ~1 ms) while it is >= 2x the network input, so the
    final INTER_LINEAR resize in preprocess() shrinks by < 2x and does not alias (aliasing makes the
    score jump between frames)."""
    while min(img.shape[:2]) >= 2 * input_size:
        img = cv2.pyrDown(img)
    return img


class Verdict:
    """Median of the last n scores + hysteresis: red above thr, back to green below release*thr."""

    def __init__(self, n=3, release=0.9):
        self.scores = deque(maxlen=max(1, n))
        self.release = release
        self.defect = False

    def reset(self):
        self.scores.clear()
        self.defect = False

    def update(self, score, thr):
        self.scores.append(score)
        smooth = float(np.median(self.scores))
        if thr is None:
            return smooth, None
        if self.defect:
            self.defect = smooth > self.release * thr
        else:
            self.defect = smooth > thr
        return smooth, self.defect


def min_taught(insp):
    """Samples needed for a usable bank and threshold."""
    return insp.cfg.calib_images + 5


def refuses(insp, name) -> str:
    """Reason why a key would silently spoil the model or the threshold, or ""."""
    if name == "teach" and insp.state == READY:
        return "Denetim sürüyor. Yeniden öğretmek için önce R ile sıfırlayın"
    if name == "finish" and insp.state != READY and insp.n_taught < min_taught(insp):
        return f"Önce en az {min_taught(insp)} örnek öğretin (şimdi {insp.n_taught})"
    if name == "camera" and insp.state != EMPTY:
        return "Kamera ayarı öğretileni bozar. Önce R ile sıfırlayın"
    return ""


def handle(insp, verdict, name, frame):
    """Executes one operator command; returns (status message, success). Never raises."""
    try:
        if name == "finish" and insp.state == READY:     # a second finish would drop the threshold
            return "Zaten bitirildi, denetleniyor", False
        if name == "teach":
            added = insp.teach(frame)
            if insp.n_taught <= insp.cfg.calib_images:
                return f"Öğretildi: {insp.n_taught}. örnek", True
            return f"Öğretildi: {insp.n_taught}. örnek, {added} yeni yama", True
        if name == "finish":
            thr = insp.finish()
            verdict.reset()
            if thr is None:
                return "Eşik yok (daha fazla örnek öğretin)", False
            return f"Eşik {thr:.3f} olarak ayarlandı".replace(".", ","), True
        if name == "reset":
            insp.reset()
            verdict.reset()
            return "Hafıza silindi", True
        if name in ("more", "less"):
            if insp.threshold is None:
                return "Önce öğretmeyi bitirin", False
            insp.threshold *= 0.9 if name == "more" else 1.1
            how = "daha hassas" if name == "more" else "daha az hassas"
            return f"Eşik {insp.threshold:.3f} ({how})".replace(".", ","), True
    except Exception as e:  # noqa: BLE001  keep the live loop running
        return f"Hata: {e}", False
    return "", False


def describe(insp, defect):
    """What the operator sees: colour, title, hint, keys that make sense now."""
    n, need = insp.n_taught, min_taught(insp)
    if insp.state == READY:
        keys = ("more", "reset", "quit")
        if defect is None:
            return dict(kind="wait", title="EŞİK YOK", hint="R ile sıfırlayıp yeniden öğretin", keys=keys)
        if defect:
            return dict(kind="defect", title="KUSURLU", hint="Kusurun yeri görüntüde", keys=keys)
        return dict(kind="good", title="SAĞLAM", hint="Öğretilen ürünle uyumlu", keys=keys)
    if n == 0:
        return dict(kind="teach", title="ÖĞRETİN", keys=("teach", "quit"),
                    hint="Sağlam ürünü ortaya koyun")
    if n < need:
        return dict(kind="teach", title="ÖĞRETİLİYOR", keys=("teach", "reset", "quit"),
                    hint="Her örnekten önce ürünü biraz oynatın")
    return dict(kind="teach", title="YETERLİ", keys=("teach", "finish", "reset", "quit"),
                hint="Denetlemeye geçebilirsiniz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="2", help="V4L2 index (BRIO is 2 on the O1), video file or image folder")
    ap.add_argument("--model", default=str(TEAM_DIR / "model"))
    ap.add_argument("--mode", default="auto", choices=("auto", "tidl", "cpu"))
    ap.add_argument("--ui", default="monitor", choices=("monitor", "web", "window"))
    ap.add_argument("--port", type=int, default=8080, help="for --ui web")
    ap.add_argument("--width", type=int, default=1280, help="capture width")
    ap.add_argument("--height", type=int, default=720, help="capture height")
    ap.add_argument("--crop", type=float, default=0.8,
                    help="centred square crop, fraction of the shorter side (0 = whole frame)")
    ap.add_argument("--smooth", type=int, default=3, help="median over this many frames")
    ap.add_argument("--threshold-sigma", type=float, default=None)
    ap.add_argument("--calib-images", type=int, default=None)
    ap.add_argument("--no-lock", action="store_true", help="do not lock exposure / white balance")
    ap.add_argument("--no-log", action="store_true", help="do not write runs/live_<time>.csv")
    ap.add_argument("--monitor-margin", type=float, default=0.0,
                    help="percent of the screen left black on every side, if the monitor cuts the edges off")
    ap.add_argument("--monitor-mode", default=None, metavar="WxH",
                    help="e.g. 1920x1080; without it 1366x768 first, key M switches to the next one")
    a = ap.parse_args()

    if a.mode != "cpu" and os.geteuid() != 0:
        print("UYARI: root değil. Hızlandırıcı (TIDL) ve karttaki klavye root ister; sudo ile çalıştırın. "
              "Şimdilik ağ CPU'da çalışacak (görüntü başına saniyeler).", file=sys.stderr)
        a.mode = "cpu"
    stop = []
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    Live(a, stop).run()


class Live:
    def __init__(self, a, stop):
        self.a, self.stop = a, stop
        self.cam = self.monitor = self.screen = self.web = self.log = self.writer = None
        self.heat_on = True
        self.message, self.ok, self.taught_at = "", True, -9.0
        self.said_at, self.shown = 0.0, None
        self.armed = ("", 0.0)              # command waiting for its second press, until when

    # -- start and end -------------------------------------------------------------------
    def run(self):
        a = self.a
        self.keyboard = Keyboard()
        try:
            if a.ui == "monitor":
                from gosterogret.monitor import Monitor
                from gosterogret.screen import Screen
                self.screen = Screen(self.view)
                self.show_busy("HAZIRLANIYOR", "Model yükleniyor")
                want = tuple(map(int, a.monitor_mode.lower().split("x"))) if a.monitor_mode else None
                self.monitor = Monitor(self.screen.draw, margin=a.monitor_margin / 100, want=want)
            elif a.ui == "web":
                from gosterogret.stream import LIVE_BUTTONS, WebUI
                self.web = WebUI(port=a.port, buttons=LIVE_BUTTONS + (
                    ("more", "Daha hassas", "a"), ("less", "Daha az hassas", "z")))
                print(f"web interface: open http://<board-ip>:{a.port}/", flush=True)
            self.fx = FeatureExtractor(a.model, mode=a.mode)
            cfg = self.fx.cfg
            if a.threshold_sigma is not None:
                cfg = cfg.replace(threshold_sigma=a.threshold_sigma)
            if a.calib_images is not None:
                cfg = cfg.replace(calib_images=a.calib_images)
            self.insp, self.verdict = Inspector(self.fx, cfg), Verdict(a.smooth)
            print(f"network on {self.fx.mode} ({self.fx.version}, input {cfg.input_size})", flush=True)
            self.open_camera()
            if not self.stop:
                if not a.no_lock:
                    self.adjust_camera()
                if not a.no_log:
                    self.open_log()
                print("hazır. Boşluk: öğret  Enter: bitir  yukarı/aşağı: hassasiyet  R: sıfırla  H: ısı haritası  "
                      "K: kamera  M: çözünürlük  Esc: çıkış", flush=True)
                self.loop()
        finally:
            self.keyboard.close()
            for part in (self.monitor, self.web, self.log):
                if part:
                    part.close()
            if self.cam:
                self.cam.release()

    def open_camera(self):
        """Waits for the camera: without a terminal in sight the operator can only plug it in."""
        a, said = self.a, False
        while not self.stop:
            try:
                self.cam = Camera(a.camera, a.width, a.height)
                return
            except RuntimeError as e:
                if not said:
                    print("camera:", e, "- waiting", file=sys.stderr, flush=True)
                    said = True
                self.show_busy("KAMERA YOK", "USB kamerayı takın; kendiliğinden devam eder", "error", keys=("quit",))
                end = time.monotonic() + 2
                while time.monotonic() < end and not self.stop:
                    if self.keyboard.poll() in ("quit", "interrupt"):
                        self.stop.append(1)
                    time.sleep(0.05)

    def adjust_camera(self):
        self.show_busy("HAZIRLANIYOR", "Kamera ayarlanıyor (~20 sn). Ürüne ve kameraya dokunmayın")
        try:
            print("exposure lock:", self.cam.lock_exposure(), flush=True)
        except RuntimeError as e:
            print("camera:", e, file=sys.stderr, flush=True)
        self.keyboard.clear()

    def open_log(self):
        (TEAM_DIR / "runs").mkdir(exist_ok=True)
        path = TEAM_DIR / "runs" / time.strftime("live_%Y%m%d_%H%M%S.csv")
        self.log = open(path, "w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.log)
        self.writer.writerow(["t", "state", "event", "score", "score_smooth", "threshold", "defect",
                              "n_taught", "bank", "net_ms", "search_ms", "loop_ms"])
        print("log:", path)

    # -- display -------------------------------------------------------------------------
    def view(self):
        """Newest inspected square, for the display thread."""
        frame = self.cam.latest() if self.cam else None
        return None if frame is None else center_crop(frame, self.a.crop)

    def show_busy(self, title, hint, kind="wait", keys=()):
        self.shown = None
        if self.screen:
            self.screen.update(kind=kind, title=title, hint=hint, keys=keys)

    def show(self, result, smooth, fps):
        insp, fx = self.insp, self.fx
        d = describe(insp, result.is_defect if result else None)
        if self.message and time.monotonic() > self.said_at + MESSAGE_S:
            self.message = ""
        if self.screen:
            info = dict(
                d, result=result, score=smooth, threshold=insp.threshold, heat_on=self.heat_on,
                taught=insp.n_taught, need=min_taught(insp), taught_at=self.taught_at, message=self.message,
                ok=self.ok)
            if result is not None or info != self.shown:        # drawing the text costs more than the picture
                self.screen.update(**info)
                self.shown = info
            return
        lines = [f"{fps:4.1f} FPS  ag {fx.last_net_ms or 0:.0f} ms  hafiza {len(insp.bank)}  "
                 f"ogretilen {insp.n_taught}  [{fx.mode.upper()}]", self.message.translate(ASCII)]
        state = d["title"] + (f"  puan {smooth:.3f} / esik {insp.threshold or 0:.3f}" if result else "")
        crop = self.view()
        shown = cv2.resize(crop, (480, int(480 * crop.shape[0] / crop.shape[1])), interpolation=cv2.INTER_LINEAR)
        picture = overlay.draw(shown, result if self.heat_on else None, state.translate(ASCII), lines, insp.threshold)
        if self.web:
            ok, jpg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 80])
            self.web.publish(jpg.tobytes(), f"{state}\n{d['hint']}\n{self.message}")
        else:
            cv2.imshow("Goster-Ogret", picture)
            cv2.waitKey(1)

    # -- commands ------------------------------------------------------------------------
    def say(self, message, ok=True):
        self.message, self.ok, self.said_at = message, ok, time.monotonic()
        print(f"  {message}", flush=True)

    def confirmed(self, name, question):
        """True on the second press within CONFIRM_S."""
        armed, until = self.armed
        if armed == name and time.monotonic() < until:
            self.armed = ("", 0.0)
            return True
        self.armed = (name, time.monotonic() + CONFIRM_S)
        self.say(question, False)
        return False

    def command(self, name, frame, confirm=True):
        insp = self.insp
        refused = refuses(insp, name)
        if refused:
            self.say(refused, False)
        elif name == "interrupt" or name == "quit" and self.confirmed(name, "Çıkmak için Esc'ye bir kez daha basın"):
            self.stop.append(1)
        elif name == "heat":
            self.heat_on = not self.heat_on
            self.say(f"Isı haritası {'açık' if self.heat_on else 'kapalı'}")
        elif name == "mode" and self.monitor:
            self.monitor.next_mode()
            self.say("Çözünürlük değişiyor, ~5 sn bekleyin")
        elif name == "camera":
            self.adjust_camera()
            self.say("Kamera yeniden ayarlandı")
        elif name in ("teach", "finish", "reset", "more", "less"):
            if name == "reset" and confirm and insp.n_taught and not self.confirmed(
                    name, "Öğretilenler silinecek: R'ye bir kez daha basın"):
                return
            if name == "finish" and insp.state != READY:
                self.show_busy("HESAPLANIYOR", "Eşik ayarlanıyor")
            self.say(*handle(insp, self.verdict, name, frame))
            if name == "teach" and self.ok:
                self.taught_at = time.monotonic()

    # -- main loop -----------------------------------------------------------------------
    def loop(self):
        insp, times, said = self.insp, deque(maxlen=30), None
        while not self.stop:
            t0 = time.perf_counter()
            name, done = self.keyboard.poll(), None
            if not name and self.web:
                name, done = self.web.poll() or ("", None)
            try:
                raw = self.cam.read()
            except RuntimeError as e:          # a dropped USB frame must not end the demo
                print("camera:", e, "- retrying", file=sys.stderr, flush=True)
                self.show_busy("KAMERA YOK", "Kameradan görüntü gelmiyor, USB kablosunu kontrol edin", "error",
                               keys=("quit",))
                if name in ("quit", "interrupt"):
                    break
                time.sleep(0.2)
                continue
            frame = for_network(center_crop(raw, self.a.crop), self.fx.cfg.input_size)
            if name:
                self.command(name, frame, confirm=done is None)
                said = None
            result = insp.inspect(frame) if insp.state == READY else None
            smooth = None
            if result is not None:
                smooth, result.is_defect = self.verdict.update(result.score, insp.threshold)
                if result.is_defect != said:
                    said = result.is_defect
                    print(f"{'KUSURLU' if said else 'SAĞLAM'}  puan {smooth:.3f}  eşik {insp.threshold or 0:.3f}",
                          flush=True)
            times.append(time.perf_counter() - t0)
            self.show(result, smooth, len(times) / sum(times))
            if done:
                done.set()
            if self.writer:
                self.writer.writerow([f"{time.time():.3f}", insp.state, name,
                                      "" if result is None else f"{result.score:.5f}",
                                      "" if smooth is None else f"{smooth:.5f}",
                                      "" if insp.threshold is None else f"{insp.threshold:.5f}",
                                      "" if result is None or result.is_defect is None else int(result.is_defect),
                                      insp.n_taught, len(insp.bank), f"{self.fx.last_net_ms or 0:.2f}",
                                      "" if result is None else f"{result.t_search_ms:.2f}",
                                      f"{times[-1] * 1000:.1f}"])


if __name__ == "__main__":
    main()
