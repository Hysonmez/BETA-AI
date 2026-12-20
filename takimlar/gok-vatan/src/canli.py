import argparse
import collections
import glob
import json
import logging
import os
import platform
import queue
import signal
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plakaoku.camera import openSource
from plakaoku.detector import PlateDetector
from plakaoku.metrics import iou
from plakaoku.ocr import PlateReader, cropPlate
from plakaoku.overlay import draw
from plakaoku.pipeline import modelDir
from plakaoku.plates import cleanRead, formatPlate
from plakaoku.stream import Broadcast, serve
from plakaoku.tracker import IouTracker

log = logging.getLogger("canli")
testVideo = Path(__file__).resolve().parent.parent / "docs" / "test_videosu.mp4"


class Mailbox:
    def __init__(self):
        self.ready, self.item = threading.Condition(), None

    def put(self, item):
        with self.ready:
            self.item = item
            self.ready.notify()

    def take(self, timeout=0.2):
        with self.ready:
            if self.item is None: self.ready.wait(timeout)
            item, self.item = self.item, None
            return item


class Rate:
    def __init__(self, window=2.0):
        self.window, self.times = window, collections.deque()

    def tick(self):
        now = time.monotonic()
        self.times.append(now)
        while self.times and now - self.times[0] > self.window: self.times.popleft()

    def value(self):
        now = time.monotonic()
        while self.times and now - self.times[0] > self.window: self.times.popleft()
        return len(self.times) / self.window


def chipTemperature():
    values = []
    for path in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            values.append(int(Path(path).read_text().strip()) / 1000.0)
        except (OSError, ValueError):
            continue
    return round(max(values), 1) if values else None


def raisePriority(priority):
    if priority <= 0 or not hasattr(os, "sched_setscheduler"): return False
    try:
        os.sched_setscheduler(threading.get_native_id(), os.SCHED_FIFO, os.sched_param(priority))
    except OSError as ex:
        log.warning(f"gerçek zamanlı öncelik verilemedi (--oncelik {priority}): {ex}")
        return False
    return True


def hiddenBoxes(boxes, alive, tracks, target):
    kept = [t.box for t in tracks if target and t.plate == target]
    return [list(b[:4]) for b in list(boxes) + [t.box for t in alive] if not any(iou(b, k) > 0.3 for k in kept)]


class LiveApp:
    def __init__(self, args):
        self.args, self.stop, self.failed = args, threading.Event(), False
        self.target = cleanRead(args.hedef)
        self.private = args.gizli
        self.source = openSource(args.kaynak, args.genislik, args.yukseklik, args.fps, loop=not args.tek_gecis, paced=not args.hizli)
        self.sources = {"ana": args.kaynak, "test": f"video:{args.test_videosu}"}
        self.current = self.wanted = args.kaynak
        self.switched = False
        first = PlateDetector(Path(args.model) / "tespit", args.motor, 1, args.guven, fast=True)
        cores = args.c7x if first.backend == "tidl" else 1
        self.detectors = [first] + [PlateDetector(Path(args.model) / "tespit", "tidl", core, args.guven, fast=True) for core in range(2, cores + 1)]
        self.reader = PlateReader(Path(args.model) / "okuma", args.motor, cores)
        self.engine = f"C7x x{cores} (TIDL)" if first.backend == "tidl" else ("A53 (CPU)" if platform.machine() == "aarch64" else f"CPU ({platform.machine()})")
        self.tracker = IouTracker()
        self.frames, self.ocrJobs, self.results, self.ocrResults = Mailbox(), Mailbox(), queue.Queue(maxsize=8), queue.Queue()
        self.cameraRate, self.detectRate = Rate(), Rate()
        self.inferMs, self.ocrMs = collections.deque(maxlen=120), collections.deque(maxlen=60)
        self.latest, self.ocrBusy, self.readCount, self.locked, self.announced, self.saved = None, False, 0, False, set(), 0
        self.temperature, self.temperatureAt, self.stateAt = None, -1e9, -1e9
        self.broadcast = Broadcast()
        self.broadcast.onPrivate = self.enablePrivacy
        if self.sources["ana"] != self.sources["test"] and Path(args.test_videosu).is_file(): self.broadcast.onSource = self.chooseSource
        if args.kaydet: Path(args.kaydet).mkdir(parents=True, exist_ok=True)

    def guarded(self, loop, *args):
        try:
            loop(*args)
        except Exception:
            log.exception(f"{threading.current_thread().name} iş parçacığı hata verdi; uygulama durduruluyor")
            self.failed = True
            self.stop.set()

    def chooseSource(self, name):
        if name not in self.sources: return False
        self.wanted = self.sources[name]
        return True

    def enablePrivacy(self):
        if not self.private: log.info("gizlilik kipi arayüzden açıldı; yalnız uygulama yeniden başlatılınca kapanır")
        self.private, self.stateAt = True, -1e9
        return True

    def switchSource(self):
        spec = self.wanted
        log.info(f"kaynak değişiyor: {self.current} -> {spec}")
        self.source.close()
        try:
            self.source = openSource(spec, self.args.genislik, self.args.yukseklik, self.args.fps)
        except Exception:
            log.exception(f"kaynak açılamadı: {spec}; önceki kaynağa dönülüyor")
            self.wanted = spec = self.current
            self.source = openSource(spec, self.args.genislik, self.args.yukseklik, self.args.fps, loop=not self.args.tek_gecis, paced=not self.args.hizli)
        self.current, self.switched = spec, True

    def captureLoop(self):
        seq, misses, lastSave = 0, 0, 0.0
        while not self.stop.is_set():
            if self.wanted != self.current: misses = 0; self.switchSource()
            frame = self.source.read()
            if frame is None:
                misses += 1
                if not self.source.live or misses > 40:
                    log.info("kaynak bitti" if not self.source.live else "kameradan kare gelmiyor")
                    self.stop.set()
                continue
            misses, seq = 0, seq + 1
            self.cameraRate.tick()
            self.frames.put((seq, frame))
            if self.args.kaydet and not self.private and time.monotonic() - lastSave >= self.args.aralik:
                lastSave, self.saved = time.monotonic(), self.saved + 1
                cv2.imwrite(str(Path(self.args.kaydet) / f"saha_{int(time.time())}_{self.saved:04d}.jpg"), frame.bgr(), [cv2.IMWRITE_JPEG_QUALITY, 95])

    def detectLoop(self, detector):
        raisePriority(self.args.oncelik)
        while not self.stop.is_set():
            item = self.frames.take()
            if item is None: continue
            seq, frame = item
            start = time.perf_counter()
            boxes = detector.inferPrescaled(frame.det, *frame.size) if frame.det is not None else detector.infer(frame.bgr())
            self.inferMs.append((time.perf_counter() - start) * 1000.0)
            try:
                self.results.put((seq, frame, boxes), timeout=0.5)
            except queue.Full:
                continue

    def ocrLoop(self):
        while not self.stop.is_set():
            job = self.ocrJobs.take()
            if job is None: continue
            trackId, frame, box = job
            start = time.perf_counter()
            roi = cropPlate(frame.bgr(), box, 0.10)
            raw, plate, conf = self.reader.read(roi) if roi is not None else ("", "", 0.0)
            self.ocrMs.append((time.perf_counter() - start) * 1000.0)
            self.ocrResults.put((trackId, raw, plate, conf))

    def applyReads(self):
        while not self.ocrResults.empty():
            trackId, raw, plate, conf = self.ocrResults.get()
            self.ocrBusy, self.readCount = False, self.readCount + 1
            track = self.tracker.byId(trackId)
            if track is None: continue
            track.addRead(raw, plate, conf)
            if not track.plate or (track.id, track.plate) in self.announced: continue
            self.announced.add((track.id, track.plate))
            matched = bool(self.target) and track.plate == self.target
            if matched and not self.locked: log.info(f"HEDEF KİLİTLENDİ: {formatPlate(track.plate)} (güven {track.plateConf:.2f})")
            elif not self.private: log.info(f"plaka onaylandı: {formatPlate(track.plate)} (güven {track.plateConf:.2f}, {track.reads} okuma)")

    def scheduleRead(self, frame, tracks):
        if self.ocrBusy: return
        now = time.monotonic()
        due = [t for t in tracks if t.width >= self.args.asgari_genislik and now - t.lastOcr >= (self.args.yeniden if t.plate else 0.08)]
        if not due: return
        track = min(due, key=lambda t: t.lastOcr)
        track.lastOcr, self.ocrBusy = now, True
        self.ocrJobs.put((track.id, frame, list(track.box)))

    def state(self, tracks):
        now = time.monotonic()
        if now - self.temperatureAt >= 2.0: self.temperature, self.temperatureAt = chipTemperature(), now
        shown = [t for t in tracks if t.plate and (not self.private or t.plate == self.target)]
        return {"kaynak": "test videosu" if self.current == self.sources["test"] else self.current.split(":")[0], "secim": "test" if self.current == self.sources["test"] else "ana",
                "geciliyor": self.wanted != self.current, "secilebilir": self.broadcast.onSource is not None, "motor": self.engine, "kameraFps": round(self.cameraRate.value(), 1), "tespitFps": round(self.detectRate.value(), 1),
                "tespitMs": round(sum(self.inferMs) / len(self.inferMs), 1) if self.inferMs else None, "okumaMs": round(sum(self.ocrMs) / len(self.ocrMs), 1) if self.ocrMs else None,
                "okumaSayisi": self.readCount, "sicaklik": self.temperature, "hedef": formatPlate(self.target) if self.target else "",
                "kilit": ("VAR" if self.locked else "YOK") if self.target else "", "gizlilik": "AÇIK" if self.private else "KAPALI", "plakalar": [formatPlate(t.plate) for t in shown]}

    def streamLoop(self):
        period = 1.0 / self.args.yayin_fps
        while not self.stop.wait(period):
            if self.latest is None or not self.broadcast.watched: continue
            frame, tracks, hidden, state, private = self.latest
            image = frame.bgr().copy()
            status = f"TESPIT {state['tespitFps']:.0f}/sn  {self.engine}  {state['tespitMs'] or 0:.1f} ms  OKUMA {state['okumaMs'] or 0:.1f} ms"
            draw(image, tracks, self.target, private, status, hidden)
            if image.shape[1] > self.args.yayin_genislik:
                image = cv2.resize(image, (self.args.yayin_genislik, round(image.shape[0] * self.args.yayin_genislik / image.shape[1])), interpolation=cv2.INTER_AREA)
            self.broadcast.publish(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 72])[1].tobytes())

    def run(self):
        workers = [threading.Thread(target=self.guarded, args=(self.captureLoop,), name="kamera", daemon=True),
                   threading.Thread(target=self.guarded, args=(self.ocrLoop,), name="okuma", daemon=True),
                   threading.Thread(target=self.guarded, args=(self.streamLoop,), name="cizim", daemon=True)]
        workers += [threading.Thread(target=self.guarded, args=(self.detectLoop, d), name=f"tespit{i + 1}", daemon=True) for i, d in enumerate(self.detectors)]
        for w in workers: w.start()
        lastSeq, lastLog, started = 0, time.monotonic(), time.monotonic()
        while not self.stop.is_set():
            if self.args.sure and time.monotonic() - started >= self.args.sure: break
            try:
                seq, frame, boxes = self.results.get(timeout=0.2)
            except queue.Empty:
                continue
            if seq <= lastSeq: continue
            lastSeq = seq
            self.detectRate.tick()
            if self.switched: self.tracker, self.switched, self.announced = IouTracker(), False, set()
            tracks = self.tracker.update(boxes)
            self.applyReads()
            self.locked = bool(self.target) and any(t.plate == self.target for t in tracks)
            self.scheduleRead(frame, tracks)
            if time.monotonic() - self.stateAt >= 0.2: self.broadcast.state, self.stateAt = self.state(tracks), time.monotonic()
            state, private = self.broadcast.state, self.private
            hidden = hiddenBoxes(boxes, self.tracker.tracks, tracks, self.target) if private else []
            self.latest = (frame, [SimpleNamespace(box=list(t.box), plate=t.plate, lastRaw=t.lastRaw, score=t.score) for t in tracks], hidden, state, private)
            if time.monotonic() - lastLog >= 5.0:
                lastLog = time.monotonic()
                log.info(f"kamera {state['kameraFps']}/sn, tespit {state['tespitFps']}/sn ({self.engine}, {state['tespitMs']} ms), okuma {state['okumaMs']} ms, "
                         f"iz {len(tracks)}, onaylı {len(state['plakalar'])}" + (f", yonga {state['sicaklik']} °C" if state["sicaklik"] else ""))
        last = dict(self.broadcast.state)
        self.stop.set()
        for w in workers: w.join(2.0)
        self.source.close()
        for d in self.detectors: d.close()
        self.reader.close()
        return {**self.state(self.tracker.active()), **{k: last[k] for k in ("kameraFps", "tespitFps", "tespitMs", "okumaMs") if last.get(k) is not None}}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Canlı plaka tespiti ve okuma (T3 Gemstone O1). Tespit iki C7x çekirdeğinde, okuma C7x'te çalışır; izler kareler "
                                                 "arasında takip edilir, plaka metni çok kareli oylamayla onaylanır. Görüntü tarayıcıdan izlenir: http://<kart>:8080")
    parser.add_argument("--kaynak", default="usb:0", help="usb:<aygıt ya da numara> | csi:imx708 | gst:<'appsink name=sink' ile biten boru hattı> | video:<dosya> | klasor:<dizin>")
    parser.add_argument("--model", default=str(modelDir), help="model klasörü")
    parser.add_argument("--motor", default="auto", choices=("auto", "tidl", "cpu"), help="auto: C7x varsa TIDL, yoksa işlemci")
    parser.add_argument("--c7x", type=int, default=2, choices=(1, 2), help="tespite ayrılan C7x çekirdeği sayısı")
    parser.add_argument("--genislik", type=int, default=1280)
    parser.add_argument("--yukseklik", type=int, default=720)
    parser.add_argument("--fps", type=float, default=30.0, help="USB kamera ve klasör kaynağı için kare hızı")
    parser.add_argument("--guven", type=float, default=0.25, help="tespit güven eşiği")
    parser.add_argument("--asgari-genislik", type=float, default=60.0, help="bundan dar plaka kutuları okunmaz (piksel)")
    parser.add_argument("--yeniden", type=float, default=2.0, help="onaylı plakanın yeniden okunma aralığı (sn)")
    parser.add_argument("--hedef", default="", help="aranan plaka (ör. '34 ABC 123'); eşleşen iz HEDEF olarak işaretlenir")
    parser.add_argument("--gizli", action="store_true", help="gizlilik kipi: hedef dışındaki bütün tespitler görüntüde bulanıklaştırılır, günlüğe ve arayüze yazılmaz (çalışırken arayüzdeki düğmeyle de açılır, yalnız yeniden başlatınca kapanır)")
    parser.add_argument("--port", type=int, default=8080, help="tarayıcı arayüzü kapısı (0 = arayüz kapalı, karttan görüntü çıkmaz)")
    parser.add_argument("--adres", default="0.0.0.0", help="arayüzün dinlediği adres (yalnız karttan izlemek için 127.0.0.1)")
    parser.add_argument("--yayin-fps", type=float, default=12.0)
    parser.add_argument("--yayin-genislik", type=int, default=960)
    parser.add_argument("--kaydet", default="", help="ham kareleri bu klasöre kaydeder (yalnız test verisi toplamak için; --gizli ile birlikte kullanılamaz)")
    parser.add_argument("--aralik", type=float, default=0.5, help="--kaydet için kareler arası süre (sn)")
    parser.add_argument("--sure", type=float, default=0.0, help="bu kadar saniye sonra durur (0 = Ctrl+C'ye kadar)")
    parser.add_argument("--test-videosu", default=str(testVideo), help="arayüzdeki düğmeyle canlı kaynak yerine oynatılan test videosu (gerçek çekim, plakalar kurmaca)")
    parser.add_argument("--tek-gecis", action="store_true", help="video/klasör kaynağı bitince dur (varsayılan: başa sar)")
    parser.add_argument("--hizli", action="store_true", help="video kaynağını kare hızına bağlamadan, işlenebildiği kadar hızlı oku")
    parser.add_argument("--oncelik", type=int, default=0, help="tespit iş parçacıklarının gerçek zamanlı (SCHED_FIFO) önceliği; 0 = kapalı, yalnız root ile etkili")
    args = parser.parse_args(argv)
    if args.gizli and args.kaydet: parser.error("--kaydet ham kare yazar; gizlilik kipiyle (--gizli) birlikte kullanılamaz")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    sys.setswitchinterval(0.001)
    app = LiveApp(args)
    for sig in (signal.SIGINT, signal.SIGTERM): signal.signal(sig, lambda *_: app.stop.set())
    if args.port:
        serve(app.broadcast, args.port, args.adres)
        log.info(f"arayüz: http://<kartın adresi>:{args.port}  (çıkarım: {app.engine})")
    print(json.dumps(app.run(), ensure_ascii=False, indent=1))
    return 1 if app.failed else 0


if __name__ == "__main__":
    sys.exit(main())
