import gc
import logging
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("kamera")
imageSuffixes = (".jpg", ".jpeg", ".png")
uvMinStd, uvMargin, uvVotesNeeded = 3.0, 0.6, 3
csiPipelines = {
    "imx708": "v4l2src device=/dev/video-imx708-cam0 io-mode=dmabuf-import ! queue leaky=2 ! video/x-bayer,width=1536,height=864,framerate=60/1,format=rggb10 ! "
              "tiovxisp sensor-name=imx708 dcc-isp-file=/opt/imaging/imx708/linear/dcc_viss.bin format-msb=9 sink_0::dcc-2a-file=/opt/imaging/imx708/linear/dcc_2a.bin "
              "sink_0::device=/dev/v4l-imx708-subdev0 ! video/x-raw,format=NV12 ! tiovxmultiscaler name=msc src_0::pool-size=8 src_1::pool-size=8 "
              "msc. ! queue ! video/x-raw,format=NV12,width={width},height={height} ! appsink name=sink max-buffers=4 drop=true "
              "msc. ! queue ! video/x-raw,format=NV12,width={detWidth},height={detHeight} ! appsink name=det max-buffers=4 drop=true",
}
swappedMain = {"imx708"}


class Frame:
    def __init__(self, bgr=None, nv12=None, det=None, swapped=False):
        self.pixels, self.nv12, self.det, self.swapped = bgr, nv12, det, swapped

    @property
    def size(self):
        return (self.pixels.shape[1], self.pixels.shape[0]) if self.pixels is not None else (self.nv12.shape[1], self.nv12.shape[0] * 2 // 3)

    def bgr(self):
        if self.pixels is None: self.pixels = cv2.cvtColor(self.nv12, cv2.COLOR_YUV2BGR_NV21 if self.swapped else cv2.COLOR_YUV2BGR_NV12)
        return self.pixels


def uvOrderVote(mainNv12, detRgb):
    height, width = mainNv12.shape[0] * 2 // 3, mainNv12.shape[1]
    size = (max(1, detRgb.shape[1] // 2), max(1, detRgb.shape[0] // 2))
    uv = mainNv12[height:height + height // 2].reshape(height // 2, width // 2, 2)
    main = cv2.resize(uv, size, interpolation=cv2.INTER_LINEAR).reshape(-1, 2).astype(np.float32) - 128.0
    ref = cv2.resize(cv2.cvtColor(detRgb, cv2.COLOR_RGB2YUV), size, interpolation=cv2.INTER_AREA).reshape(-1, 3)[:, 1:].astype(np.float32) - 128.0
    if min(main.std(axis=0).min(), ref.std(axis=0).min()) < uvMinStd: return 0
    c = np.corrcoef(np.hstack([main, ref]).T)
    same, crossed = c[0, 2] + c[1, 3], c[0, 3] + c[1, 2]
    return 1 if crossed - same > uvMargin else -1 if same - crossed > uvMargin else 0


class VideoSource:
    live = False

    def __init__(self, path, loop=True, paced=True):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened(): raise RuntimeError(f"video açılamadı: {path}")
        self.fps, self.loop, self.paced, self.due = self.cap.get(cv2.CAP_PROP_FPS) or 30.0, loop, paced, time.monotonic()

    def read(self):
        ok, frame = self.cap.read()
        if not ok and self.loop:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        if not ok: return None
        if self.paced:
            self.due = max(self.due + 1.0 / self.fps, time.monotonic() - 0.5)
            time.sleep(max(0.0, self.due - time.monotonic()))
        return Frame(bgr=frame)

    def close(self):
        self.cap.release()


class FolderSource:
    live = False

    def __init__(self, folder, fps=5.0, loop=True):
        self.paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in imageSuffixes)
        if not self.paths: raise RuntimeError(f"{folder}: görüntü yok")
        self.fps, self.loop, self.index = fps, loop, 0

    def read(self):
        for _ in range(len(self.paths)):
            if self.index >= len(self.paths):
                if not self.loop: return None
                self.index = 0
            frame = cv2.imread(str(self.paths[self.index]))
            self.index += 1
            if frame is None: continue
            time.sleep(1.0 / self.fps)
            return Frame(bgr=frame)
        return None

    def close(self):
        pass


class UsbSource:
    live = True

    def __init__(self, device, width, height, fps):
        device = int(device) if str(device).isdigit() else str(device)
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2) if sys.platform.startswith("linux") else cv2.VideoCapture(device)
        if not self.cap.isOpened(): raise RuntimeError(f"USB kamera açılamadı: {device}")
        for prop, value in ((cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")), (cv2.CAP_PROP_FRAME_WIDTH, width), (cv2.CAP_PROP_FRAME_HEIGHT, height),
                            (cv2.CAP_PROP_FPS, fps), (cv2.CAP_PROP_BUFFERSIZE, 1)):
            self.cap.set(prop, value)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or fps

    def read(self):
        ok, frame = self.cap.read()
        return Frame(bgr=frame) if ok else None

    def close(self):
        self.cap.release()


class GstSource:
    live = True
    pairTries, detWaitMs = 4, 5

    def __init__(self, pipeline, fps=60.0, swapped=False):
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        Gst.init(None)
        self.gst, self.pipe, self.fps = Gst, Gst.parse_launch(pipeline), fps
        self.sink, self.detSink = self.pipe.get_by_name("sink"), self.pipe.get_by_name("det")
        if self.sink is None: raise RuntimeError("boru hattında 'appsink name=sink' yok")
        self.pending, self.swapped, self.learned, self.votes, self.count, self.tally = None, swapped, False, [], 0, {}
        started = self.pipe.set_state(Gst.State.PLAYING) != Gst.StateChangeReturn.FAILURE
        if not started or self.sink.emit("try-pull-sample", 5 * Gst.SECOND) is None:
            error = self.pipe.get_bus().pop_filtered(Gst.MessageType.ERROR)
            self.pipe.set_state(Gst.State.NULL)
            raise RuntimeError("GStreamer kamera açılamadı: " + (error.parse_error()[0].message if error is not None else "5 sn içinde kare gelmedi"))

    def pixels(self, sample):
        caps = sample.get_caps().get_structure(0)
        width, height, kind = caps.get_value("width"), caps.get_value("height"), caps.get_value("format")
        if kind not in ("NV12", "BGR", "RGB"): raise RuntimeError(f"appsink {kind} veriyor; boru hattı NV12, BGR ya da RGB ile bitmeli")
        buf = sample.get_buffer()
        ok, info = buf.map(self.gst.MapFlags.READ)
        if not ok: return None, kind
        try:
            data = np.frombuffer(info.data, np.uint8)
            if kind == "NV12":
                rows = height * 3 // 2
                stride = len(data) // rows if len(data) % rows == 0 and width <= len(data) // rows <= width + 256 else width
                return np.ascontiguousarray(data[:stride * rows].reshape(rows, stride)[:, :width]), kind
            stride = (width * 3 + 3) & ~3
            return np.ascontiguousarray(data[:stride * height].reshape(height, stride)[:, :width * 3].reshape(height, width, 3)), kind
        finally:
            buf.unmap(info)

    def pairedDet(self, sample):
        pts, gst = sample.get_buffer().pts, self.gst
        for _ in range(self.pairTries):
            det, self.pending = self.pending or self.detSink.emit("try-pull-sample", self.detWaitMs * gst.MSECOND), None
            if det is None: return None
            other = det.get_buffer().pts
            if other == pts: return det
            if pts < other < pts + gst.SECOND:
                self.pending = det
                return None
        return None

    def detRgb(self, sample):
        data, kind = self.pixels(sample)
        if data is None: return None
        return cv2.cvtColor(data, cv2.COLOR_YUV2RGB_NV12) if kind == "NV12" else data if kind == "RGB" else cv2.cvtColor(data, cv2.COLOR_BGR2RGB)

    def learnUvOrder(self, nv12, det):
        vote = uvOrderVote(nv12, det)
        self.tally[vote] = self.tally.get(vote, 0) + 1
        if vote: self.votes = (self.votes + [vote])[-uvVotesNeeded:]
        if len(self.votes) < uvVotesNeeded or len(set(self.votes)) != 1: return
        self.swapped, self.learned = self.votes[0] > 0, True
        log.info("ana kare akışı " + ("NV21 (V önce) geliyor; renkler buna göre çevriliyor" if self.swapped else "NV12 (U önce) geliyor"))

    def read(self):
        sample = self.sink.emit("try-pull-sample", 500 * self.gst.MSECOND)
        if sample is None: return None
        data, kind = self.pixels(sample)
        if data is None: return None
        paired = self.pairedDet(sample) if self.detSink is not None else None
        det = self.detRgb(paired) if paired is not None else None
        if kind != "NV12": return Frame(bgr=data if kind == "BGR" else cv2.cvtColor(data, cv2.COLOR_RGB2BGR), det=det)
        self.count += 1
        if not self.learned and det is not None and (self.count <= 60 or self.count % 30 == 0): self.learnUvOrder(data, det)
        return Frame(nv12=data, det=det, swapped=self.swapped)

    def close(self, drainSec=6.0):
        if self.tally and not self.learned:
            log.info(f"ana karenin renk sırası sahneden öğrenilemedi (ters {self.tally.get(1, 0)}, düz {self.tally.get(-1, 0)}, kararsız {self.tally.get(0, 0)} oy); "
                     f"varsayılan {'NV21' if self.swapped else 'NV12'} kullanıldı")
        self.pending = None
        gc.collect()
        gst, done = self.gst, threading.Event()
        worker = threading.Thread(target=lambda: (self.pipe.set_state(gst.State.NULL), done.set()), name="gstKapat", daemon=True)
        worker.start()
        deadline = time.monotonic() + drainSec
        while not done.wait(0.005) and time.monotonic() < deadline:
            for sink in (self.sink, self.detSink):
                if sink is not None: sink.emit("try-pull-sample", 10 * gst.MSECOND)
        if not done.is_set(): log.error("GStreamer boru hattı kapanmadı (NULL geçişi takıldı)")


def openSource(spec, width=1280, height=720, fps=30.0, detSize=(512, 288), loop=True, paced=True):
    kind, _, value = spec.partition(":")
    if kind == "video": return VideoSource(value, loop, paced)
    if kind == "klasor": return FolderSource(value, fps, loop)
    if kind == "usb": return UsbSource(value or 0, width, height, fps)
    if kind == "csi":
        if value not in csiPipelines: raise ValueError(f"hazır CSI boru hattı yok: {value} (seçenekler: {', '.join(csiPipelines)}; başka kamera için gst:<boru hattı>)")
        return GstSource(csiPipelines[value].format(width=width, height=height, detWidth=detSize[0], detHeight=detSize[1]), 60.0, value in swappedMain)
    if kind == "gst": return GstSource(value.format(width=width, height=height, detWidth=detSize[0], detHeight=detSize[1], fps=int(fps)), fps)
    raise ValueError(f"kaynak biçimi tanınmadı: {spec} (usb:<aygıt>, csi:imx708, gst:<boru hattı>, video:<dosya>, klasor:<dizin>)")
