"""Inspection decisions and camera acquisition for the YouthX operator panel."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from threading import Lock
import time

import numpy as np

from youthx.camera import Camera, HEIGHT, LatestCamera, PREVIEW_HEIGHT, PREVIEW_WIDTH, WIDTH
from youthx.inspection import WhiteBalance
from youthx.references import Defect

TEAM = Path(__file__).resolve().parents[2]
CLEAN_FRAMES = 3
UNCERTAIN_FRAMES = 3
FULL_VIEW = (0, 0, PREVIEW_WIDTH, PREVIEW_HEIGHT)
DEMO_SAMPLES = ("fabric", "oil", "scratch", "hole", "discoloration", "background", "offline")
REASONS = {
    "defect": "Kusur adayı algılandı",
    "target": "Hedef kumaş doğrulanamadı",
    "camera": "Taze kamera karesi alınamıyor",
    "manual": "Operatör duruşu",
}


@dataclass(frozen=True)
class CheckedFrame:
    number: int
    captured: float
    checked: float
    surface: str
    defects: list[Defect]
    pixels: np.ndarray
    margin: float | None = None

    @property
    def alarm(self):
        return self.margin >= 0 if self.margin is not None else bool(self.defects)



def inspection_roi(values):
    x, y, width, height = values
    if (any(type(value) is not int for value in values) or min(x, y) < 0 or
            min(width, height) < 48 or x + width > PREVIEW_WIDTH or y + height > PREVIEW_HEIGHT):
        raise ValueError("Denetim alanı kamera içinde olmalı ve en az 48×48 piksel içermeli.")
    return tuple(values)


def crop_references(photos, roi):
    x, y, width, height = roi
    for photo in photos:
        bounds = None
        if photo.box:
            left, top, right, bottom = photo.box
            bounds = max(left - x, 0), max(top - y, 0), min(right - x, width), min(bottom - y, height)
            overlap = max(0, bounds[2] - bounds[0]) * max(0, bounds[3] - bounds[1])
            if overlap < 0.60 * (right - left) * (bottom - top):
                continue
        yield replace(photo, pixels=photo.pixels[y:y + height, x:x + width], box=bounds)


class Station:
    def __init__(self, references, sensitivity=0.55, max_age=0.5, *, demo=False, roi=FULL_VIEW, edge=None, reviewer=None, preview_only=False):
        self.edge, self.reviewer = edge, reviewer
        if edge is not None and edge.roi != roi:
            raise ValueError("Edge modeli ve denetim alanı uyuşmuyor")
        self.references = references
        self.sensitivity = sensitivity
        self.max_age = max_age
        self.demo = demo
        self.preview_only = preview_only
        self.roi = roi
        self.sample = "fabric"
        self.lock = Lock()
        self.latest = self.evidence = None
        self.clean_frames = 0
        self.uncertain_frames = 0
        self.armed = False
        self.reason = None
        self.camera_error = None
        self.events = deque(maxlen=8)
        self.timings = deque(maxlen=20)

    def log(self, message):
        self.events.appendleft({"time": datetime.now().strftime("%H:%M:%S"), "message": message})

    def halt(self, reason, evidence=None):
        if self.reason is None:
            self.reason, self.evidence = reason, evidence
            self.armed = False
            self.clean_frames = 0
            self.log(REASONS[reason])
            if self.reviewer:
                if reason == "defect":
                    self.reviewer.submit(evidence)
                else:
                    self.reviewer.clear()

    def fresh(self, now):
        return (self.latest is not None and self.camera_error is None and
                0 <= now - self.latest.captured <= self.max_age)

    def watch(self, now):
        if not self.fresh(now):
            self.clean_frames = 0
            if self.armed:
                self.halt("camera")

    def receive(self, pixels, captured, number):
        x, y, width, height = self.roi
        area = pixels[y:y + height, x:x + width]
        surface = self.references.target(area)
        margin = None
        hits = []
        if surface == "fabric" and not self.preview_only:
            if self.edge is not None:
                margin = self.edge.margin(pixels)
                if not np.isfinite(margin):
                    raise ValueError("Geçersiz Edge çıktısı")
            else:
                hits = self.references.inspect(area, self.sensitivity)[0]
        candidates = []
        for hit in hits:
            region = hit.region
            mapped = replace(region, left=region.left + x, right=region.right + x,
                             top=region.top + y, bottom=region.bottom + y)
            candidates.append(replace(hit, region=mapped))
        self.update(CheckedFrame(number, captured, time.monotonic(), surface, candidates, pixels, margin))

    def update(self, frame):
        with self.lock:
            self.watch(frame.checked)
            if self.latest and frame.captured <= self.latest.captured:
                return
            self.latest = frame
            self.camera_error = None
            if not self.fresh(frame.checked):
                self.watch(frame.checked)
                return
            self.timings.append(frame.checked)
            clean = not self.preview_only and frame.surface == "fabric" and not frame.alarm
            self.clean_frames = min(CLEAN_FRAMES, self.clean_frames + 1) if clean else 0
            self.uncertain_frames = self.uncertain_frames + 1 if frame.surface == "unknown" else 0
            if self.armed and frame.alarm:
                self.halt("defect", frame)
            elif self.armed and (frame.surface == "foreign" or self.uncertain_frames >= UNCERTAIN_FRAMES):
                self.halt("target", frame)

    def camera_failed(self, message):
        with self.lock:
            self.camera_error = message
            self.timings.clear()
            self.watch(time.monotonic())

    def command(self, action, sample=None):
        with self.lock:
            self.watch(time.monotonic())
            if action == "demo":
                if not self.demo or sample not in DEMO_SAMPLES:
                    raise ValueError("Geçersiz prova numunesi")
                self.sample = sample
            elif action == "review":
                if not self.reviewer or not self.fresh(time.monotonic()) or self.latest.surface != "fabric" or self.reason or self.armed:
                    raise ValueError("Kare incelemesi için canlı hedef kumaş ve bekleme durumu gerekli.")
                self.reviewer.submit(self.latest)
            elif action == "stop":
                if self.armed:
                    self.halt("manual")
            elif action == "start":
                if self.reason or self.armed or self.clean_frames < CLEAN_FRAMES:
                    raise ValueError("Başlatmak için hedef kumaşta üç taze, temiz kare gerekir.")
                if self.reviewer:
                    self.reviewer.clear()
                self.armed = True
                self.log("Denetim başladı")
            elif action == "reset":
                if not self.reason or self.clean_frames < CLEAN_FRAMES:
                    raise ValueError("Sıfırlamak için hedef kumaşta üç taze, temiz kare gerekir.")
                if self.reviewer:
                    self.reviewer.clear()
                self.reason = self.evidence = None
                self.log("Duruş onaylandı. Denetim başlatılabilir.")
            else:
                raise ValueError("Geçersiz işlem")

    def snapshot(self):
        with self.lock:
            now = time.monotonic()
            self.watch(now)
            fresh = self.fresh(now)
            ready = self.clean_frames == CLEAN_FRAMES
            status = "stop" if self.reason else "run" if self.armed else "ready" if ready else "wait"
            fps = ((len(self.timings) - 1) / (self.timings[-1] - self.timings[0])
                   if fresh and len(self.timings) > 1 and self.timings[-1] > self.timings[0] else 0)
            return {
                "status": status, "reason": REASONS.get(self.reason), "fault": self.camera_error,
                "ready": ready, "fresh": fresh, "fps": round(fps, 1),
                "clean_frames": self.clean_frames, "needed": CLEAN_FRAMES,
                "live": self.latest, "evidence": self.evidence,
                "events": list(self.events),
                "review": self.reviewer.snapshot() if self.reviewer else None,
            }


def camera_loop(args, station, closing):
    number = 0
    while not closing.is_set():
        try:
            if not Path(args.device).is_char_device():
                raise OSError(f"Kamera aygıtı bulunamadı: {args.device}")
            camera = Camera(args.camera_binary, args.device, (0, 0, WIDTH, HEIGHT), live=True)
            balance = WhiteBalance()
            with LatestCamera(camera) as stream:
                first = True
                while not closing.is_set():
                    frame = stream.read(2 if first else args.max_age)
                    first = False
                    number += 1
                    station.receive(balance.render(frame.preview_samples()), frame.captured_s, number)
        except (OSError, RuntimeError, ValueError) as error:
            station.camera_failed(str(error))
            closing.wait(1)


def demo_loop(station, frames, closing):
    number = 0
    while not closing.is_set():
        sample = station.sample
        if sample == "offline":
            station.camera_failed("Prova kamerası kesildi")
        else:
            number += 1
            station.receive(frames[sample], time.monotonic(), number)
        closing.wait(0.12)
