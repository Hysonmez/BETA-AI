"""Position-based inspection control. Distances are in centimetres."""
from dataclasses import dataclass, fields
import json
import math
from pathlib import Path
from collections import deque
from enum import Enum


class State(str, Enum):
    READY = "READY"
    RUN = "RUN"
    SLOW = "SLOW"
    DEFECT_STOP = "DEFECT_STOP"
    FAULT_STOP = "FAULT_STOP"


@dataclass(frozen=True)
class Settings:
    scan_cm: float
    overlap: float
    margin: float
    max_speed_cm_s: float
    accel_cm_s2: float
    brake_cm_s2: float
    stop_delay_s: float
    max_frame_age_s: float
    watchdog_s: float
    start_frames: int
    threshold: float

    @classmethod
    def load(cls, path: Path) -> "Settings":
        settings = cls(**json.loads(path.read_text()))
        for field in fields(settings):
            value = getattr(settings, field.name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Geçersiz ayar {field.name}")
        if settings.overlap >= 1 or settings.margin > 1 or settings.threshold >= 1:
            raise ValueError("Örtüşme, güvenlik katsayısı veya skor eşiği geçersiz")
        if type(settings.start_frames) is not int or not 2 <= settings.start_frames <= 20:
            raise ValueError("start_frames 2–20 arasında bir tam sayı olmalı")
        return settings


@dataclass(frozen=True)
class Observation:
    captured_s: float
    completed_s: float
    position_cm: float
    current_position_cm: float
    speed_cm_s: float
    score: float


class Controller:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.state = State.READY
        self.reason = None
        self.speed = 0.0
        self.previous = None
        self.last_covered_cm = None
        self.armed = False
        self.gaps: deque[float] = deque(maxlen=20)
        self.fps = 0.0

    @property
    def max_gap(self):
        return self.settings.scan_cm * (1 - self.settings.overlap)

    @property
    def latched(self):
        return self.state in (State.DEFECT_STOP, State.FAULT_STOP)

    def arm(self):
        if self.latched:
            raise RuntimeError("Kilitli duruşta yeniden tarama konumu doğrulanmalı")
        self.armed = True

    def stop(self, reason, *, defect=False):
        if not self.latched:
            self.state = State.DEFECT_STOP if defect else State.FAULT_STOP
            self.reason = reason
        self.speed = 0.0
        self.armed = False
        return self.speed

    def reset(self, *, confirmed: bool, position_cm: float):
        if not self.latched or not confirmed:
            raise ValueError("Kilitli duruş için operatör onayı gerekir")
        if not math.isfinite(position_cm):
            raise ValueError("Encoder konumu geçersiz")
        if self.last_covered_cm is not None and position_cm > self.last_covered_cm:
            raise ValueError("Son doğrulanmış alana dönün ve yeniden tarayın")
        self.__init__(self.settings)

    def watchdog(self, now_s: float):
        if self.armed and self.previous and now_s - self.previous.completed_s > self.settings.watchdog_s:
            return self.stop("islenen_kare_zaman_asimi")
        return self.speed

    def update(self, obs: Observation):
        if self.latched:
            return 0.0
        cfg = self.settings
        numbers = (obs.captured_s, obs.completed_s, obs.position_cm,
                   obs.current_position_cm, obs.speed_cm_s, obs.score)
        if not all(map(math.isfinite, numbers)) or not 0 <= obs.score <= 1 or obs.speed_cm_s < 0:
            return self.stop("gecersiz_gozlem")
        age = obs.completed_s - obs.captured_s
        if not 0 <= age <= cfg.max_frame_age_s:
            return self.stop("bayat_kare")
        if self.previous:
            capture_gap = obs.captured_s - self.previous.captured_s
            completion_gap = obs.completed_s - self.previous.completed_s
            if capture_gap <= 0 or completion_gap <= 0:
                return self.stop("gecersiz_kare_zamani")
            if completion_gap > cfg.watchdog_s:
                return self.stop("islenen_kare_zaman_asimi")
            if obs.position_cm < self.previous.position_cm - 0.02:
                return self.stop("encoder_ters_yon")
            if obs.position_cm - self.previous.position_cm > self.max_gap:
                return self.stop("kapsama_boslugu")
            self.gaps.append(max(capture_gap, completion_gap))
            self.fps = 1 / max(self.gaps)
        else:
            completion_gap = 0.0
        self.previous = obs
        if obs.score >= cfg.threshold:
            return self.stop("kusur", defect=True)

        traveled = obs.current_position_cm - obs.position_cm
        if traveled < -0.02:
            return self.stop("encoder_zaman_eslesmesi")
        stopping = obs.speed_cm_s * cfg.stop_delay_s + obs.speed_cm_s**2 / (2 * cfg.brake_cm_s2)
        remaining = self.max_gap - max(traveled, 0)
        if remaining <= stopping:
            return self.stop("frenleme_payi")
        self.last_covered_cm = obs.position_cm
        if not self.armed or len(self.gaps) < cfg.start_frames - 1:
            return 0.0

        horizon = cfg.stop_delay_s + max(self.gaps)
        brake = cfg.brake_cm_s2
        stopping_limit = 2 * remaining / (horizon + math.sqrt(horizon**2 + 2 * remaining / brake))
        capacity_limit = cfg.margin * self.fps * self.max_gap
        limit = min(cfg.max_speed_cm_s, capacity_limit, stopping_limit)
        self.speed = min(limit, self.speed + cfg.accel_cm_s2 * completion_gap)
        self.state = State.SLOW if limit < cfg.max_speed_cm_s * 0.95 else State.RUN
        return self.speed
