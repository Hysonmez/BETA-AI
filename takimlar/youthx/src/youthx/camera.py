"""Read timestamped Bayer frames with a bounded camera deadline."""
from dataclasses import dataclass
import os
from pathlib import Path
import select
import struct
import subprocess
import time

import numpy as np

WIDTH, HEIGHT = 1920, 1080
SAMPLE_SIZE = 128
SIZE = SAMPLE_SIZE * SAMPLE_SIZE * 2
PREVIEW_WIDTH, PREVIEW_HEIGHT = 320, 180
PREVIEW_SIZE = PREVIEW_WIDTH * PREVIEW_HEIGHT * 3 * 2
HEADER = struct.Struct("<QII")
RGB_LEVELS = (np.clip((np.arange(4096) - 256) / 3840, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


@dataclass(frozen=True)
class Frame:
    captured_s: float
    sequence: int
    raw: bytes
    preview: bytes = b""

    def gray(self):
        if not self.raw:
            raise ValueError("Live preview does not include grayscale samples")
        samples = np.frombuffer(self.raw, dtype="<u2").reshape(SAMPLE_SIZE, SAMPLE_SIZE)
        return np.clip((samples.astype(np.float32) - 256) / 3840, 0, 1)

    def preview_samples(self):
        return np.frombuffer(self.preview, dtype="<u2").reshape(PREVIEW_HEIGHT, PREVIEW_WIDTH, 3)


class Camera:
    def __init__(self, executable: Path, device: str, roi, *, preview=False, live=False):
        self.command = [str(executable.resolve()), device, *map(str, roi)]
        if live or preview:
            self.command.append("--live" if live else "--preview")
        self.raw_size = 0 if live else SIZE
        self.payload_size = self.raw_size + (PREVIEW_SIZE if live or preview else 0)
        self.process = None

    def __enter__(self):
        self.process = subprocess.Popen(self.command, stdout=subprocess.PIPE, bufsize=0)
        return self

    def __exit__(self, *_):
        self.process.terminate()
        try:
            self.process.wait(2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()

    def _read(self, size, deadline):
        fd = self.process.stdout.fileno()
        data = bytearray()
        while len(data) < size:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
                raise TimeoutError("Kamera karesi zamanında alınamadı")
            chunk = os.read(fd, min(256 * 1024, size - len(data)))
            if not chunk:
                raise OSError("Kamera akışı kapandı")
            data.extend(chunk)
        return bytes(data)

    def read(self, timeout):
        deadline = time.monotonic() + timeout
        timestamp_ns, sequence, size = HEADER.unpack(self._read(HEADER.size, deadline))
        if size != self.payload_size or timestamp_ns == 0:
            raise OSError("Kamera kare başlığı geçersiz")
        payload = self._read(size, deadline)
        return Frame(timestamp_ns / 1e9, sequence, payload[:self.raw_size], payload[self.raw_size:])


class LatestCamera:
    """Drain the V4L2 pipe independently and keep only the newest complete frame."""

    def __init__(self, camera):
        from threading import Condition, Event, Thread

        self.camera = camera
        self.condition = Condition()
        self.closing = Event()
        self.thread = Thread(target=self._collect, daemon=True)
        self.frame = None
        self.error = None
        self.received = 0
        self.delivered = 0

    def __enter__(self):
        self.camera.__enter__()
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.closing.set()
        self.thread.join(1.2)
        self.camera.__exit__(*exc)

    def _collect(self):
        try:
            while not self.closing.is_set():
                frame = self.camera.read(1)
                with self.condition:
                    self.frame = frame
                    self.received += 1
                    self.condition.notify()
        except (OSError, TimeoutError) as error:
            with self.condition:
                self.error = error
                self.condition.notify()

    def read(self, timeout):
        with self.condition:
            ready = self.condition.wait_for(
                lambda: self.error is not None or self.received > self.delivered,
                timeout,
            )
            if self.error is not None:
                raise self.error
            if not ready:
                raise TimeoutError("Yeni kamera karesi yok")
            self.delivered = self.received
            return self.frame
