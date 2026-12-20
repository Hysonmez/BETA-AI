"""USB serial adapter for the reference encoder and stepper controller."""
from collections import deque
from dataclasses import dataclass
import math
import os
from pathlib import Path
import select
import termios
from threading import Condition, Event, Thread
import time
import tty


@dataclass(frozen=True)
class Sample:
    timestamp_s: float
    ticks: int
    estop: bool


class SerialDrive:
    def __init__(self, port: Path, ticks_per_cm, steps_per_cm, lease_s):
        quantities = (ticks_per_cm, steps_per_cm, lease_s)
        if not all(math.isfinite(value) and value > 0 for value in quantities) or lease_s > 0.18:
            raise ValueError("Motor kalibrasyonu veya komut zaman aşımı geçersiz")
        self.port, self.ticks_per_cm, self.steps_per_cm = port, ticks_per_cm, steps_per_cm
        self.lease_s = lease_s
        self.fd = None
        self.condition = Condition()
        self.closed = Event()
        self.thread = Thread(target=self._exchange_loop, daemon=True)
        self.samples = deque(maxlen=32)
        self.rx = bytearray()
        self.steps = 0
        self.lease_until = 0.0
        self.error = None

    def __enter__(self):
        self.fd = os.open(self.port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            tty.setraw(self.fd)
            attrs = termios.tcgetattr(self.fd)
            attrs[4] = attrs[5] = termios.B115200
            termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
            # Some USB-UART boards reset into the bootloader when the port opens.
            time.sleep(2)
            termios.tcflush(self.fd, termios.TCIOFLUSH)
            self.thread.start()
            with self.condition:
                if not self.condition.wait_for(lambda: self.samples or self.error, 1):
                    raise TimeoutError("Motor denetleyicisi yanıt vermedi")
                self._check()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        self.closed.set()
        if self.thread.ident is not None:
            self.thread.join(0.3)
        if self.fd is not None:
            try:
                os.write(self.fd, b"V 0\n")
            except OSError:
                pass  # The firmware independently expires the last command.
            os.close(self.fd)
            self.fd = None

    def _check(self):
        if self.error:
            raise OSError("Motor/encoder bağlantısı koptu") from self.error

    def set_speed(self, speed_cm_s):
        command = round(speed_cm_s * self.steps_per_cm)
        if not 0 <= command <= 4000:
            raise ValueError("Motor komutu denetleyicinin uygulama aralığı dışında")
        with self.condition:
            if command:
                self._check()
                if self.samples[-1].estop:
                    raise OSError("Acil duruş devrede")
            self.steps = command
            self.lease_until = time.monotonic() + self.lease_s

    def position_cm(self):
        with self.condition:
            self._check()
            if not self.samples or self.samples[-1].estop:
                raise OSError("Encoder hazır değil veya acil duruş devrede")
            return self.samples[-1].ticks / self.ticks_per_cm

    def observation(self, captured_s, max_delay):
        deadline = time.monotonic() + max_delay
        with self.condition:
            ready = self.condition.wait_for(
                lambda: self.error is not None or
                (self.samples and self.samples[-1].timestamp_s >= captured_s),
                max(0, deadline - time.monotonic()),
            )
            self._check()
            if not ready or len(self.samples) < 2 or self.samples[-1].estop:
                raise OSError("Encoder hazır değil veya acil duruş devrede")
            samples = tuple(self.samples)
        if captured_s < samples[0].timestamp_s or time.monotonic() - samples[-1].timestamp_s > max_delay:
            raise OSError("Kare ile encoder zamanları eşleştirilemedi")
        left, right = next((a, b) for a, b in zip(samples, samples[1:]) if a.timestamp_s <= captured_s <= b.timestamp_s)
        fraction = (captured_s - left.timestamp_s) / (right.timestamp_s - left.timestamp_s)
        capture_ticks = left.ticks + fraction * (right.ticks - left.ticks)
        newest = samples[-1]
        older = samples[max(0, len(samples) - 4)]
        speed = max(0, (newest.ticks - older.ticks) / self.ticks_per_cm /
                    (newest.timestamp_s - older.timestamp_s))
        return capture_ticks / self.ticks_per_cm, newest.ticks / self.ticks_per_cm, speed

    def _receive(self, deadline):
        while b"\n" not in self.rx:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.fd], [], [], remaining)[0]:
                raise TimeoutError("Motor yanıtı zaman aşımına uğradı")
            data = os.read(self.fd, 128)
            if not data or len(self.rx) > 128:
                raise OSError("Motor yanıtı geçersiz")
            self.rx.extend(data)
        line, _, rest = self.rx.partition(b"\n")
        self.rx = bytearray(rest)
        kind, ticks, estop = line.split()
        if kind != b"S" or estop not in (b"0", b"1"):
            raise ValueError("Motor protokolü uyumsuz")
        return int(ticks), estop == b"1"

    def _exchange_loop(self):
        try:
            while not self.closed.is_set():
                sent_s = time.monotonic()
                with self.condition:
                    steps = self.steps if sent_s < self.lease_until else 0
                request = f"V {steps}\n".encode()
                if os.write(self.fd, request) != len(request):
                    raise OSError("Motor komutu eksik yazıldı")
                ticks, estop = self._receive(sent_s + 0.12)
                received_s = time.monotonic()
                with self.condition:
                    self.samples.append(Sample((sent_s + received_s) / 2, ticks, estop))
                    self.condition.notify_all()
                self.closed.wait(0.02)
        except (OSError, TimeoutError, ValueError) as error:
            with self.condition:
                self.error = error
                self.condition.notify_all()
