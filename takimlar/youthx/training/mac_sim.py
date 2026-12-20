"""Mac development bench for the YouthX inspection and motion controller."""
from __future__ import annotations

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from ipaddress import IPv4Address, IPv4Network
import json
from pathlib import Path
import secrets
import sys
from threading import Lock
import time
import webbrowser

from PIL import Image

from inspection_demo import fixtures
from youthx.control import Controller, Observation, Settings, State
from youthx.references import ReferenceModel, region_bounds

TEAM = Path(__file__).resolve().parents[1]
SCENARIOS = {
    "fabric": (), "oil": ("oil",), "scratch": ("scratch",), "hole": ("hole",),
    "discoloration": ("discoloration",), "background": ("background",),
    "mixed": ("oil", "scratch", "hole", "discoloration"),
}
STEP = 1 / 120


def inspection_samples(settings):
    reference = ReferenceModel(fixtures(100, 4))
    samples = {}
    for photo in fixtures(1000, 1):
        scene = reference.target(photo.pixels)
        defects, _ = reference.inspect(photo.pixels, settings.threshold) if scene == "fabric" else ([], None)
        image = BytesIO()
        Image.fromarray(photo.pixels).save(image, format="PNG")
        samples[photo.label] = (
            {"image": photo.label, "surface": scene, "boxes": [
                {"box": region_bounds(defect.region), "label": defect.label, "kind": defect.kind}
                for defect in defects
            ]},
            image.getvalue(),
        )
    return samples


class Bench:
    def __init__(self, settings, samples):
        self.settings = settings
        self.samples = samples
        self.load("mixed")

    def load(self, scenario):
        if scenario not in SCENARIOS:
            raise ValueError("Geçersiz senaryo")
        self.control = Controller(self.settings)
        self.scenario = scenario
        self.marks = [(12 + i * 10, kind) for i, kind in enumerate(SCENARIOS[scenario])]
        self.fps = 28
        self.latency = 0.025
        self.position = self.speed = self.offset = 0.0
        self.time = self.next_capture = self.remainder = 0.0
        self.brake_at = 0.0
        self.camera_online = True
        self.frames = 0
        self.pending = deque()
        self.image = self.samples["fabric"][0]
        self.events = deque(maxlen=10)
        self.log("Senaryo yüklendi")

    @property
    def encoder(self):
        return self.position + self.offset

    def log(self, message):
        self.events.appendleft({"time": round(self.time, 2), "message": message})

    def command(self, name, value=None):
        control = self.control
        if name == "load":
            self.load(value)
        elif name == "start":
            if control.armed or self.speed > 0:
                raise ValueError("Düzenek zaten çalışıyor veya frenliyor")
            if not self.camera_online:
                raise ValueError("Önce kamerayı yeniden bağlayın")
            control.arm()
            self.frames = 0
            self.pending.clear()
            self.next_capture = self.armed_at = self.time
            self.log("Tarama başlatıldı")
        elif name == "estop":
            self.stop("acil_durus")
        elif name == "fps":
            if type(value) is not int or not 4 <= value <= 30:
                raise ValueError("FPS 4–30 arasında olmalı")
            self.fps = value
        elif name == "camera":
            self.camera_online = not self.camera_online
            self.pending.clear()
            self.next_capture = self.time
            self.log("Kamera bağlı" if self.camera_online else "Kamera akışı kesildi")
        elif name == "gap":
            if not control.armed:
                raise ValueError("Encoder sıçraması için önce taramayı başlatın")
            self.offset += self.control.max_gap + 0.5
            self.log("Encoder sıçraması uygulandı")
        elif name == "latency":
            self.latency = 0.24 if self.latency < self.settings.max_frame_age_s else 0.025
            self.log(f"Kare gecikmesi {self.latency * 1000:.0f} ms")
        elif name in ("rewind", "repair", "reset"):
            if not control.latched or self.speed > 0:
                raise ValueError("Duruş kilidini ve motorun durmasını bekleyin")
            if name == "rewind":
                covered = control.last_covered_cm
                self.position = max(0, covered - self.control.max_gap) if covered is not None else 0
                self.offset = 0.0
                self.log("Kumaş son doğrulanmış alanın gerisine alındı")
            elif name == "repair":
                # Only remove the first pending sample. Other marks stay on the simulated roll.
                for marker in self.marks:
                    if abs(marker[0] - self.position) <= 2 * self.settings.scan_cm + self.control.max_gap:
                        self.marks.remove(marker)
                        self.log("Kamera bölgesindeki numune temiz kumaşla değiştirildi")
                        break
                else:
                    raise ValueError("Kamera bölgesinde değiştirilecek numune yok")
            else:
                control.reset(confirmed=True, position_cm=self.encoder)
                self.log("Yeniden tarama onaylandı")
        else:
            raise ValueError("Geçersiz işlem")

    def stop(self, reason):
        if not self.control.latched:
            self.control.stop(reason)
            self.brake_at = self.time + self.settings.stop_delay_s
            self.log(reason)

    def step(self):
        self.time += STEP
        control = self.control
        if not control.latched or self.time >= self.brake_at:
            self.speed += max(-self.settings.brake_cm_s2 * STEP,
                              min(self.settings.accel_cm_s2 * STEP, control.speed - self.speed))
        self.position += self.speed * STEP
        if not control.armed:
            return

        previous = control.state
        if self.camera_online and self.time >= self.next_capture:
            image = self.scene_at_camera()
            self.pending.append((self.time, self.time + self.latency, self.encoder, image))
            self.next_capture += 1 / self.fps
        if self.pending and self.pending[0][1] <= self.time:
            captured, _, position, image = self.pending.popleft()
            self.frames += 1
            self.image = image
            if image["surface"] != "fabric":
                self.stop("hedef_kumas_yok")
                return
            score = float(bool(image["boxes"]))
            control.update(Observation(captured, self.time, position, self.encoder, self.speed, score))
        if control.previous is None and self.time - self.armed_at > self.settings.watchdog_s:
            self.stop("islenen_kare_zaman_asimi")
            return
        control.watchdog(self.time)
        if control.state != previous:
            self.log(control.reason or control.state.value)
            if control.latched:
                self.brake_at = self.time + self.settings.stop_delay_s

    def scene_at_camera(self):
        for position, kind in self.marks:
            if abs(position - self.position) <= self.settings.scan_cm / 2:
                return self.samples[kind][0]
        return self.samples["fabric"][0]

    def advance(self, elapsed):
        self.remainder += elapsed
        steps = int(self.remainder / STEP + 1e-9)
        self.remainder -= steps * STEP
        for _ in range(steps):
            self.step()

    def snapshot(self):
        control = self.control
        return {
            "scenario": self.scenario, "time": round(self.time, 2),
            "state": control.state.value, "reason": control.reason, "armed": control.armed,
            "latched": control.latched, "moving": self.speed > 0,
            "command": round(control.speed, 2), "speed": round(self.speed, 2),
            "position": round(self.position, 2), "encoder": round(self.encoder, 2),
            "covered": None if control.last_covered_cm is None else round(control.last_covered_cm, 2),
            "fps": round(control.fps, 1), "fps_setting": self.fps, "camera": self.camera_online,
            "latency_ms": round(self.latency * 1000), "frames": self.frames,
            "scan_cm": self.settings.scan_cm, "max_gap": self.control.max_gap,
            "view": self.image, "marks": self.marks, "events": list(self.events),
        }


def self_check(settings, samples):
    checks = []

    def record(name, passed):
        checks.append({"name": name, "passed": bool(passed)})

    def run(scenario):
        bench = Bench(settings, samples)
        bench.load(scenario)
        bench.command("start")
        bench.advance(3)
        return bench

    clean = run("fabric")
    record("Temiz kumaşta kesintisiz tarama", clean.control.armed and clean.position > 15)
    fast = clean.control.speed
    for rate in range(26, 3, -2):
        clean.command("fps", rate)
        clean.advance(1)
    record("Düşük FPS'de hareketi yavaşlat", clean.control.state == State.SLOW and 0 < clean.control.speed < fast)

    for kind, name in (("oil", "Yağ lekesi"), ("scratch", "Küçük kesik"),
                       ("hole", "Büyük yırtık"), ("discoloration", "Sprey boya")):
        bench = run(kind)
        record(name, bench.control.state == State.DEFECT_STOP and
               len(bench.image["boxes"]) == 1 and bench.image["boxes"][0]["kind"] == kind
               and bench.speed == 0)

    missing = run("background")
    record("Kumaş yokken taramayı durdur", missing.control.reason == "hedef_kumas_yok")

    for fault, reason, name in (
        ("camera", "islenen_kare_zaman_asimi", "Kamera kesintisi"),
        ("gap", "kapsama_boslugu", "Encoder kapsama boşluğu"),
        ("latency", "bayat_kare", "Bayat kare"),
        ("estop", "acil_durus", "Acil duruş"),
    ):
        bench = run("fabric")
        bench.command(fault)
        bench.advance(1)
        record(name, bench.control.reason == reason and bench.speed == 0)

    recovery = run("oil")
    refused = False
    try:
        recovery.command("reset")
    except ValueError:
        refused = True
    recovery.command("rewind")
    recovery.command("repair")
    recovery.command("reset")
    recovery.command("start")
    recovery.advance(2)
    record("Geri almadan kilit açılmaz, yeniden tarama çalışır",
           refused and recovery.control.armed and recovery.position > 12)
    return checks


def serve(settings, samples, port, open_browser, phone_ip):
    host = str(phone_ip) if phone_ip else "127.0.0.1"
    prefix = "/" + secrets.token_urlsafe(18) if phone_ip else ""
    bench = Bench(settings, samples)
    guard = Lock()
    last_request = time.monotonic()
    page = (TEAM / "training" / "simulator" / "index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, mime, data):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def local_path(self):
            if self.headers.get("Host") != f"{host}:{self.server.server_port}":
                return None
            if self.path.startswith(prefix + "/"):
                return self.path[len(prefix):]
            return None

        def do_GET(self):
            path = self.local_path()
            if path == "/":
                self.reply(200, "text/html; charset=utf-8", page)
            elif path and path.startswith("/image/") and path[7:] in samples:
                self.reply(200, "image/png", samples[path[7:]][1])
            else:
                self.send_error(404)

        def do_POST(self):
            nonlocal last_request
            if self.local_path() != "/api":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 1024 or self.headers.get_content_type() != "application/json":
                    raise ValueError("Geçersiz istek")
                request = json.loads(self.rfile.read(size))
                if not isinstance(request, dict):
                    raise ValueError("Geçersiz istek")
                with guard:
                    now = time.monotonic()
                    bench.advance(min(now - last_request, 0.2))
                    last_request = now
                    command = request.get("command")
                    error = None
                    checks = None
                    try:
                        if command == "checks":
                            checks = self_check(settings, samples)
                        elif command is not None:
                            bench.command(command, request.get("value"))
                    except (ValueError, RuntimeError) as exc:
                        error = str(exc)
                    data = {"state": bench.snapshot(), "error": error, "checks": checks}
                self.reply(200, "application/json; charset=utf-8", json.dumps(data).encode())
            except (ValueError, UnicodeError):
                self.send_error(400)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer((host, port), Handler) as server:
        url = f"http://{host}:{server.server_port}{prefix}/"
        print(f"YouthX simülasyonu: {url}\nKapatmak için Ctrl+C.", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18788, help="0 boş bir port seçer")
    parser.add_argument("--phone", type=IPv4Address, metavar="MAC_LAN_IP",
                        help="Aynı Wi-Fi ağındaki telefona geçici erişim aç")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    private_networks = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
    if args.phone and not any(args.phone in IPv4Network(network) for network in private_networks):
        parser.error("--phone için Mac'in özel Wi-Fi IPv4 adresini kullanın")
    settings = Settings.load(TEAM / "config" / "simulation.json")
    samples = inspection_samples(settings)
    if args.check:
        checks = self_check(settings, samples)
        for result in checks:
            print(f"{'PASS' if result['passed'] else 'FAIL'}  {result['name']}")
        return int(not all(result["passed"] for result in checks))
    serve(settings, samples, args.port, not args.no_browser, args.phone)
    return 0


if __name__ == "__main__":
    sys.exit(main())
