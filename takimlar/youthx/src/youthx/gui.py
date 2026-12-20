"""Live YouthX camera and model preview on the Gemstone desktop."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import dataclass
import os
from pathlib import Path
from queue import SimpleQueue
import sys
from threading import Event, Thread
import time

import gi
import numpy as np

from youthx.camera import Camera, HEIGHT, LatestCamera, PREVIEW_HEIGHT, PREVIEW_WIDTH, SAMPLE_SIZE, WIDTH
from youthx.control import Settings
from youthx.inspection import Region, WhiteBalance
from youthx.model import Detector
from youthx.references import (
    LABELS, MIN_EXAMPLES, SCENE_LABELS, Defect, Photo, ReferenceModel, load_photos,
    region_bounds, save_photo,
)

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
gi.require_version("GdkPixbuf", "2.0")
from gi.repository import Gdk, GdkPixbuf, GLib, Gtk

TEAM = Path(__file__).resolve().parents[2]
DEFAULT_DEVICE = "/dev/video-imx477-cam0"
DISPLAY_WIDTH, DISPLAY_HEIGHT = 640, 360
DEFECT_COLORS = {
    "oil": (230, 128, 40),
    "discoloration": (203, 84, 171),
    "scratch": (77, 151, 246),
    "hole": (232, 64, 59),
    "texture": (33, 168, 123),
    "foreign_object": (158, 103, 213),
    "line": (77, 151, 246),
    "stain": (203, 84, 171),
}
MARK_COLOR = (232, 64, 59)


@dataclass(frozen=True)
class Result:
    sequence: int
    count: int
    score: float | None
    target: str
    defects: list[Defect]
    pixels: np.ndarray
    fps: float
    latency_ms: float


def outline(pixels, region, color):
    top, bottom = max(0, region.top - 2), min(PREVIEW_HEIGHT, region.bottom + 2)
    left, right = max(0, region.left - 2), min(PREVIEW_WIDTH, region.right + 2)
    pixels[top:top + 2, left:right] = color
    pixels[bottom - 2:bottom, left:right] = color
    pixels[top:bottom, left:left + 2] = color
    pixels[top:bottom, right - 2:right] = color


class Preview:
    def __init__(self, args, detector, threshold, references):
        self.args = args
        self.detector = detector
        self.threshold = threshold
        self.references = references
        self.latest = None
        self.last_saved = None
        self.selection = None
        self.manual_box = None
        self.drag_origin = None
        self.stop_event = Event()
        self.pending = deque(maxlen=1)
        self.errors = SimpleQueue()
        self.worker = None
        self.closing = False
        self.exit_code = 0

        self.window = Gtk.Window(title="YouthX · Kumaş Denetimi")
        self.window.set_default_size(740, 590)
        self.window.set_border_width(16)
        self.window.connect("delete-event", self._close)

        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        self.window.add(content)
        toolbar = Gtk.Box(spacing=8)
        content.pack_start(toolbar, False, False, 0)
        self.start_button = Gtk.Button(label="Başlat")
        self.stop_button = Gtk.Button(label="Durdur")
        self.start_button.connect("clicked", self.start)
        self.stop_button.connect("clicked", self.stop)
        toolbar.pack_start(self.start_button, False, False, 0)
        toolbar.pack_start(self.stop_button, False, False, 0)
        source = Gtk.Label(label=f"IMX477 · {detector.provider} · Gözlem modu")
        toolbar.pack_end(source, False, False, 0)

        self.picture = Gtk.Image()
        self.picture.set_size_request(DISPLAY_WIDTH, DISPLAY_HEIGHT)
        self.scene = Gtk.EventBox()
        self.scene.add(self.picture)
        self.scene.add_events(Gdk.EventMask.BUTTON_PRESS_MASK | Gdk.EventMask.BUTTON_RELEASE_MASK)
        self.scene.connect("button-press-event", self._press)
        self.scene.connect("button-release-event", self._release)
        surface = Gtk.Frame()
        surface.add(self.scene)
        content.pack_start(surface, True, True, 0)

        self.decision = Gtk.Label(label="Kamera bekleniyor", xalign=0)
        self.decision.get_style_context().add_class("title")
        self.decision.set_line_wrap(True)
        self.metrics = Gtk.Label(xalign=0)
        self.metrics.set_selectable(True)
        content.pack_start(self.decision, False, False, 0)
        content.pack_start(self.metrics, False, False, 0)

        capture = Gtk.Box(spacing=8)
        self.sample_group = Gtk.Entry()
        self.sample_group.set_placeholder_text("Makara / parça kimliği")
        self.sample_group.set_width_chars(19)
        self.sample_group.set_max_length(80)
        self.sample_label = Gtk.ComboBoxText()
        for key, text in LABELS.items():
            self.sample_label.append(key, text)
        self.sample_label.set_active_id("fabric")
        self.sample_label.connect("changed", self._capture_help)
        self.save_button = Gtk.Button(label="Etiketli fotoğraf kaydet")
        self.save_button.set_sensitive(False)
        self.save_button.connect("clicked", self._save)
        capture.pack_start(self.sample_group, True, True, 0)
        capture.pack_start(self.sample_label, True, True, 0)
        capture.pack_start(self.save_button, False, False, 0)
        content.pack_start(capture, False, False, 0)
        self.capture_status = Gtk.Label(xalign=0)
        self.capture_status.set_line_wrap(True)
        content.pack_start(self.capture_status, False, False, 0)
        self._capture_help()
        self.window.show_all()
        GLib.timeout_add(33, self._refresh)
        self.start()

    def start(self, *_):
        if self.worker and self.worker.is_alive():
            return
        self.pending.clear()
        self.latest = self.selection = self.manual_box = None
        self.picture.clear()
        self.stop_event.clear()
        self.start_button.set_sensitive(False)
        self.stop_button.set_sensitive(True)
        self.decision.set_text("Kameraya bağlanılıyor…")
        self.metrics.set_text("")
        self.worker = Thread(target=self._read_camera, name="youthx-preview")
        self.worker.start()

    def stop(self, *_):
        self.stop_event.set()
        self.stop_button.set_sensitive(False)
        self.save_button.set_sensitive(False)

    def _close(self, *_):
        self.closing = True
        self.stop()
        self.window.hide()
        return True

    def _read_camera(self):
        timings = deque(maxlen=30)
        balance = WhiteBalance()
        try:
            device = Path(self.args.device)
            if not device.is_char_device():
                raise OSError(f"Kamera aygıtı bulunamadı: {device}")
            camera = Camera(self.args.camera_binary, self.args.device, (0, 0, WIDTH, HEIGHT), preview=True)
            with LatestCamera(camera) as stream:
                count = 0
                while not self.stop_event.is_set():
                    frame = stream.read(2 if not count else 1)
                    if self.stop_event.is_set():
                        break
                    pixels = balance.render(frame.preview_samples())
                    references = self.references
                    target = references.target(pixels)
                    defects, score = [], None
                    if target in ("setup", "fabric"):
                        defects, (left, right) = references.inspect(pixels, self.threshold)
                        first = left * SAMPLE_SIZE // PREVIEW_WIDTH
                        last = right * SAMPLE_SIZE // PREVIEW_WIDTH
                        score, _ = self.detector.detect(frame.gray()[:, first:last])
                    now = time.monotonic()
                    count += 1
                    timings.append(now)
                    fps = (len(timings) - 1) / (now - timings[0]) if len(timings) > 1 else 0.0
                    self.pending.append(Result(
                        frame.sequence, count, score, target, defects, pixels, fps,
                        (now - frame.captured_s) * 1000,
                    ))
                    if self.args.check_frames and count >= self.args.check_frames:
                        break
        except (OSError, RuntimeError, ValueError) as error:
            self.errors.put(str(error))

    def _event_position(self, event):
        area = self.scene.get_allocation()
        x = (event.x - (area.width - DISPLAY_WIDTH) / 2) * PREVIEW_WIDTH / DISPLAY_WIDTH
        y = (event.y - (area.height - DISPLAY_HEIGHT) / 2) * PREVIEW_HEIGHT / DISPLAY_HEIGHT
        return round(np.clip(x, 0, PREVIEW_WIDTH - 1)), round(np.clip(y, 0, PREVIEW_HEIGHT - 1))

    def _press(self, _, event):
        if event.button == 1:
            self.drag_origin = self._event_position(event)

    def _release(self, _, event):
        if event.button != 1 or self.drag_origin is None:
            return
        x, y = self._event_position(event)
        start_x, start_y = self.drag_origin
        self.drag_origin = None
        self.selection = (x, y)
        self.manual_box = None
        if abs(x - start_x) >= 5 and abs(y - start_y) >= 5:
            left, right = sorted((x, start_x))
            top, bottom = sorted((y, start_y))
            self.manual_box = Region(left, top, right + 1, bottom + 1, 0)

    def _selected_region(self, result):
        if self.manual_box is not None:
            return self.manual_box
        if self.selection is None:
            return result.defects[0].region if len(result.defects) == 1 else None
        x, y = self.selection
        regions = (item.region for item in result.defects)
        return next((region for region in regions
                     if region.left <= x < region.right and region.top <= y < region.bottom), None)

    def _capture_help(self, *_):
        label = self.sample_label.get_active_id()
        if label in SCENE_LABELS:
            message = (f"Kumaş {self.references.count('fabric')}/{MIN_EXAMPLES} · "
                       f"Kumaş dışı {self.references.count('background')}/{MIN_EXAMPLES} referans")
        else:
            message = (f"{LABELS[label]} · {self.references.count(label)}/{MIN_EXAMPLES} referans. "
                       "Bir kutuya tıklayın veya kusurun çevresine kutu çizin.")
        self.capture_status.set_text(message)

    def _save(self, *_):
        if self.latest is None or self.stop_event.is_set():
            return
        if self.last_saved is self.latest:
            self.capture_status.set_text("Yeni bir kamera karesi bekleyin.")
            return
        label = self.sample_label.get_active_id()
        region = self._selected_region(self.latest) if label not in SCENE_LABELS else None
        try:
            photo = Photo(self.latest.pixels, label, self.sample_group.get_text().strip(),
                          region_bounds(region) if region else None)
            updated = self.references.learned(photo)
            save_photo(self.args.sample_dir, photo, sequence=self.latest.sequence)
            self.references = updated
        except (OSError, ValueError) as error:
            self.capture_status.set_text(str(error))
            return
        self.selection = self.manual_box = None
        self.last_saved = self.latest
        self._capture_help()

    def _render(self, result):
        pixels = result.pixels.copy()
        selected = self._selected_region(result) if self.sample_label.get_active_id() not in SCENE_LABELS else None
        for defect in result.defects:
            outline(pixels, defect.region, DEFECT_COLORS.get(defect.kind, MARK_COLOR))
        if selected is not None:
            outline(pixels, selected, (255, 204, 65))
        pixbuf = GdkPixbuf.Pixbuf.new_from_bytes(
            GLib.Bytes.new(pixels.tobytes()), GdkPixbuf.Colorspace.RGB, False, 8,
            PREVIEW_WIDTH, PREVIEW_HEIGHT, PREVIEW_WIDTH * 3,
        )
        self.picture.set_from_pixbuf(pixbuf.scale_simple(DISPLAY_WIDTH, DISPLAY_HEIGHT, GdkPixbuf.InterpType.BILINEAR))
        surface = {
            "setup": "Hedef kumaş kalibrasyonu bekleniyor",
            "fabric": "Hedef kumaş",
            "foreign": "Yabancı yüzey",
            "unknown": "Yüzey doğrulanamadı",
        }[result.target]
        if result.defects:
            counts = Counter((item.kind, item.label) for item in result.defects)
            labels = []
            for (kind, label), quantity in counts.items():
                red, green, blue = DEFECT_COLORS.get(kind, MARK_COLOR)
                color = f"#{red:02x}{green:02x}{blue:02x}"
                labels.append(f'<span foreground="{color}">■</span> {quantity} {GLib.markup_escape_text(label)}')
            summary = "  ".join(labels)
            surface = f"{surface} · {summary}"
        elif result.target == "fabric":
            surface = f"{surface} · Görünür kusur adayı yok"
        self.decision.set_markup(surface)
        score = f"Model skoru {result.score:.3f}     " if result.score is not None else ""
        self.metrics.set_text(f"{score}{result.fps:.1f} FPS     {result.latency_ms:.1f} ms     Kare {result.sequence}")

    def _refresh(self):
        alive = self.worker is not None and self.worker.is_alive()
        if self.closing and not alive:
            self.window.destroy()
            Gtk.main_quit()
            return False

        if self.pending:
            result = self.pending.popleft()
            self.latest = result
            self.save_button.set_sensitive(alive and not self.stop_event.is_set())
            self._render(result)
            if self.args.check_frames and result.count >= self.args.check_frames:
                print(
                    f"Rendered {result.count} live V4L2 frames "
                    f"({result.fps:.1f} FPS, sequence {result.sequence}, {result.target}, {len(result.defects)} regions)",
                    flush=True,
                )
                self._close()
        if not alive:
            self.stop_button.set_sensitive(False)
            self.start_button.set_sensitive(True)
            self.save_button.set_sensitive(False)
            if not self.errors.empty():
                self.picture.clear()
                self.decision.set_text("Kamera açılamadı")
                self.metrics.set_text(self.errors.get())
                if self.args.check_frames:
                    print(self.metrics.get_text(), file=sys.stderr)
                    self.exit_code = 1
                    self._close()
            elif self.stop_event.is_set() and not self.closing:
                self.picture.clear()
                self.decision.set_text("Kamera durduruldu")
                self.metrics.set_text("")
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--camera-binary", type=Path, default=TEAM / "build" / "camera")
    parser.add_argument("--config", type=Path, default=TEAM / "config" / "simulation.json")
    parser.add_argument("--backend", choices=("numpy", "onnx", "tidl"), default="numpy")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--artifacts", type=Path, default=TEAM / "model" / "tidl")
    parser.add_argument("--sample-dir", type=Path, default=TEAM / "runs" / "inspection-photos")
    parser.add_argument("--check-frames", type=int, help="Exit after rendering this many live frames")
    args = parser.parse_args()
    if args.check_frames is not None and args.check_frames < 1:
        parser.error("--check-frames must be positive")
    if not Gtk.init_check()[0]:
        parser.error(f"Could not open the Gemstone desktop display ({os.environ.get('DISPLAY', 'unset')})")
    model = args.model or TEAM / "model" / ("baseline.npz" if args.backend == "numpy" else "baseline.onnx")
    try:
        detector = Detector(model, args.backend, args.artifacts)
        threshold = Settings.load(args.config).threshold
        references = ReferenceModel(load_photos(args.sample_dir))
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    preview = Preview(args, detector, threshold, references)
    Gtk.main()
    return preview.exit_code


if __name__ == "__main__":
    sys.exit(main())
