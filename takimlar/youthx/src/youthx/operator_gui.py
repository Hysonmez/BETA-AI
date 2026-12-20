"""Native GTK operator panel for Gemstone O1."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
from threading import Event, Thread
import time

import gi

from youthx.camera import PREVIEW_HEIGHT, PREVIEW_WIDTH
from youthx.control import Settings
from youthx.gui import DEFECT_COLORS, MARK_COLOR, outline
from youthx.inspection import Region
from youthx.operator import (
    CLEAN_FRAMES, FULL_VIEW, TEAM, Station, camera_loop, crop_references, demo_loop, inspection_roi,
)
from youthx.references import ReferenceModel, load_photos

gi.require_version("Gtk", "3.0")
from gi.repository import Gdk, GdkPixbuf, GLib, Gtk, Pango

THEME = """
window.console {
  color: #211f19;
  background-color: #c7c3b0;
}
.console label { color: #f1ead5; }
.console .metal { border: 1px solid #392f20; border-radius: 12px; padding: 12px;
  background-color: #39372e;
  box-shadow: inset 0 1px #878073, inset 0 -2px #24231d, 0 2px 4px #443d32; }
.console .heading { color: #28261f; font-size: 30px; font-weight: 900; text-shadow: 0 1px #f8edcd; }
.console .brand { color: #484133; font-size: 12px; font-weight: 800; }
.console .recess { background-color: #151914; border: 4px solid #23231d; border-radius: 7px;
  box-shadow: inset 0 2px 3px #10100e, 0 1px #7a7465; }
.console .engraving { color: #d9cfb3; font-size: 11px; font-weight: bold; }
.console .scope { padding: 9px; border: 1px solid #181913; border-radius: 9px;
  background-image: linear-gradient(160deg, #2b2b21, #171913 75%); box-shadow: inset 0 2px 5px #0a0b08; }
.console .headline { color: #f7d18a; font-family: monospace; font-size: 28px; font-weight: bold; }
.console .headline.stop { color: #ffab90; }
.console .headline.ready, .console .headline.run { color: #c5eea8; }
.console .lamp { border-radius: 30px; border: 5px solid #4a4134;
  background-image: radial-gradient(circle at 33% 26%, #fff0ba, #edb24e 37%, #963f09 100%);
  box-shadow: 0 0 0 1px #827a6d, 0 0 11px #d18341; }
.console .lamp.stop { background-image: radial-gradient(circle at 33% 26%, #ffdbc1, #f35d38 37%, #8e2710 100%);
  box-shadow: 0 0 0 1px #827a6d, 0 0 14px #eb5032; }
.console .lamp.ready, .console .lamp.run {
  background-image: radial-gradient(circle at 33% 26%, #e9ffd0, #9bcf64 40%, #386032 100%);
  box-shadow: 0 0 0 1px #827a6d, 0 0 11px #85c15e; }
.console button { color: #fff4dc; border: 1px solid #26231b; border-radius: 6px; padding: 5px 9px;
  background-image: linear-gradient(#777263, #3a382f); box-shadow: inset 0 1px #a29b87, inset 0 -2px #28261d, 0 2px 2px #232117; }
.console button:hover { background-image: linear-gradient(#8b8471, #494438); }
.console button:active, .console button:checked { background-image: linear-gradient(#24251f, #474439); box-shadow: inset 0 2px 3px #191912; }
.console button.go { background-image: linear-gradient(#5e8054, #2d4b31); box-shadow: inset 0 1px #8f9f78, 0 2px 2px #232117; }
.console button.halt { background-image: linear-gradient(#ab634e, #622d20); box-shadow: inset 0 1px #c58c79, 0 2px 2px #232117; }
.console button:disabled { opacity: 0.48; }
.console .telemetry { font-family: monospace; font-size: 13px; color: #d7ebbd; padding: 6px; }
.console .message { color: #ffc1a8; font-size: 12px; }
.console .subtle { color: #ddd1b5; font-size: 12px; }
"""
SURFACES = {"fabric": "Hedef kumaş", "foreign": "Kumaş yok / yabancı yüzey",
            "unknown": "Yüzey belirsiz", "setup": "Referans gerekiyor"}
HEADLINES = {"wait": "BEKLE", "ready": "HAZIR", "run": "DENETİMDE", "stop": "DURDUR"}
DEMO_LABELS = {
    "fabric": "Temiz kumaş", "oil": "Yağ lekesi", "scratch": "Küçük kesik",
    "hole": "Büyük yırtık", "discoloration": "Sprey boya", "background": "Kumaş yok",
    "offline": "Kamera kesintisi",
}


def styled(widget, name):
    widget.get_style_context().add_class(name)
    return widget


def text(message="", style=None):
    label = Gtk.Label(label=message, xalign=0)
    if style:
        styled(label, style)
    return label


def vertical(spacing=8):
    return Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=spacing)


def update_text(label, value):
    if label.get_text() != value:
        label.set_text(value)


class Panel:
    def __init__(self, args, station, worker, closing, *, window=None):
        self.args, self.station, self.worker, self.closing = args, station, worker, closing
        self.generic = getattr(args, "generic_defects", False)
        self.auto_start = getattr(args,"auto_start",False)
        self.status = None
        self.last_draw = None
        self.last_review = None
        self.next_report = 0
        self.next_telemetry = 0
        self.draws = 0
        self.last_report = time.monotonic()
        self.last_labels = None
        self.last_controls = None
        self.render_rate = 0.
        self.thumbnail_key = None
        self.stop_frame = None
        self.show_live = True
        self.events = None
        self.started = time.monotonic()
        self.exit_code = 0
        self.window = styled(window if window is not None else Gtk.Window(), "console")
        self.window.set_title("YouthX · Kumaş Denetimi")
        self.window.set_default_size(957, 565)
        self.window.set_border_width(16)
        self.window.connect("delete-event", self.close)
        provider = Gtk.CssProvider()
        provider.load_from_data(THEME.encode())
        Gtk.StyleContext.add_provider_for_screen(
            Gdk.Screen.get_default(), provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)

        content = vertical(12)
        self.window.add(content)
        header = Gtk.Box(spacing=12)
        content.pack_start(header, False, False, 0)
        title = vertical(0)
        title.pack_start(text("YOUTHX", "brand"), False, False, 0)
        title.pack_start(text("Kumaş denetimi", "heading"), False, False, 0)
        header.pack_start(title, True, True, 0)
        header.pack_end(text("SENTETİK PROVA" if args.demo else "GEMSTONE O1  ·  IMX477", "brand"), False, False, 0)

        columns = Gtk.Box(spacing=12)
        content.pack_start(columns, True, True, 0)
        camera = styled(vertical(), "metal")
        camera_header = Gtk.Box(spacing=8)
        camera_header.pack_start(text("KAMERA EKRANI", "engraving"), True, True, 0)
        self.surface = text("–", "subtle")
        camera_header.pack_end(self.surface, False, False, 0)
        camera.pack_start(camera_header, False, False, 0)
        monitor = styled(vertical(), "recess")
        # Keep video damage confined to a fixed-size X11 child surface.
        # Repainting the whole themed panel is expensive on software VNC.
        self.video_frame = None
        video = self.video = Gtk.DrawingArea()
        video.connect("draw", self.draw_video)
        video.set_halign(Gtk.Align.CENTER)
        video.set_valign(Gtk.Align.CENTER)
        video.set_size_request(512, 288)
        monitor.pack_start(video, True, True, 0)
        camera.pack_start(monitor, True, True, 0)
        frame_bar = Gtk.Box(spacing=8)
        self.frame_kind = text("KAMERA BEKLENİYOR", "engraving")
        frame_bar.pack_start(self.frame_kind, True, True, 0)
        self.review_button = self.button("Kareyi incele", "review", "go")
        if station.reviewer:
            frame_bar.pack_start(self.review_button, False, False, 0)
        self.view_toggle = Gtk.ToggleButton(label="İncelenen kare")
        self.view_toggle.connect("toggled", self.toggle_view)
        frame_bar.pack_end(self.view_toggle, False, False, 0)
        camera.pack_start(frame_bar, False, False, 0)
        self.defects = text("", "subtle")
        self.defects.set_line_wrap(True)
        self.defects.set_line_wrap_mode(Pango.WrapMode.WORD_CHAR)
        self.defects.set_max_width_chars(61)
        camera.pack_start(self.defects, False, False, 0)
        self.analysis = text("", "telemetry")
        self.analysis.set_max_width_chars(61)
        self.analysis.set_line_wrap(True)
        if station.reviewer:
            camera.pack_start(styled(self.analysis, "recess"),False,False,0)
        columns.pack_start(camera, True, True, 0)

        side = vertical(10)
        side.set_size_request(313, -1)
        controls = styled(vertical(9), "metal")
        scope = styled(Gtk.Box(spacing=11), "scope")
        self.lamp = styled(Gtk.EventBox(), "lamp")
        self.lamp.set_size_request(46, 46)
        self.lamp.set_valign(Gtk.Align.CENTER)
        scope.pack_start(self.lamp, False, False, 0)
        titles = vertical(2)
        self.headline = text("BEKLE", "headline")
        self.reason = text("Kamera bekleniyor.", "subtle")
        self.reason.set_line_wrap(True)
        self.reason.set_max_width_chars(33)
        titles.pack_start(self.headline, False, False, 0)
        titles.pack_start(self.reason, False, False, 0)
        scope.pack_start(titles, True, True, 0)
        controls.pack_start(scope, False, False, 0)
        row = Gtk.Box(spacing=7, homogeneous=True)
        self.start = self.button("Denetimi başlat", "start", "go")
        self.stop = self.button("Duruş bildir", "stop", "halt")
        row.pack_start(self.start, True, True, 0)
        row.pack_start(self.stop, True, True, 0)
        controls.pack_start(row, False, False, 0)
        self.reset = self.button("Duruşu onayla ve sıfırla", "reset")
        controls.pack_start(self.reset, False, False, 0)
        self.instructions = text("Duruş uyarısında hattı operatör durdurur.", "subtle")
        self.instructions.set_line_wrap(True)
        self.instructions.set_max_width_chars(42)
        controls.pack_start(self.instructions, False, False, 0)
        self.telemetry = text("", "telemetry")
        controls.pack_start(styled(self.telemetry, "recess"), False, False, 0)
        self.model_status = text("", "subtle")
        if station.edge:
            controls.pack_start(self.model_status,False,False,0)
        self.error = text("", "message")
        self.error.set_line_wrap(True)
        self.error.set_max_width_chars(42)
        controls.pack_start(self.error, False, False, 0)
        if args.demo:
            samples = Gtk.ComboBoxText()
            for key, label in DEMO_LABELS.items():
                samples.append(key, label)
            samples.set_active_id("fabric")
            samples.connect("changed", lambda widget: self.station.command("demo", widget.get_active_id()))
            controls.pack_start(text("PROVA NUMUNESİ", "engraving"), False, False, 0)
            controls.pack_start(samples, False, False, 0)
        side.pack_start(controls, False, False, 0)

        log = styled(vertical(), "metal")
        self.thumbnail = Gtk.Image()
        self.caption = text("", "subtle")
        self.caption.set_max_width_chars(36)
        self.caption.set_line_wrap(True)
        log.pack_start(self.caption, False, False, 0)
        log.pack_start(self.thumbnail, False, False, 0)
        log.pack_start(text("OLAY GÜNLÜĞÜ", "engraving"), False, False, 0)
        self.log = text("Henüz olay yok.", "subtle")
        self.log.set_line_wrap(True)
        self.log.set_max_width_chars(43)
        log.pack_start(self.log, False, False, 0)
        side.pack_start(log, True, True, 0)
        columns.pack_end(side, False, False, 0)
        self.window.show_all()
        if video.get_window() is not None:
            video.get_window().ensure_native()
        self.refresh()
        worker.start()
        GLib.timeout_add(33, self.refresh)

    def button(self, title, name, style=None):
        button = Gtk.Button(label=title)
        if style:
            styled(button, style)
        button.connect("clicked", self.action, name)
        return button

    def action(self, _, name):
        try:
            self.station.command(name)
            self.error.set_text("")
        except ValueError as error:
            self.error.set_text(str(error))
        self.refresh()

    def toggle_view(self, widget):
        self.show_live = not widget.get_active()
        widget.set_label("İncelenen kare" if self.show_live else "Canlı görüntü")
        self.refresh()

    def close(self, *_):
        self.closing.set()
        self.window.hide()
        Gtk.main_quit()
        return True

    @staticmethod
    def pixbuf(pixels):
        return GdkPixbuf.Pixbuf.new_from_bytes(
            GLib.Bytes.new(pixels.tobytes()), GdkPixbuf.Colorspace.RGB, False, 8,
            PREVIEW_WIDTH, PREVIEW_HEIGHT, PREVIEW_WIDTH * 3,
        )

    def draw_video(self, widget, context):
        if self.video_frame is None:
            context.set_source_rgb(.08, .10, .08)
        else:
            Gdk.cairo_set_source_pixbuf(context, self.video_frame, 0, 0)
        context.paint()
        return True

    def render_thumbnail(self, evidence, review):
        key = (id(evidence), id(review))
        if key == self.thumbnail_key:
            return
        self.thumbnail_key = key
        self.thumbnail.set_visible(evidence is not None)
        self.caption.set_visible(evidence is not None)
        if evidence is None:
            self.thumbnail.clear()
            return
        pixels = evidence.pixels.copy()
        hits = review.hits if review and review.done else evidence.defects
        label = "Duruş" if self.status == "stop" else "İnceleme"
        names = " · ".join(dict.fromkeys("HATA" if self.generic else hit.label for hit in hits))
        self.caption.set_text(f"{label} #{evidence.number}  {names}")
        for hit in hits:
            outline(pixels, hit.region, MARK_COLOR if self.generic else DEFECT_COLORS.get(hit.kind, MARK_COLOR))
        self.thumbnail.set_from_pixbuf(self.pixbuf(pixels).scale_simple(
            224, 126, GdkPixbuf.InterpType.BILINEAR))

    def render_frame(self, frame, review=None):
        if frame is self.last_draw and review is self.last_review:
            return
        self.last_draw = frame
        self.last_review = review
        if frame is None:
            self.video_frame = None
            self.video.queue_draw()
            self.defects.set_text("")
            self.last_labels = None
            return
        self.draws += 1
        pixels = frame.pixels.copy()
        if self.station.roi != FULL_VIEW:
            x, y, width, height = self.station.roi
            color = (255,124,85) if frame.alarm else (171,201,155)
            outline(pixels, Region(x, y, x + width, y + height, 0), color)
        labels = []
        for item in (review.hits if review and review.done else frame.defects):
            color = MARK_COLOR if self.generic else DEFECT_COLORS.get(item.kind, MARK_COLOR)
            outline(pixels, item.region, color)
            red, green, blue = color
            escaped = GLib.markup_escape_text("HATA" if self.generic else item.label)
            labels.append(f'<span foreground="#{red:02x}{green:02x}{blue:02x}">■</span> {escaped}')
        if not labels and frame.margin is not None:
            labels.append(("HATA" if self.generic else "Edge · Kusur adayı") if frame.alarm else "Hata yok")
        markup = "    ".join(dict.fromkeys(labels))
        if markup != self.last_labels:
            self.last_labels = markup
            self.defects.set_markup(markup)
        self.video_frame = self.pixbuf(pixels).scale_simple(512, 288, GdkPixbuf.InterpType.NEAREST)
        self.video.queue_draw()

    def refresh(self):
        state = self.station.snapshot()
        status, live, evidence = state["status"], state["live"], state["evidence"]
        if self.auto_start and status == "ready":
            self.auto_start = False
            self.action(None,"start")
            return True
        status_changed = status != self.status
        review = state["review"]
        if review:
            evidence = review.frame
        now = time.monotonic()
        controls = (status, state["fresh"], state["ready"], state["reason"],
                    state["fault"], live.surface if live else None,
                    live.alarm if live else False, id(review), id(evidence), self.show_live)
        # Most camera frames change only the pixels. Avoid calling back into
        # GTK for every label and control on every video tick.
        if (controls == self.last_controls and now < self.next_telemetry
                and not self.args.check_frames):
            if self.show_live:
                self.render_frame(live if state["fresh"] else None)
            return True
        self.last_controls = controls
        if status_changed:
            for widget in (self.lamp, self.headline):
                style = widget.get_style_context()
                if self.status:
                    style.remove_class(self.status)
                style.add_class(status)
            self.headline.set_text(HEADLINES[status])
            self.instructions.set_text(
                "Hattı durdurun. Numuneyi inceleyin, taranmayan bölgeyi geri alın ve temiz kumaşı doğrulayın."
                if status == "stop" else "Duruş uyarısında hattı operatör durdurur.")
            self.status = status
        self.review_button.set_sensitive(state["fresh"] and live.surface == "fabric"
                                         and status in ("ready","wait") and (not review or review.done))
        if review and self.generic:
            update_text(self.analysis, "HATA" if review.frame.alarm or review.hits else
                        "Hata bulunamadı" if review.done else "İnceleniyor…")
        elif review:
            update_text(self.analysis, f"Kare #{review.frame.number}  {review.text}")
        else:
            update_text(self.analysis, "DINOv2  ·  YOLO11s    Duruşta otomatik inceleme")
        if evidence is not self.stop_frame:
            self.stop_frame = evidence
            if self.view_toggle.get_active():
                self.view_toggle.set_active(False)
        self.view_toggle.set_visible(evidence is not None)
        self.render_thumbnail(evidence, review)
        showing_evidence = evidence is not None and not self.show_live
        frame = evidence if showing_evidence else live
        self.render_frame(frame if showing_evidence or state["fresh"] else None,
                          review if showing_evidence else None)
        update_text(self.surface, SURFACES[frame.surface] if frame and (showing_evidence or state["fresh"]) else "–")
        update_text(self.frame_kind, ("DURUŞ KARESİ" if status=="stop" else "İNCELEME KARESİ") if showing_evidence else
                                 "CANLI GÖRÜNTÜ" if state["fresh"] else "TAZE KARE BEKLENİYOR")
        if state["reason"]:
            detail = "HATA" if self.generic and state["evidence"] and state["evidence"].alarm else state["reason"]
        elif status in ("ready", "run"):
            detail = ("Hedef kumaş doğrulandı." if status == "ready" else
                      "Hedef kumaş taranıyor." if live.surface == "fabric" else "Yüzey tekrar doğrulanıyor.")
        elif live and live.surface == "setup":
            detail = "Önizlemede temiz kumaş ve kumaş dışı referansları kaydedin."
        elif live and live.alarm and state["fresh"]:
            detail = "HATA" if self.generic else "Kusur adayı görünüyor. Başlatmak için temiz kumaş kullanın."
        else:
            detail = state["fault"] or ("Kameranın altına temiz hedef kumaş yerleştirin." if state["fresh"]
                                        else "Taze kamera karesi bekleniyor.")
        update_text(self.reason, detail)
        if status_changed:
            target = live.surface if live else "waiting"
            candidates = int(live.alarm) if live else 0
            print(f"{HEADLINES[status]} | surface={target} | candidates={candidates} | {detail}", flush=True)
        self.start.set_sensitive(status == "ready")
        self.stop.set_sensitive(status == "run")
        self.reset.set_sensitive(status == "stop" and state["ready"])
        latency = f"{1000 * (live.checked - live.captured):.0f} ms" if live and state["fresh"] else "–"
        now = time.monotonic()
        elapsed = now - self.last_report
        if elapsed >= 2:
            self.render_rate = self.draws / elapsed
            self.last_report, self.draws = now, 0
        if status_changed or now >= self.next_telemetry:
            self.next_telemetry = now + 0.35
            view = "Sabit kare" if showing_evidence else f"Ekran {self.render_rate:.1f} FPS"
            self.telemetry.set_text(
                f"İşleme {state['fps']:.1f} FPS   {view}\n"
                f"{latency:>7}    {state['clean_frames']}/{CLEAN_FRAMES} temiz kare")
        if self.station.edge:
            edge = (("HATA" if self.generic else "Kusur adayı") if live.alarm else "Temiz") if state["fresh"] and live.margin is not None else "Kumaş bekleniyor"
            update_text(self.model_status, "CANLI  ·  YouthX Edge  ·  " + edge)
            if time.monotonic() >= self.next_report:
                self.next_report = now + 5
                x, y, w, h = self.station.roi
                level = int(live.pixels[y:y+h:4, x:x+w:4, 1].mean()) if live is not None else 0
                print(f"Edge {status} #{live.number if live else 0} {state['fps']} FPS {latency} "
                      f"{live.surface if live else '-'} {edge} GTK={self.render_rate:.1f} light={level} {state['fault'] or ''}", flush=True)
        if state["events"] != self.events:
            self.events = state["events"]
            self.log.set_text("\n".join(f"{event['time']}  {event['message']}" for event in self.events[:5])
                              or "Henüz olay yok.")
        if self.args.check_frames:
            if live and state["fresh"] and live.number >= self.args.check_frames:
                print(f"Native GTK: {live.number} camera frames, {state['fps']} FPS, "
                      f"{latency}, surface={live.surface}, candidates={len(live.defects)}", flush=True)
                self.close()
                return False
            if time.monotonic() - self.started > 15:
                print(state["fault"] or "Native GTK camera check timed out", file=sys.stderr)
                self.exit_code = 1
                self.close()
                return False
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--models", type=Path, default=TEAM / "runs")
    parser.add_argument("--auto-start", action="store_true", help="İlk üç temiz karede bir kez denetime geç")
    parser.add_argument("--legacy", action="store_true", help="Referans tabanlı eski mod")
    parser.add_argument("--generic-defects", action="store_true", help="Tüm kusurları HATA olarak göster")
    parser.add_argument("--pair", action="store_true", help="Yalnız delik ve boya için görüntülü uyarı")
    parser.add_argument("--check-frames", type=int)
    parser.add_argument("--max-age", type=float, default=0.75)
    parser.add_argument("--device", default="/dev/video-imx477-cam0")
    parser.add_argument("--camera-binary", type=Path, default=TEAM / "build" / "camera")
    parser.add_argument("--sample-dir", type=Path, default=TEAM / "runs" / "inspection-photos")
    parser.add_argument("--config", type=Path, default=TEAM / "config" / "simulation.json")
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    args = parser.parse_args()
    if args.pair and (args.legacy or args.demo or args.auto_start):
        parser.error("--pair yalnız görsel uyarı modudur")
    if not math.isfinite(args.max_age) or args.max_age <= 0:
        parser.error("--max-age pozitif bir süre olmalı")
    if args.check_frames is not None and args.check_frames < 1:
        parser.error("--check-frames pozitif olmalı")
    if not Gtk.init_check()[0]:
        parser.error(f"Gemstone masaüstü açılamadı ({os.environ.get('DISPLAY', 'DISPLAY yok')})")
    closing = Event()
    reviewer = None
    try:
        sensitivity = Settings.load(args.config).threshold
        if args.demo:
            sys.path.insert(0, str(TEAM / "training"))
            from inspection_demo import fixtures
            references = ReferenceModel(fixtures(100, 4))
            frames = {photo.label: photo.pixels for photo in fixtures(1000, 1)}
            station = Station(references, sensitivity, args.max_age, demo=True)
            worker = Thread(target=demo_loop, args=(station, frames, closing))
        else:
            roi_file = TEAM / "runs" / "operator-roi.json"
            roi = inspection_roi(args.roi or (json.loads(roi_file.read_text()) if roi_file.exists() else FULL_VIEW))
            references = ReferenceModel(crop_references(load_photos(args.sample_dir), roi))
            edge = None
            if args.pair:
                if args.generic_defects and (args.models/"stop-v2/edge.npz").is_file():
                    sys.path.insert(0, str(TEAM / "training"))
                    from edge_alarm import EdgeAlarm
                    edge = EdgeAlarm(args.models/"stop-v2/edge.npz")
                print(f"Delik ve boya | DINOv2-S INT8 | ROI {roi}",flush=True)
            elif not args.legacy and (args.models/"stop-v2/edge.npz").is_file():
                sys.path.insert(0, str(TEAM / "training"))
                from edge_alarm import EdgeAlarm
                from youthx.review import OnnxReview, Reviewer
                edge = EdgeAlarm(args.models/"stop-v2/edge.npz")
                reviewer = Reviewer(OnnxReview(args.models,roi))
                print(f"Modeller hazır | Edge + DINOv2 + YOLO11s | ROI {roi}",flush=True)
            else:
                print("Referans tabanlı denetim",flush=True)
            station = Station(references, sensitivity, args.max_age, roi=roi, edge=edge, reviewer=reviewer,
                              preview_only=args.pair)
            worker = Thread(target=camera_loop, args=(args, station, closing))
        preview = args.models/"detect-v2/preview.onnx"
        if args.pair:
            from youthx.live_panel import PairPanel
            panel = PairPanel(args,station,worker,closing)
        elif reviewer and preview.is_file():
            from youthx.live_panel import LivePanel
            panel = LivePanel(args,station,worker,closing,preview)
        else:
            panel = Panel(args, station, worker, closing)
        Gtk.main()
        return panel.exit_code
    except (OSError, TypeError, ValueError, RuntimeError, GLib.Error) as error:
        parser.exit(1, f"{error}\n")
    finally:
        closing.set()
        if "worker" in locals() and worker.ident is not None:
            worker.join()
        if "panel" in locals() and hasattr(panel,"inference"):
            panel.inference.join()
        if reviewer:
            reviewer.close()


if __name__ == "__main__":
    sys.exit(main())
