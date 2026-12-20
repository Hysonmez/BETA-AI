"""MJPEG web interface for the headless board: the laptop browser only displays; all computing is on the board."""

from __future__ import annotations

import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = """<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8"><title>Göster-Öğret</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body{font-family:system-ui,sans-serif;background:#111;color:#eee;margin:0;padding:16px;text-align:center}
 img{max-width:100%;border-radius:6px}
 button{font-size:20px;padding:12px 28px;margin:8px;border:0;border-radius:6px;cursor:pointer}
 button{color:#fff;background:#2a7} #finish{background:#27c} #reset{background:#a33}
 #status{font-size:18px;margin-top:8px;white-space:pre-line}
</style></head><body>
<h2>%TITLE%</h2>
<img src="/stream" alt="canlı görüntü"><br>
%BUTTONS%
<div id="status"></div>
<script>
function cmd(c){fetch('/'+c,{method:'POST'}).then(r=>r.json()).then(show)}
function show(s){document.getElementById('status').textContent=s.text}
document.addEventListener('keydown',e=>{const m=%KEYS%[e.key.toLowerCase()]; if(m) cmd(m)});
setInterval(()=>fetch('/status').then(r=>r.json()).then(show),500);
</script></body></html>
"""


LIVE_BUTTONS = (("teach", "Öğret", "t"), ("finish", "Bitir", "f"), ("reset", "Sıfırla", "r"))


class WebUI:
    def __init__(self, host="0.0.0.0", port=8080, buttons=LIVE_BUTTONS, title="Göster-Öğret · T3 Gemstone O1"):
        names = tuple(b[0] for b in buttons)
        page = (PAGE.replace("%TITLE%", title)
                .replace("%BUTTONS%", "\n".join(
                    f'<button id="{n}" onclick="cmd(\'{n}\')">{label} ({key.upper()})</button>'
                    for n, label, key in buttons))
                .replace("%KEYS%", json.dumps({key: n for n, _, key in buttons})))
        self.commands = queue.Queue()
        self._jpeg = None
        self._status = {"text": ""}
        self._cond = threading.Condition()
        ui = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, obj):
                body = json.dumps(obj, ensure_ascii=False).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/":
                    body = page.encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/status":
                    self._json(ui._status)
                elif self.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    last = None
                    try:
                        while True:
                            with ui._cond:
                                ui._cond.wait_for(lambda: ui._jpeg is not last, timeout=2.0)
                                jpg = last = ui._jpeg
                            if jpg is None:
                                continue
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                else:
                    self.send_error(404)

            def do_POST(self):
                name = self.path.strip("/")
                if name in names:
                    done = threading.Event()
                    ui.commands.put((name, done))
                    done.wait(timeout=10)
                    self._json(ui._status)
                else:
                    self.send_error(404)

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://{host}:{port}/"

    def publish(self, jpeg_bytes, status_text):
        with self._cond:
            self._jpeg = jpeg_bytes
            self._status = {"text": status_text, "t": time.time()}
            self._cond.notify_all()

    def poll(self):
        """Returns (command, done_event) or None."""
        try:
            return self.commands.get_nowait()
        except queue.Empty:
            return None

    def close(self):
        self.server.shutdown()
