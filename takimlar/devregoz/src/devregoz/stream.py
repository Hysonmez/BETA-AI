"""Local HTTP viewer (stdlib). Binds 127.0.0.1 by default; reach it through an SSH tunnel.

GET  /           operator page (arayuz.html): stream, recognised board, counts, timing
GET  /stream     multipart/x-mixed-replace; boundary=kare; one part per NEW published frame
GET  /durum      status JSON (docs/mimari.md)
GET  /siniflar   {"goruntu_yukleme": bool, "siniflar": [{"ad","etiket","renk"}]}
POST /goruntu    raw JPEG/PNG body (image source mode only); 200 {"genislik","yukseklik"}, 400 bad image,
                 413 too large, 404 when the app runs with a camera
A slow or closed client never blocks inference: publishing only swaps one slot.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

PAGE_FILE = Path(__file__).with_name("arayuz.html")  # self-contained, no external resources
MAX_IMAGE_BYTES = 20 * 1024 * 1024
CLIENT_WAIT_S = 2.0


class Hub:
    def __init__(self, classes: Optional[List[Dict[str, str]]] = None):
        self.classes = classes or []
        self._cond = threading.Condition()
        self._jpeg: Optional[bytes] = None
        self._seq = 0
        self.status: Dict = {}
        self.on_image: Optional[Callable[[bytes], Tuple[int, int]]] = None  # raises ValueError on bad data

    def publish(self, jpeg: bytes, status: Dict) -> None:
        with self._cond:
            self._jpeg, self._seq, self.status = jpeg, self._seq + 1, status
            self._cond.notify_all()

    def next_frame(self, after_seq: int, timeout_s: float) -> Tuple[Optional[bytes], int]:
        with self._cond:
            self._cond.wait_for(lambda: self._seq > after_seq, timeout=timeout_s)
            if self._seq > after_seq:
                return self._jpeg, self._seq
            return None, after_seq


def make_handler(hub: Hub):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # access log is noise; state goes to /durum
            pass

        def _send(self, code: int, ctype: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, "application/json; charset=utf-8", json.dumps(obj, ensure_ascii=False).encode())

        def do_GET(self):
            if self.path == "/":
                self._send(200, "text/html; charset=utf-8", PAGE_FILE.read_bytes())
            elif self.path == "/durum":
                self._json(200, hub.status)
            elif self.path == "/siniflar":
                self._json(200, {"goruntu_yukleme": hub.on_image is not None, "siniflar": hub.classes})
            elif self.path.split("?")[0] == "/stream":
                self._stream()
            else:
                self._json(404, {"hata": "yok"})

        def _upload(self):
            if hub.on_image is None:
                self._json(404, {"hata": "kaynak kamera"})
                return
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0:
                self._json(400, {"hata": "govde"})
                return
            if n > MAX_IMAGE_BYTES:
                self._json(413, {"hata": "buyuk", "sinir_bayt": MAX_IMAGE_BYTES})
                return
            try:
                w, h = hub.on_image(self.rfile.read(n))
            except ValueError as e:
                self._json(400, {"hata": "goruntu", "neden": str(e)})
                return
            self._json(200, {"genislik": w, "yukseklik": h})

        def do_POST(self):
            if self.path == "/goruntu":
                self._upload()
            else:
                self._json(404, {"hata": "yok"})

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seq = 0
            try:
                while True:
                    jpeg, seq_new = hub.next_frame(seq, CLIENT_WAIT_S)
                    if jpeg is None:
                        continue
                    seq = seq_new
                    self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                return

    return Handler


def serve(hub: Hub, host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), make_handler(hub))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, name="http", daemon=True).start()
    return srv
