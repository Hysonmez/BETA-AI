"""Yalnızca yerel arayüzde çalışan, sabit kaynaklı HTTP sunucusu."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from math import isfinite
from pathlib import Path
from socketserver import TCPServer
from typing import Protocol


_STATIC = Path(__file__).resolve().parent / "static"
_FILES = {
    "/": ("index.html", "text/html"),
    "/index.html": ("index.html", "text/html"),
    "/styles.css": ("styles.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
    "/charts.js": ("charts.js", "text/javascript"),
}
_VIEWS = {f"/api/{name}": name for name in ("health", "status", "latest", "history", "events", "snapshot")}
_HOSTS = ("127.0.0.1", "localhost")
MAX_BODY = 2 * 1024 * 1024


class DashboardAPI(Protocol):
    def view(self, name: str) -> dict: ...
    def start(self, body: dict) -> dict: ...
    def stop(self) -> dict: ...


def _unique(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Yinelenen alan.")
    return result


def _number(token: str) -> float:
    value = float(token)
    if not isfinite(value):
        raise ValueError("Sonlu sayı gerekli.")
    return value


class _Server(ThreadingHTTPServer):
    state: DashboardAPI

    def server_bind(self) -> None:
        # HTTPServer'ın sunucu adını öğrenmek için yaptığı ters DNS sorgusunu atla.
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address


class _Handler(BaseHTTPRequestHandler):
    server: _Server
    timeout = 5

    def log_message(self, format, *args):
        # Sık durum sorgularını ve istemcinin gönderdiği yolları günlüğe yazma.
        pass

    def _reply(self, status: int, data: bytes, mime: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; "
                         "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, status: int, payload: dict) -> None:
        try:
            body = json.dumps(payload, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()
        except (TypeError, ValueError, RecursionError):
            status, body = 500, '{"error":"JSON yanıtı oluşturulamadı."}'.encode()
        self._reply(status, body, "application/json")

    def _local(self) -> bool:
        # Tarayıcının başka bir siteden veya farklı bir porttan komut vermesini önle.
        port = self.server.server_port
        names = {f"{host}:{port}" for host in _HOSTS}
        if port == 80:
            names.update(_HOSTS)
        hosts = self.headers.get_all("Host", [])
        origins = self.headers.get_all("Origin", [])
        if len(hosts) == 1 and hosts[0] in names and origins in ([], [f"http://{hosts[0]}"]):
            return True
        self._json(403, {"error": "Yalnızca yerel erişim kabul edilir."})
        return False

    def do_GET(self) -> None:
        if not self._local():
            return
        if self.path in _VIEWS:
            try:
                result = self.server.state.view(_VIEWS[self.path])
            except Exception:
                self._json(500, {"error": "Durum okunamadı."})
                return
            self._json(200, result)
        elif self.path in _FILES:
            filename, mime = _FILES[self.path]
            try:
                data = (_STATIC / filename).read_bytes()
            except OSError:
                self._json(404, {"error": "Arayüz dosyası bulunamadı."})
                return
            self._reply(200, data, mime)
        else:
            self._json(404, {"error": "Bilinmeyen adres."})

    def do_POST(self) -> None:
        if not self._local():
            return
        if self.path not in ("/api/start", "/api/stop"):
            self._json(404, {"error": "Bilinmeyen adres."})
            return
        if (len(self.headers.get_all("Content-Type", [])) != 1
                or self.headers.get_content_type() != "application/json"):
            self._json(415, {"error": "application/json gerekli."})
            return
        lengths = self.headers.get_all("Content-Length", [])
        if ("Transfer-Encoding" in self.headers or len(lengths) != 1
                or not lengths[0].isascii() or not lengths[0].isdigit()):
            self._json(400, {"error": "Geçerli bir Content-Length gerekli."})
            return
        if len(lengths[0]) > 8 or int(lengths[0]) > MAX_BODY:
            self._json(413, {"error": "İstek en fazla 2 MiB olabilir."})
            return
        try:
            size = int(lengths[0])
            raw = self.rfile.read(size)
            body = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique,
                              parse_constant=_number, parse_float=_number)
            if len(raw) != size or not isinstance(body, dict) or (self.path == "/api/stop" and body):
                raise ValueError
        except (ValueError, RecursionError, TimeoutError):
            self._json(400, {"error": "İstek gövdesi geçersiz."})
            return
        try:
            state = self.server.state
            result = state.start(body) if self.path == "/api/start" else state.stop()
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
        except RuntimeError as exc:
            self._json(409, {"error": str(exc)})
        except Exception:
            self._json(500, {"error": "İşlem tamamlanamadı."})
        else:
            self._json(200, result)


def create_server(state: DashboardAPI, host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    """localhost adını DNS veya sistem ayarlarından bağımsız olarak IPv4 loopback'e sabitler."""
    if host not in _HOSTS or type(port) is not int or not 0 <= port <= 65535:
        raise ValueError("Adres 127.0.0.1 veya localhost, port 0–65535 aralığında olmalı.")
    server = _Server(("127.0.0.1", port), _Handler)
    server.state = state
    return server
