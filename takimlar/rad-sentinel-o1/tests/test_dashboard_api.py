"""Yerel bağlantı noktasında HTTP ve JSON sözleşmesini modelden bağımsız sınar."""

from contextlib import closing
from http.client import HTTPConnection
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import Mock, patch

from dashboard.server import create_server, DashboardAPI, MAX_BODY


class DashboardAPITests(unittest.TestCase):
    def setUp(self):
        self.state = Mock(spec=DashboardAPI)
        self.server = create_server(self.state, port=0)
        self.thread = Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        self.thread.start()
        self.addCleanup(self.close_server)

    def close_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.assertFalse(self.thread.is_alive())

    def request(self, path, body=None, **headers):
        with self.connection() as client:
            if body is None:
                client.request("GET", path, headers=headers)
            else:
                headers.setdefault("Content-Type", "application/json")
                client.request("POST", path, body=body, headers=headers)
            response = client.getresponse()
            data = response.read()
            self.assertNotIn("Access-Control-Allow-Origin", response.headers)
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
            self.assertEqual(len(data), int(response.headers["Content-Length"]))
            if response.headers.get_content_type() == "application/json":
                data = json.loads(data, parse_constant=self.fail)
            return response.status, data

    def connection(self):
        return closing(HTTPConnection(*self.server.server_address, timeout=3))

    def test_default_loopback_and_invalid_bind_addresses(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        with patch("socket.getfqdn", side_effect=AssertionError("DNS beklenmiyor")):
            with create_server(self.state, "localhost", 0) as server:
                self.assertEqual(server.server_address[0], "127.0.0.1")
        for host in ("", "0.0.0.0", "::", "example.invalid"):
            with self.assertRaises(ValueError):
                create_server(self.state, host, 0)

    def test_status_and_views_forward_only_requested_runtime_data(self):
        for name in ("health", "status", "latest", "history", "events", "snapshot"):
            self.state.view.return_value = {"kaynak": "ölçüm", "data_origin": "synthetic", "value": None}
            self.assertEqual(self.request("/api/" + name), (200, self.state.view.return_value))
            self.state.view.assert_called_with(name)
        self.assertEqual(self.request("/api/start")[0], 404)
        self.state.start.assert_not_called()

    def test_static_allowlist_and_local_content_policy(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp, patch("dashboard.server._STATIC", Path(tmp)):
            (Path(tmp) / "index.html").write_bytes(b"local")
            self.assertEqual(self.request("/"), (200, b"local"))
            with self.connection() as client:
                client.request("GET", "/index.html")
                response = client.getresponse()
                self.assertIn("default-src 'self'", response.headers["Content-Security-Policy"])
                self.assertEqual(response.headers.get_content_type(), "text/html")
            for path in ("/../server.py", "/%2e%2e/server.py", "/api/files", "/index.html?path=x"):
                self.assertEqual(self.request(path)[0], 404)

    def test_valid_start_stop_and_validation_errors(self):
        self.state.start.return_value = {"status": "running"}
        self.state.stop.return_value = {"status": "stopped"}
        origin = "http://127.0.0.1:" + str(self.server.server_port)
        self.assertEqual(self.request("/api/start", b'{"seed":42}', Origin=origin),
                         (200, {"status": "running"}))
        self.state.start.assert_called_once_with({"seed": 42})
        self.assertEqual(self.request("/api/stop", b"{}"), (200, {"status": "stopped"}))
        self.state.stop.assert_called_once_with()
        for error, code in ((ValueError("Ayar geçersiz"), 400), (RuntimeError("Akış sürüyor"), 409)):
            self.state.start.side_effect = error
            self.assertEqual(self.request("/api/start", b"{}"), (code, {"error": str(error)}))

    def test_rejects_foreign_host_origin_and_media_type(self):
        for headers in ({"Host": "other.invalid"}, {"Origin": "http://other.invalid"},
                        {"Origin": "null"}, {"Origin": "http://127.0.0.1:1"}):
            self.assertEqual(self.request("/api/start", b"", **headers)[0], 403)
            self.assertEqual(self.request("/api/status", **headers)[0], 403)
        self.assertEqual(self.request("/api/start", b"", **{"Content-Type": "text/plain"})[0], 415)
        self.assertFalse(self.state.mock_calls)

    def test_rejects_ambiguous_or_oversized_requests(self):
        for raw in (b"", b"[1]", b"{", b"\xff", b'{"x":NaN}', b'{"x":1e400}',
                    b'{"a":{"x":1,"x":2}}', b'{"x":-Infinity}'):
            self.assertEqual(self.request("/api/start", raw)[0], 400)
        self.assertEqual(self.request("/api/stop", b'{"seed":42}')[0], 400)
        for length, code in ((str(MAX_BODY + 1), 413), ("-1", 400), ("2,2", 400)):
            self.assertEqual(self.request("/api/start", b"", **{"Content-Length": length})[0], code)
        with self.connection() as client:
            client.putrequest("POST", "/api/start")
            client.putheader("Content-Type", "application/json")
            client.putheader("Content-Length", "2")
            client.putheader("Content-Length", "2")
            client.endheaders()
            self.assertEqual(client.getresponse().status, 400)
        self.assertFalse(self.state.mock_calls)

    def test_never_returns_nonfinite_json_or_private_errors(self):
        self.state.view.return_value = {"bad": float("nan")}
        self.assertEqual(self.request("/api/latest")[0], 500)
        self.state.start.side_effect = OSError("private path")
        code, message = self.request("/api/start", b"{}")
        self.assertEqual(code, 500)
        self.assertNotIn("private path", message["error"])
