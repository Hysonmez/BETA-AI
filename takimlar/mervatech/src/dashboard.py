
import csv
import json
import argparse
from pathlib import Path
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


BASE_DIR = Path(__file__).resolve().parent
HTML_PATH = BASE_DIR / "dashboard.html"


def read_data(csv_path):
    if not csv_path.exists():
        return []

    with csv_path.open(
        "r", encoding="utf-8", newline=""
    ) as file:

        rows = deque(
            csv.DictReader(file),
            maxlen=180
        )

    return [
        row for row in rows
        if row.get("timestamp")
        and row.get("temperature")
        and row.get("humidity")
        and None not in row.values()
    ]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--csv",
        default="termogoz_live.csv"
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8080
    )

    args = parser.parse_args()

    csv_path = Path(args.csv).resolve()

    class DashboardHandler(BaseHTTPRequestHandler):

        def send_content(self, content, content_type):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):

            if self.path == "/":

                if not HTML_PATH.exists():
                    self.send_error(404, "Dashboard HTML missing")
                    return

                self.send_content(
                    HTML_PATH.read_bytes(),
                    "text/html; charset=utf-8"
                )

            elif self.path == "/api/data":

                try:
                    rows = read_data(csv_path)

                    payload = {
                        "latest": rows[-1] if rows else None,
                        "history": rows
                    }

                    content = json.dumps(
                        payload
                    ).encode("utf-8")

                    self.send_content(
                        content,
                        "application/json; charset=utf-8"
                    )

                except Exception:
                    self.send_error(500, "Data read error")

            else:
                self.send_error(404)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(
        ("127.0.0.1", args.port),
        DashboardHandler
    )

    print("=" * 60)
    print("TERMO-GOZ | EDGE CONTROL CENTER")
    print("Local dashboard server")
    print("Data source:", csv_path)
    print(f"Dashboard: http://127.0.0.1:{args.port}")
    print("=" * 60)

    try:
        server.serve_forever()

    except KeyboardInterrupt:
        print("\nDashboard stopped.")

    finally:
        server.server_close()


if __name__ == "__main__":
    main()
