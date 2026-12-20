"""Loopback-only viewer for a locally piped O1 monitor. No connection to the board."""
import argparse
import json
import math
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def number(value, low, high, optional=False):
    if optional and value is None:
        return None
    if type(value) not in (float, int) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError('measurement out of range')
    return value


def project(obj):
    if not isinstance(obj, dict):
        return None
    if obj.get('source') == 'O1-21':
        return dict(source='O1-21', t=number(obj['t'], 0, 1e12),
                    cpu=number(obj['cpu'], 0, 100, True),
                    rss=number(obj['rss'], 0, 1e7, True),
                    temp=number(obj['temp'], -60, 170, True))
    if obj.get('event') == 'block' and obj.get('status') in ('idle','selected','wait','shadow','warming','aborted'):
        return dict(source='ICM-20948', t=number(obj['t'], 0, 1e12),
                    rms=number(obj['rms'], 0, 4000))
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=8765)
    args = p.parse_args()
    if not 1024 <= args.port <= 65535:
        p.error('port')
    page = Path(__file__).with_name('STABIL-FINAL.html').read_bytes().replace(b'<html lang="tr">', b'<html lang="tr" data-input>', 1)
    clients, lock, end = set(), threading.Lock(), threading.Event()

    class Local(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            host = self.headers.get('Host')
            if host != '127.0.0.1:' + str(args.port) or self.headers.get('Origin') not in (None, 'http://' + host):
                return self.send_error(403)
            if self.path not in ('/', '/stream'):
                return self.send_error(404)
            stream = self.path == '/stream'
            if stream and ('text/event-stream' not in self.headers.get('Accept', '') or
                           self.headers.get('Sec-Fetch-Site', 'same-origin') != 'same-origin'):
                return self.send_error(403)
            self.send_response(200)
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('X-Frame-Options','DENY')
            self.send_header('Content-Type',('text/event-stream' if stream else 'text/html') + '; charset=utf-8')
            if not stream:
                self.send_header('Content-Length', str(len(page)))
            self.end_headers()
            if not stream:
                self.wfile.write(page)
                return
            q = queue.Queue(maxsize=16)
            with lock:
                clients.add(q)
            try:
                self.connection.settimeout(2)
                while not end.is_set():
                    try:
                        stamp, packet = q.get(timeout=.75)
                    except queue.Empty:
                        self.wfile.write(b': pulse\n\n')
                        self.wfile.flush()
                        continue
                    if time.monotonic() - stamp > .75:
                        continue
                    self.wfile.write(b'data: ' + packet + b'\n\n')
                    self.wfile.flush()
                self.wfile.write(b'data: {"end":true}\n\n')
            except OSError:
                pass
            finally:
                with lock:
                    clients.discard(q)

    def ingest():
        last = {}
        try:
            for line in sys.stdin:
                if len(line) > 65536 or not line.lstrip().startswith('{'):
                    continue
                try:
                    value = project(json.loads(line))
                    if value is None or value['t'] <= last.get(value['source'], -1):
                        continue
                except (ValueError, TypeError, OverflowError, KeyError):
                    continue
                last[value['source']] = value['t']
                packet = (time.monotonic(), json.dumps(value, allow_nan=False).encode())
                with lock:
                    for q in clients:
                        try:
                            q.put_nowait(packet)
                        except queue.Full:
                            pass
        finally:
            end.set()

    with ThreadingHTTPServer(('127.0.0.1', args.port), Local) as server:
        print('http://127.0.0.1:' + str(args.port), flush=True)
        threading.Thread(target=ingest,daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
