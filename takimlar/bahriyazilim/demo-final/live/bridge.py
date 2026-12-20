"""Read the physical O1-15 monitor on stdin. Loopback SSE only. Never replay."""
import argparse
from collections import deque
import http.server
import json
import math
from pathlib import Path
import queue
import socket
import sys
import threading
import time

PORT = 8766
HOST = f'127.0.0.1:{PORT}'
ORIGIN = 'http://' + HOST
LIMIT = 1.50


def number(value, low=0., high=1e12, optional=False):
    if optional and value is None:
        return None
    if type(value) not in (float, int) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError('number')
    return value


def integer(value, high=1e9):
    if type(value) is not int or not 0 <= value <= high:
        raise ValueError('index')
    return value


def flag(value):
    if type(value) is not bool:
        raise ValueError('boolean')
    return value


def project(row):
    """Only pass explicitly selected numerical measurements and decision codes."""
    if not isinstance(row, dict):
        return None
    if row.get('source') == 'O1-21':
        return dict(event='pulse', t=number(row['t']),
                    cpu=number(row.get('cpu'), 0, 100, True),
                    rss=number(row.get('rss'), 0, 1e7, True),
                    temp=number(row.get('temp'), -60, 170, True))
    kind = row.get('event')
    if kind not in ('block', 'reset', 'calibration'):
        return None
    out = dict(event=kind, epoch=integer(row.get('epoch', 0)),
               t=number(row.get('t', row.get('timestamp'))))
    if kind != 'block':
        return out
    status = row.get('status')
    if status not in ('idle', 'wait', 'selected', 'shadow', 'aborted', 'warming'):
        raise ValueError('state')
    out.update(status=status, i=integer(row['i']), rms=number(row['rms'], 0., 4000.),
               incoming=row.get('queue') == 'accepted')
    for name in ('mild', 'rough'):
        if row.get(name) is not None:
            out[name] = integer(row[name], 48)
    if status == 'selected':
        out.update(slot=integer(row['slot'], 8), approved=flag(row['approved']),
                   delivered=flag(row['delivered']), mu=number(row['mu'], 0., 1e6),
                   upper=number(row['upper'], 0., 1e6),
                   total=number(row['total_ms']), last=number(row['last_sample_ms']))
        if out['delivered'] and not out['approved']:
            raise ValueError('inconsistent approval')
        if out['approved'] and not out['mu'] <= out['upper'] <= LIMIT:
            raise ValueError('inconsistent bound')
    if 'evidence' in row:
        e = row['evidence']
        obs = number(e['observed'], 0., 4000.)
        duration = number(e['target_delay_ms'])
        passed = flag(e['passed'])
        if abs(obs-out['rms']) > 1e-6 or passed != (obs <= LIMIT and duration <= 900.0001):
            raise ValueError('inconsistent evidence')
        out['evidence'] = dict(request=integer(e['request']), approved=flag(e['approved']),
                               obs=obs, delay=duration, passed=passed)
    return out


def main():
    cmd = argparse.ArgumentParser()
    cmd.add_argument('--mock', action='store_true', help='Tag the test UI permanently. No data generator.')
    args = cmd.parse_args()
    html = Path(__file__).with_name('index.html').read_bytes()
    if args.mock:
        html = html.replace(b'data-mode="local"', b'data-mode="mock"', 1)
    else:
        html = html.replace(b'data-mode="local"', b'data-mode="input"', 1)
    lock = threading.Lock()
    end = threading.Event()
    clients = set()
    arrivals = deque(maxlen=10)
    metrics = 0.

    class Local(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.headers.get('Host') != HOST or self.headers.get('Origin') not in (None, ORIGIN):
                return self.send_error(403)
            if self.path not in ('/', '/stream', '/status'):
                return self.send_error(404)
            stream = self.path == '/stream'
            if stream and (self.headers.get('Sec-Fetch-Site','same-origin') != 'same-origin'
                           or 'text/event-stream' not in self.headers.get('Accept', '')):
                return self.send_error(403)
            data, kind = html, 'text/html'
            if self.path == '/status':
                now = time.monotonic()
                with lock:
                    fresh = (len(arrivals) >= 5 and now-arrivals[-1] < .65
                             and .16 <= arrivals[-1]-arrivals[-5] <= .91)
                    data = json.dumps(dict(source="STABIL-21-O1-15", mock=args.mock,
                                           fresh=bool(fresh and not end.is_set()),
                                           pulse=bool(metrics and now-metrics<6 and not end.is_set()),
                                           end=end.is_set())).encode()
                kind='application/json'
            if stream:
                kind='text/event-stream'
            self.send_response(200)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('X-Frame-Options','DENY')
            self.send_header('Content-Security-Policy', "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
            self.send_header('Content-Type',kind + '; charset=utf-8')
            if not stream:
                self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            if not stream:
                self.wfile.write(data)
                return
            q = queue.Queue(maxsize=12)
            with lock:
                clients.add(q)
            try:
                self.connection.settimeout(2)
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                while not end.is_set():
                    try:
                        stamp, packet = q.get(timeout=.4)
                    except queue.Empty:
                        self.wfile.write(b': heartbeat\n\n')
                        self.wfile.flush()
                        continue
                    if time.monotonic()-stamp > .5:
                        continue
                    self.wfile.write(b'data: '+packet+b'\n\n')
                    self.wfile.flush()
                self.wfile.write(b'data: {"event":"end"}\n\n')
            except OSError:
                pass
            finally:
                with lock:
                    clients.discard(q)

    def ingest():
        nonlocal metrics
        last_pulse = -1.
        last_block = None
        try:
            for raw in sys.stdin:
                if not raw.lstrip().startswith('{'):
                    continue
                try:
                    if len(raw) > 65536:
                        raise ValueError('length')
                    row = project(json.loads(raw))
                    if row is None:
                        continue
                    if row['event'] == 'pulse':
                        if row['t'] <= last_pulse:
                            continue
                        last_pulse = row['t']
                    elif row['event'] == 'block':
                        if last_block is not None:
                            old = last_block
                            if (row['epoch'] != old['epoch'] or row['i'] != old['i'] + 1
                                    or not .039 <= row['t'] - old['t'] <= .161):
                                row['interrupted'] = True
                        last_block = row
                    else:
                        last_block = None
                except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
                    row = dict(event='invalid')
                    last_block = None
                stamp = time.monotonic()
                packet = json.dumps(row, allow_nan=False, separators=(',',':')).encode()
                with lock:
                    if row['event'] == 'pulse':
                        metrics = stamp
                    elif row['event'] == 'block':
                        if row.get('interrupted'):
                            arrivals.clear()
                        arrivals.append(stamp)
                    else:
                        arrivals.clear()
                    for q in clients:
                        try:
                            q.put_nowait((stamp, packet))
                        except queue.Full:
                            pass
        finally:
            end.set()

    with http.server.ThreadingHTTPServer(('127.0.0.1', PORT), Local) as server:
        print(ORIGIN + '/', flush=True)
        threading.Thread(target=ingest, daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
