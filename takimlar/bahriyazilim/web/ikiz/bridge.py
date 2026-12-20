"""Read the STABIL demo10 JSON-lines stream on stdin. Only serve the local application."""
import argparse
import json
import math
import sys
import time
import threading
import queue
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def project(row):
    """Only emit relevant telemetry. No hostname, SSH output or private file paths."""
    if row.get('source')!='ICM-20948' or type(row.get('seq')) is not int or row['seq']<1:
        raise ValueError('unexpected source')
    vec=row['g']
    if len(vec)!=3 or not all(math.isfinite(a) for a in (*vec,row['t'],row['rms'])) or row['rms']<0:
        raise ValueError('gyro')
    e=row['event']
    if e['state'] not in ('wait','selected','idle','reset'):
        raise ValueError('state')
    event={k:e[k] for k in ('state','fallback','slot','decision','estimate','upper','forecast','cause') if k in e}
    return dict(source='ICM-20948',seq=row['seq'],g=vec,t=row['t'],rms=row['rms'],event=event)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--html',type=Path,default=Path(__file__).resolve().parent/'build/STABIL-3D.html')
    parser.add_argument('--test',action='store_true',help='Loopback integration check with a bright test badge. Uses no sensor.')
    args=parser.parse_args()
    page=args.html.read_bytes().replace(b'<html lang="tr" data-sea-start>', b'<html lang="tr">', 1)
    if args.test:
        page=page.replace(b'<html lang="tr"',b'<html lang="tr" data-rehearsal="yes"',1)
    clients=set()
    lock=threading.Lock()
    ended=threading.Event()

    class Local(BaseHTTPRequestHandler):
        def log_message(self,*args):
            return
        def do_GET(self):
            host=self.headers.get('Host','')
            if host not in ('127.0.0.1:'+str(args.port),'localhost:'+str(args.port)):
                return self.send_error(403)
            if self.headers.get('Origin') not in (None,'http://'+host):
                return self.send_error(403)
            if self.path not in ('/','/stream'):
                return self.send_error(404)
            feed=self.path=='/stream'
            if feed and (self.headers.get('Sec-Fetch-Site','same-origin')!='same-origin'
                         or 'text/event-stream' not in self.headers.get('Accept','')):
                return self.send_error(403)
            self.send_response(200)
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('X-Frame-Options','DENY')
            self.send_header('Content-Type',('text/event-stream' if feed else 'text/html')+'; charset=utf-8')
            if not feed:self.send_header('Content-Length',str(len(page)))
            self.end_headers()
            if not feed:
                self.wfile.write(page)
                return
            q=queue.Queue(maxsize=10)
            with lock:
                clients.add(q)
            try:
                self.connection.settimeout(2)
                self.connection.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
                while not ended.is_set():
                    try:stamp,raw=q.get(timeout=.35)
                    except queue.Empty:
                        self.wfile.write(b': heartbeat\n\n')
                        self.wfile.flush()
                        continue
                    if time.monotonic()-stamp>.7:
                        break
                    self.wfile.write(b'data: '+raw+b'\n\n')
                    self.wfile.flush()
                self.wfile.write(b'data: {"end":true}\n\n')
            except (OSError,TimeoutError):
                pass
            finally:
                with lock:clients.discard(q)

    def test_messages():
        # A diagnostic signal only. No predictions. Terminates automatically.
        while not clients:time.sleep(.05)
        for n in range(28):
            time.sleep(.1)
            yield json.dumps(dict(source='ICM-20948',seq=n+1,t=n*.1,g=[0,0,1],rms=1,event={'state':'idle'}))

    def input_loop():
        try:
            for line in (test_messages() if args.test else sys.stdin):
                if len(line)>65536:
                    raise ValueError('message too long')
                if not line.strip().startswith('{'):continue
                row=project(json.loads(line))
                row['rehearsal']=args.test
                record=(time.monotonic(),json.dumps(row,allow_nan=False,separators=(',',':')).encode())
                with lock:
                    for q in clients:
                        try:q.put_nowait(record)
                        except queue.Full:pass
        except (ValueError,TypeError,KeyError,IndexError):
            print('Akış doğrulanamadı.',file=sys.stderr)
        finally:
            ended.set()
            print('Akış sona erdi. Sunucuyu kapatmak için Ctrl+C.',file=sys.stderr)

    with ThreadingHTTPServer(('127.0.0.1',args.port),Local) as http:
        print('http://127.0.0.1:'+str(args.port),flush=True)
        threading.Thread(target=input_loop,daemon=True).start()
        try:http.serve_forever()
        except KeyboardInterrupt:pass

if __name__=='__main__':
    main()
