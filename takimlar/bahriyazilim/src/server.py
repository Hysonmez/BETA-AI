"""Local-only interface. No camera access until the operator starts it in a browser."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer as HTTPServer
from pathlib import Path
from urllib.parse import urlsplit
import json
from contextlib import ExitStack
from telemetri import Feed
from cift import PairNet
from panel6 import Diagnostics
from deney73 import Conditional
from cift_takip import PairTracker
import threading
import argparse
import time
import webbrowser
import numpy as np
from panel_kayit import Recorder
from saglik import Camera
from referans import EmptyReference, ReferenceError
from yuzey import Surface, SurfaceTracker
from benek import PatternStart
from serit import BandSurface
from sureklilik import LineSupport
from dogrulama import BoundaryTracker
from optik import OpticalCNN
from aqua import Detector, ROOT, Tracker

FILES = {'/geometri.js': ('geometri.js','application/javascript'), '/': ('index.html','text/html'), '/app.js': ('app.js','application/javascript'),
         '/style.css': ('style.css','text/css')}
FILES.update({'/ida': ('ida.html','text/html'), '/ida.css':('ida.css','text/css'),
              '/ida.js':('ida.js','application/javascript'), '/tekne.js':('tekne.js','application/javascript')})
SIZE = 320*288*4
SMALL = 160*192*3


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def reply(self, code, payload, mime='application/json'):
        if not isinstance(payload,bytes):
            payload = json.dumps(payload, allow_nan=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', mime+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; media-src 'self' blob:; frame-ancestors 'none'; object-src 'none'")
        self.send_header('Content-Length',str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == '/kaynak' and self.headers.get('Host') == self.server.host:
            return self.reply(200, {'hdc':getattr(self.server,'live',None) is not None})
        if path == '/favicon.ico':
            return self.reply(204,b'')
        if path not in FILES or self.headers.get('Host') != self.server.host:
            return self.reply(404,{})
        name,mime = FILES[path]
        payload = (ROOT/'web'/name).read_bytes()
        if path=='/' and getattr(self.server,'record',None):
            payload=payload.decode().replace('<main>', '<main><div id="recording">Kayıt açık · Kırpılmış kareler ve uyarılar sunucuya kaydediliyor.</div>').encode()
        if path == '/' and self.server.remote:
            payload = (payload.decode().replace('<html lang="tr">','<html lang="tr" data-remote="1">')
                       .replace('Yerel işlem','Uzak işlem')
                       .replace('Videolar bu cihazda işlenir.', 'Ölçüm alanı uzak sunucuya gönderilir.')
                       .encode())
        self.reply(200,payload,mime)

    def do_POST(self):
        self.connection.settimeout(4)
        if self.path == '/ida':
            return self.process_scenario()
        self.process_frame()

    def process_scenario(self):
        if (self.headers.get('Host') != self.server.host
                or self.headers.get('Origin') != 'http://'+self.server.host):
            return self.reply(403,{})
        from ida import Scenario, Cnn
        try:
            size = int(self.headers.get('Content-Length', 0))
            if not 0 < size < 256:
                raise ValueError()
            cfg = json.loads(self.rfile.read(size))
            closed = cfg.get('closed',False)
            capacity = float(cfg.get('capacity',1.))
            if type(closed) is not bool or not 0 <= capacity <= 2:
                raise ValueError('Pompa ayarı')
            sid = (int(cfg['id']), str(cfg['case']), str(cfg['source']),closed,capacity)
            step = int(cfg['step'])
            with self.server.lock:
                streams = self.server.lab
                if step == 0:
                    if self.server.net is None:
                        self.server.net = Cnn()
                    session = Scenario(*sid[1:3], self.server.net, closed=closed, capacity=capacity)
                    if len(streams) >= 8:
                        streams.pop(next(iter(streams)))
                    streams[sid] = session
                if sid not in streams or step != streams[sid].step+1 or step >= 3000:
                    return self.reply(409,{'error':'Deneyi yeniden başlat'})
                r = streams[sid].tick(self.server.detector, self.server.live)
            return self.reply(200,r)
        except (ValueError, KeyError, TypeError, OverflowError):
            return self.reply(400,{'error':'Deney ayarları geçersiz'})

    def process_frame(self):
        if (self.path != '/frame' or self.headers.get('Host') != self.server.host
                or self.headers.get('Origin') != 'http://'+self.server.host):
            return self.reply(403,{})
        try:
            size = int(self.headers.get('Content-Length',0))
            if size not in (SIZE,SMALL):
                raise ValueError('Görüntü boyutu hatalı')
            cfg = json.loads(self.headers['X-Aqua'])
            span,limit,t = (float(cfg[k]) for k in ('span','limit','t'))
            if not 0 < limit < span <= 200 or not 0 <= t < 1e7:
                raise ValueError('Ölçek ve eşik değerlerini kontrol et')
            source=cfg.get('source','file')
            if source not in ('file','sample','camera'):
                raise ValueError('Kaynak')
            phase = cfg.get('ref','off')
            if phase not in ('off','start','collect','active') or (phase!='off' and source=='sample'):
                raise ValueError('Referans modu')
            method = cfg.get('method', 'v42')
            if method not in ('v42','v5','v51','v57') or (method!='v42' and phase=='off'):
                raise ValueError('Yöntem ve kalibrasyon uyuşmuyor')
            if method == 'v57' and source != 'file':
                raise ValueError('Hızlı başlangıç yalnızca video dosyaları içindir')
            cycles = cfg.get('cycles', False)
            if not isinstance(cycles, bool):
                raise ValueError('Döngü seçimi geçersiz')
            paired = cfg.get('paired', False)
            if not isinstance(paired, bool) or (paired and method not in ('v5','v51','v57')):
                raise ValueError('Çift görüntü modeli için başlangıç referansı gerekli')
            key = (int(cfg['id']),span,limit,source,method,cycles,paired)
            raw = np.frombuffer(self.rfile.read(size),dtype=np.uint8)
            rgb = raw.reshape(192,160,3) if size == SMALL else raw.reshape(288,320,4)[:,:,:3]
            with self.server.lock:
                start = time.perf_counter()
                model=self.server.detector
                if paired:
                    if model.mode not in ('cpu', 'tidl8'):
                        raise ValueError('Çift görüntü modeli CPU veya TIDL8 ile çalışır')
                    if getattr(self.server, 'paired', None) is None:
                        try:
                            self.server.paired = PairNet(model.mode)
                        except Exception as exc:
                            raise ReferenceError('Çift görüntü modeli yüklenemedi. Motoru ve dosyaları kontrol et.') from exc
                    model = self.server.paired
                streams = self.server.streams
                if phase != 'off' and not hasattr(model, 'infer'):
                    raise ReferenceError('Referans için CPU veya TIDL motoru seç.')
                if key not in streams:
                    if phase not in ('off', 'start'):
                        raise ReferenceError('Referans oturumu kayboldu. Seçtiğin yöntemle yeniden başla.')
                    if len(streams) >= 16:
                        streams.pop(next(iter(streams)))
                    root = getattr(self.server,'record',None)
                    recorder = Recorder(root,source) if root else None
                    if method in ('v5','v51','v57'):
                        ref = {'v51': PatternStart, 'v57': BandSurface, 'v5': Surface}[method]()
                        tracker = PairTracker(limit) if paired else SurfaceTracker(limit)
                    else:
                        ref = EmptyReference() if phase=='start' else None
                        tracker = BoundaryTracker(limit) if phase=="off" and isinstance(model,OpticalCNN) else Tracker(limit)
                    tracker.forecast_cycles = cycles
                    streams[key] = (tracker,Camera(),recorder,ref,LineSupport(),Diagnostics())
                elif phase == 'start':
                    raise ReferenceError('Yeni bir ölçüm oturumu aç.')
                track,cam,recorder,ref,support,diag = streams[key]
                clock = time.monotonic()
                problem = cam.check(rgb,clock) if source=='camera' else ''
                collecting = phase in ('start','collect')
                if (phase=='off') != (ref is None) or (ref and ref.ready == collecting):
                    raise ReferenceError('Referans aşaması uyuşmuyor. Baştan başla.')
                if ref and problem and (collecting or not cam.is_frozen):
                    streams.pop(key)
                    raise ReferenceError(problem+' · Referans iptal edildi.')
                if problem:
                    r = dict(t=t,cm=None,state='unseen',note=problem,speed=None,eta=None,score=0.,ref=phase)
                elif collecting:
                    try:
                        n = ref.add(rgb,t)
                    except ReferenceError:
                        streams.pop(key)
                        raise
                    # Calibration is outside the measurement history and event tracker.
                    r = Tracker(limit).update(t,None,0.,'Üst desen kontrol ediliyor' if method=='v51' else 'Boş kap referansı alınıyor')
                    r.update(ref='active' if ref.ready else 'collect', calibration=n)
                else:
                    if ref:
                        if not 14 <= float(rgb[::4,::4].mean()) <= 249:
                            raise ReferenceError('Işık uygun değil. Referansı yenile.')
                        obs = ref.measure(model,rgb,span,t)
                    else:
                        if hasattr(model,'infer'):
                            model.explain_panel=True
                        obs = (None,0.,problem) if problem else model.measure(rgb,span)
                    r = (track.observe(t,obs,rgb,span,ref.info) if paired
                         else track.update(t,*obs))
                    r.update(ref=phase)
                r['method'] = method if ref else 'standard'
                if method in ('v5','v51','v57') and not collecting and not problem:
                    r['surface'] = ref.info
                    if not paired:
                        r['ek_cm'] = support.observe(rgb,r,span,t,ref.info)
                if not collecting:
                    if source=='camera':
                        if not hasattr(cam,'projection'):
                            cam.projection=Conditional()
                        r['advisory']=cam.projection.update(clock,r.get('cm'),limit,cam.since if cam.is_frozen else None)
                    if paired and not problem:
                        r['kanit']={'oylar':ref.info.get('oylar',[])}
                    elif not ref and not problem:
                        r['kanit']=getattr(model,'evidence',{})
                    diag.update(r,track,span,limit,rgb,paired)
                r.update(ms=round((time.perf_counter()-start)*1000,2),
                         cnn_ms=None if problem or collecting else model.ms,motor=model.mode,
                         health=problem,bytes=size)
                r['paired'] = paired
                if paired:
                    r['pair_calls'] = model.calls
                r['conditional'] = track.conditional
                r['latched'] = track.latch
                live = getattr(self.server,'live',None)
                if live is not None:
                    from ida import assess
                    r['air'] = live.get(time.monotonic())
                    # Kamera ve O1 sensörü farklı yerlerde olabilir.
                    r['risk'] = assess(r, r['air'], ({'camera':'kamera','file':'kayit','sample':'yapay'}[source], 'canli'))
                feed = getattr(self.server, 'feed', None)
                if feed and not collecting:
                    feed.write(key[0], source, limit, r, track.conditional, track.latch)
                if recorder:
                    recorder.append(rgb,cfg,r)
                    r['kayit']=recorder.path.name
                if self.server.verbose:
                    print(f"{source} | {model.mode} | {r['ms']:.2f} ms | {r['cm']} cm | {r['note']} | {r['eta']} sn",flush=True)
            return self.reply(200,r)
        except ReferenceError as exc:
            return self.reply(409,{'error':str(exc)})
        except OSError:
            return self.reply(500,{'error':'Yerel kayıt yazılamadı. Disk alanını kontrol et.'})
        except (KeyError,ValueError,TypeError,OverflowError):
            return self.reply(400,{'error':'Ölçüm ayarlarını kontrol et.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--uzak', action='store_true', help='SSH tüneli için aktarım bilgisini göster')
    parser.add_argument('--open', action='store_true')
    parser.add_argument('--log',action='store_true')
    parser.add_argument('--kaydet',type=Path,metavar='DIZIN',help='Kırpılmış panel görüntülerini ve alarm geçmişini sakla')
    parser.add_argument('--telemetri', type=Path, metavar='YENI_DOSYA',
                        help='Görüntüsüz yerel JSONL akışı oluştur')
    parser.add_argument('--ida',action='store_true',help='3D paneli aç')
    parser.add_argument('--hdc', action='store_true', help='HDC2010 sensöründen canlı ortam takibi')
    args = parser.parse_args()
    if args.kaydet:args.kaydet.mkdir(mode=0o700,parents=True,exist_ok=True)
    with ExitStack() as stack, HTTPServer(('127.0.0.1',args.port),Handler) as app:
        if args.telemetri:
            app.feed = Feed(stack.enter_context(args.telemetri.open('x', encoding='utf-8')))
        app.record=args.kaydet
        app.remote = args.uzak
        app.verbose = args.log
        app.host = '127.0.0.1:'+str(app.server_port)
        app.detector = Detector()
        app.lock = threading.Lock()
        app.streams = {}
        app.lab, app.net, app.live = {}, None, None
        if args.hdc:
            from ida import Live
            app.live = Live()
            worker = threading.Thread(target=app.live.run, daemon=True)
            worker.start()
            stack.callback(worker.join, 2)
            stack.callback(app.live.stop.set)
        url = 'http://'+app.host+'/'
        if args.ida:
            url += 'ida'
        print('Bahrirota AQUA',url,'  |  Çıkış: Ctrl+C',flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            app.serve_forever()
        except KeyboardInterrupt:
            pass
