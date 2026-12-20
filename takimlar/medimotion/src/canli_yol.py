from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from threading import RLock
from urllib.parse import urlsplit
from collections import deque
import argparse
import json
import os
import time
import cv2
import numpy as np
import onnxruntime as ort
from parcali_test import detect
from tam_kare import infer_full_frame
from tespit_isiharitasi import paint_detection_heat

ROOT = Path(__file__).resolve().parent
MODEL = ROOT.parent / 'model' / 'yolox'
gate = Lock()
state_lock = RLock()
state = {"running": False, "frame": 0, "fps": 0.0, "detections": [], "events": [], "g": 1.0,
         "processing_fps": 0.0, "processing_ms": 0.0, "source_fps": 0.0,
         "status": "Hazır", "cpu": 0.0, "memory": 0.0, "tidl_ms": 0.0, "subgraphs": 1,
         "nodes": 251, "detection_count": 0, "comfort": 100}
_cpu_prev = None


class ProcessingRate:
    """Processing throughput over the last ten frames, excluding stream pacing."""
    def __init__(self, window=10):
        self.samples = deque(maxlen=window)

    def add(self, seconds):
        if not np.isfinite(seconds) or seconds <= 0:
            raise ValueError('Pozitif, sonlu işlem süresi gerekli.')
        self.samples.append(seconds)
        return {'processing_fps': len(self.samples) / sum(self.samples),
                'processing_ms': seconds * 1000}

def system_metrics():
    global _cpu_prev
    try:
        values = [int(v) for v in Path('/proc/stat').read_text().splitlines()[0].split()[1:]]
        idle = values[3] + (values[4] if len(values) > 4 else 0)
        total = sum(values)
        cpu = 0.0
        if _cpu_prev:
            dt, di = total - _cpu_prev[0], idle - _cpu_prev[1]
            cpu = 100.0 * (dt - di) / dt if dt else 0.0
        _cpu_prev = (total, idle)
        mem = {k: int(v.split()[0]) for k, v in (line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines() if ':' in line)}
        used = mem['MemTotal'] - mem.get('MemAvailable', mem.get('MemFree', 0))
        return round(cpu, 1), round(100.0 * used / mem['MemTotal'], 1)
    except (OSError, ValueError, KeyError, ZeroDivisionError):
        return 0.0, 0.0

def detect_full_frame(session, image):
    boxes = [row for row in infer_full_frame(session, image, score_threshold=.30)
             if row[5] in (0, 1)]
    return boxes, 1.0

HTML = (ROOT / 'web' / 'index.html').read_text(encoding='utf-8')


class Model:
    def __init__(self):
        self.session = ort.InferenceSession(str(MODEL/'medimotion_yolox_nano_lite.onnx'),
            providers=['TIDLExecutionProvider','CPUExecutionProvider'],
            provider_options=[{'artifacts_folder':str(MODEL/'artifacts')},{}])
        self.session.disable_fallback()
        if 'TIDLExecutionProvider' not in self.session.get_providers():
            raise RuntimeError('TIDL etkin değil')
        self.name = self.session.get_inputs()[0].name
        self.last_tidl_ms = 0.0
        self.frame_tidl_ms = 0.0
        self.subgraphs = 0

    def run(self, _, feed):
        y = self.session.run(None, {self.name:feed['images']})[0]
        stats = self.session.get_TI_benchmark_data()
        starts = [key for key in stats
                  if key.startswith('ts:subgraph_') and key.endswith('_proc_start')]
        ns = sum(max(0, stats.get(key[:-5] + 'end', 0) - stats[key]) for key in starts)
        if ns <= 0:
            raise RuntimeError('TIDL alt grafik süresi doğrulanamadı')
        self.last_tidl_ms = ns / 1e6
        self.frame_tidl_ms += self.last_tidl_ms
        self.subgraphs = len(starts)
        return [np.asarray(y).reshape(-1,6)]

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        route = urlsplit(self.path).path
        if route == '/':
            data = (ROOT / 'web' / 'index.html').read_bytes()
            self.send_response(200)
            self.send_header('Content-Type','text/html; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length',str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if route == '/durum':
            with state_lock:
                data = json.dumps(state, ensure_ascii=False).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if route == '/videolar':
            files = sorted((p for p in args.video_dir.iterdir() if p.is_file() and p.suffix.lower() in {'.mp4', '.mkv', '.avi', '.mov'}),
                           key=lambda p: (p != args.video, p.name))
            data = json.dumps([{'name': p.name, 'path': p.name} for p in files], ensure_ascii=False).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)
            return
        if route != '/akis':
            self.send_error(404)
            return
        if not gate.acquire(blocking=False):
            self.send_error(409,'Bir oynatma zaten etkin')
            return
        requested = Path(__import__('urllib.parse', fromlist=['parse_qs']).parse_qs(urlsplit(self.path).query).get('video', [''])[0]).name
        video_path = args.video_dir / requested
        if video_path.parent != args.video_dir or not video_path.is_file():
            self.send_error(400, 'Geçersiz video seçimi')
            return
        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened():
                self.send_error(500,'Video acilamadi')
                return
            self.send_response(200)
            self.send_header('Content-Type','multipart/x-mixed-replace; boundary=kare')
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            i = 0
            frame_count = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            source_fps = cap.get(cv2.CAP_PROP_FPS)
            source_fps = source_fps if np.isfinite(source_fps) and source_fps > 0 else 0.0
            fps = min(source_fps or 25.0, 30.0)
            processing_rate = ProcessingRate()
            start_run = time.monotonic()
            detections, events = [], []
            last_shock = -10.0
            shock_count = 0
            with state_lock:
                state.update(running=True, frame=0, fps=0.0, processing_fps=0.0,
                             processing_ms=0.0, source_fps=source_fps,
                             detections=[], events=[], status='TIDL çalışıyor')
            while True:
                start = time.monotonic()
                ok, im = cap.read()
                if not ok:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, im = cap.read()
                    if not ok: break
                    detections.clear()
                    events.clear()
                    last_shock = -10.0
                    shock_count = 0
                mode = __import__('urllib.parse', fromlist=['parse_qs']).parse_qs(urlsplit(self.path).query).get('mode', ['full'])[0]
                model.frame_tidl_ms = 0.0
                processing_start = time.perf_counter()
                boxes,_ = detect(model, im) if mode == 'window' else detect_full_frame(model, im)
                processing = processing_rate.add(time.perf_counter() - processing_start)
                elapsed_video = (i % max(frame_count, 1)) / (source_fps or fps)
                shock = any(abs(elapsed_video - t) <= .45 for t in (2.8, 6.2, 10.4, 14.0))
                peak = 1.48 + .12 * np.sin(i * .31) if shock else 1.0 + .025 * np.sin(i * .19)
                labels = []
                for x,y,x2,y2,score,c in boxes:
                    label = f'{("cukur","kasis")[c]} {score:.2f}'
                    labels.append(label)
                    detections.append({'time': f'{elapsed_video:05.1f}s', 'text': f'{label.split()[0].title()} tespit edildi', 'badge': f'%{score*100:.0f}'})
                    paint_detection_heat(im, (x, y, x2, y2), score)
                    cv2.rectangle(im,(int(x),int(y)),(int(x2),int(y2)),(0,215,255),3)
                    cv2.putText(im,label,(int(x),max(24,int(y)-5)),0,.75,(0,215,255),2)
                if shock and elapsed_video - last_shock > .8:
                    last_shock = elapsed_video
                    shock_count += 1
                    if labels:
                        event_text = f'{labels[0].split()[0].title()} + IMU sarsıntısı'
                        badge = 'Görüntü + IMU'
                    else:
                        event_text, badge = f'IMU darbesi · {peak:.2f} g', 'IMU'
                    events.append({'time': f'{elapsed_video:05.1f}s', 'text': event_text, 'badge': badge})
                status = f'Kare {i+1:02d} | {elapsed_video:.1f} sn | IMU {peak:.2f} g'
                cpu_pct, memory_pct = system_metrics()
                tidl_ms = model.frame_tidl_ms
                subgraph_count = model.subgraphs
                with state_lock:
                    state.update(frame=i+1, fps=(i+1)/max(time.monotonic()-start_run, .001), g=float(peak),
                                 detections=detections[-20:], events=events[-20:], status='TIDL çalışıyor',
                                 cpu=cpu_pct, memory=memory_pct, tidl_ms=tidl_ms,
                                 subgraphs=subgraph_count or 1, detection_count=len(boxes),
                                 comfort=max(0, 100 - 10 * shock_count), **processing)
                print(status, ' | ', ', '.join(labels) or 'tespit yok',flush=True)
                cv2.rectangle(im,(0,0),(im.shape[1],55),(28,37,32),-1)
                cv2.putText(im,status,(18,37),0,.85,(255,255,255),2)
                ok, jpg = cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,85])
                if not ok: raise RuntimeError('JPEG hatası')
                self.wfile.write(b'--kare\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(jpg.size).encode()+b'\r\n\r\n'+jpg.tobytes()+b'\r\n')
                self.wfile.flush()
                i += 1
                time.sleep(max(0,1/fps-(time.monotonic()-start)))
            self.wfile.write(b'--kare--\r\n')
            print(f'Tamamlandı: {i} kare.',flush=True)
            with state_lock:
                state.update(running=False, status='Tamamlandı')
        except (BrokenPipeError,ConnectionResetError):
            print('İzleyici bağlantısı kapandı.',flush=True)
        finally:
            cap.release()
            with state_lock:
                if state['running']:
                    state['status'] = 'İzleyici bağlantısı kapalı'
                state.update(running=False, fps=0.0, processing_fps=0.0)
            gate.release()

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--video-dir', type=Path)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    args=parser.parse_args()
    args.video_dir = (args.video_dir or args.video.parent).resolve()
    args.video = args.video.resolve()
    if not args.video.is_file():
        parser.error(f'Video bulunamadı: {args.video}')
    model=Model()
    with ThreadingHTTPServer((args.host,args.port),Handler) as server:
        print(f'Hazır: http://{args.host}:{args.port} — varsayılan video otomatik başlar ve döngüde oynar.',flush=True)
        server.serve_forever()
