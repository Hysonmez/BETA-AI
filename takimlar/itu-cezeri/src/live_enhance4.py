#!/usr/bin/env python3
"""live_enhance3.py: kameradan kare al, TIDL ile egri haritasini cikar, LUT ile uygula, yan yana yayinla.

live_stream.py ile AYNI klasorde calisir. live_enhance2.py'ye gore farklar:
  * 3 asamali boru hatti (hazirlik -> TIDL -> LUT+kodlama) ayri is parcaciklarinda calisir;
    FPS toplamin degil, en yavas asamanin hizi olur.
  * r haritasi KUCUK boyutta (modelin cikis boyutunda) nicemlenir, tam boyuta tamsayi olarak buyutulur.
  * RGB/BGR cevirimi sadece kucuk boyutta yapilir; tam boyutlu kare BGR kalir (tam boyutta cvtColor yok).
  * Cikis JPEG kalitesi varsayilan 75.
  * Kapanista is parcaciklari beklenir ve TIDL oturumu temiz birakilir.
"""
import argparse, gc, os, signal, sys, threading, time
from datetime import datetime
from http import server
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

import live_stream as ls


def build_lut(levels):
    """indeks = r_idx * 256 + piksel (0..255). 8 iterasyonluk egri sonucu, uint8."""
    r = np.linspace(-1.0, 1.0, levels, dtype=np.float32)[:, None]
    y = np.tile((np.arange(256, dtype=np.float32) / 255.0)[None, :], (levels, 1))
    for _ in range(8):
        y = y + r * (y * y - y)
    return (np.clip(y, 0, 1) * 255 + 0.5).astype(np.uint8).ravel()


def curve_float(img_u8, rf):
    """Referans: tam hassasiyetli 8 iterasyon (yalnizca --check icin)."""
    y = img_u8.astype(np.float32) / 255.0
    for _ in range(8):
        t = y * y
        t -= y
        t *= rf
        y += t
    return (np.clip(y, 0, 1) * 255 + 0.5).astype(np.uint8)


class Enhancer:
    def __init__(self, pkt, W, H, levels, jpeg_q, check):
        self.W, self.H, self.LV, self.q = W, H, levels, jpeg_q
        self.check_left = 1 if check else 0
        self.dflag = cv2.IMREAD_REDUCED_COLOR_2      # 1080p kare: yariya indirerek ac
        pkt = os.path.abspath(pkt)
        self.s = ort.InferenceSession(
            os.path.join(pkt, "hib.onnx"),
            providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
            provider_options=[{"artifacts_folder": os.path.join(pkt, "artifacts")}, {}])
        inp = self.s.get_inputs()[0]
        self.name = inp.name
        self.sh, self.sw = inp.shape[2:]
        self.lut = build_lut(levels)
        if levels <= 256:
            self.rdt, self.idt = np.uint8, np.uint16     # r indeksi uint8, birlesik indeks uint16 (<=65535)
        else:
            self.rdt, self.idt = np.uint16, np.int32
        self.s.run(None, {self.name: np.zeros((1, 3, self.sh, self.sw), np.float32)})
        self.t = {"prep": 0.0, "ag": 0.0, "post": 0.0}
        print("[+] model girdisi %dx%d, calisma boyutu %dx%d, r duzeyi %d, cikis JPEG %d" %
              (self.sw, self.sh, W, H, levels, jpeg_q))

    def _ema(self, key, ms):
        v = self.t[key]
        self.t[key] = ms if v == 0.0 else 0.9 * v + 0.1 * ms

    # 1. asama: JPEG ac, 4:3 kirp, calisma boyutuna ve model boyutuna kucult
    def prep(self, jpeg):
        t0 = time.perf_counter()
        im = cv2.imdecode(np.frombuffer(jpeg, np.uint8), self.dflag)
        if im is None:
            return None
        h, w = im.shape[:2]
        tw = int(h * 4 / 3)
        if tw < w:
            x0 = (w - tw) // 2
            im = im[:, x0:x0 + tw]
        img = cv2.resize(im, (self.W, self.H), interpolation=cv2.INTER_AREA)       # BGR uint8
        small = cv2.resize(im, (self.sw, self.sh), interpolation=cv2.INTER_AREA)
        small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)                               # model RGB bekler
        x = np.ascontiguousarray(small.transpose(2, 0, 1)[None], dtype=np.float32)
        x *= 1.0 / 255.0
        self._ema("prep", (time.perf_counter() - t0) * 1000)
        return img, x

    # 2. asama: TIDL ile r haritasi; kucuk boyutta BGR'ye cevir ve nicemle
    def infer(self, item):
        img, x = item
        t0 = time.perf_counter()
        r = self.s.run(None, {self.name: x})[0][0].transpose(1, 2, 0)               # (sh, sw, 3) RGB, [-1, 1]
        self._ema("ag", (time.perf_counter() - t0) * 1000)
        r = np.ascontiguousarray(r[:, :, ::-1])                                      # RGB -> BGR (kare BGR kalir)
        rq = np.clip((r + 1.0) * ((self.LV - 1) / 2.0) + 0.5, 0, self.LV - 1).astype(self.rdt)
        rfl = None
        if self.check_left > 0:
            self.check_left -= 1
            rfl = r.copy()
            print("r araligi: %.3f .. %.3f (beklenen -1..1)" % (float(r.min()), float(r.max())))
        return img, rq, rfl

    # 3. asama: r'yi tam boyuta buyut, tablodan oku, yan yana JPEG kodla
    def post(self, item):
        img, rq, rfl = item
        t0 = time.perf_counter()
        rqf = cv2.resize(rq, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        idx = rqf.astype(self.idt)
        if self.idt == np.uint16:
            idx <<= 8
            idx |= img
        else:
            idx *= 256
            idx += img
        out = self.lut.take(idx)                                                     # (H, W, 3) BGR uint8
        if rfl is not None:
            rf = cv2.resize(rfl, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
            ref = curve_float(img, rf)
            d = np.abs(ref.astype(np.int16) - out.astype(np.int16))
            mse = float(np.mean(d.astype(np.float32) ** 2))
            print("LUT kontrol: maks fark %d, PSNR %.1f dB" %
                  (int(d.max()), 10 * np.log10(255.0 ** 2 / max(mse, 1e-9))))
        ok, buf = cv2.imencode(".jpg", np.hstack([img, out]), [cv2.IMWRITE_JPEG_QUALITY, self.q])
        self._ema("post", (time.perf_counter() - t0) * 1000)
        return buf.tobytes()


def run_stage(fn, box_in, box_out, stop):
    last = None
    while not stop.is_set():
        it = box_in.get(timeout=1.0)
        if it is None or it is last:
            continue
        last = it
        res = fn(it)
        if res is not None:
            box_out.update(res)


class FpsPrinter:
    def __init__(self, enh):
        self.enh, self.n, self.t0 = enh, 0, time.perf_counter()

    def tick(self):
        self.n += 1
        if self.n == 30:
            dt = time.perf_counter() - self.t0
            t = self.enh.t
            print("FPS %.1f | hazirlik %.0f ms | TIDL %.0f ms | tablo+kodlama %.0f ms" %
                  (self.n / dt, t["prep"], t["ag"], t["post"]))
            self.n, self.t0 = 0, time.perf_counter()


PAGE = """<!DOCTYPE html><html><body style="margin:0;background:#121212;color:#eee;font-family:sans-serif;text-align:center">
<p style="font-size:20px;font-weight:bold">Sol: Kamera görüntüsü | Sağ: Model Çıktısı</p>
<img src="/enh" style="max-width:100%"></body></html>""".encode("utf-8")


def make_handler(buf, out_dir):
    class H(server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(PAGE)
            elif self.path == "/enh":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                self.end_headers()
                try:
                    last = None
                    while True:
                        f = buf.get(timeout=5.0)
                        if not f or f is last:
                            continue
                        last = f
                        self.wfile.write(b"--FRAME\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(("Content-Length: %d\r\n\r\n" % len(f)).encode())
                        self.wfile.write(f + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path == "/snapshot" and buf.frame:
                out_dir.mkdir(parents=True, exist_ok=True)
                p = out_dir / ("enh_%s.jpg" % datetime.now().strftime("%Y%m%d_%H%M%S"))
                p.write_bytes(buf.frame)
                ls.fix_ownership(out_dir)
                ls.fix_ownership(p)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(p.name.encode())
            else:
                self.send_response(503)
                self.end_headers()
    return H


def patch_pipeline(pipe, camw, camh, camfps):
    """Kameranin NV12 ciktisini JPEG'e girmeden once donanim olcekleyici ile kucult, istenirse kare hizini dusur."""
    import re
    if not (camw and camh) and not camfps:
        return pipe
    pat = r"(video/x-raw,\s*format=NV12)\s*!\s*jpegenc"
    if not re.search(pat, pipe):
        print("[!] hat 'NV12 ! jpegenc' icermiyor, --camw/--camfps atlandi")
        return pipe
    mid = ""
    if camw and camh:
        mid += f" ! tiovxmultiscaler ! video/x-raw,format=NV12,width={camw},height={camh}"
    if camfps:
        mid += f" ! videorate drop-only=true ! video/x-raw,framerate={camfps}/1"
    pipe = re.sub(pat, lambda m: m.group(1) + mid + " ! jpegenc", pipe, count=1)
    print("[+] kamera hatti degistirildi:", mid.strip(" !"))
    return pipe



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pkt", default="/home/gemstone/paket_hib384")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--sensor", default="imx477")
    p.add_argument("--quality", type=int, default=85, help="kameradan gelen ara JPEG kalitesi")
    p.add_argument("--jpeg", type=int, default=75, help="tarayiciya giden JPEG kalitesi")
    p.add_argument("--workw", type=int, default=640)
    p.add_argument("--workh", type=int, default=480)
    p.add_argument("--rlevels", type=int, default=1024, choices=[256, 1024],
                   help="r nicemleme duzeyi (256: hizli, 1024: daha hassas)")
    p.add_argument("--check", action="store_true", help="ilk karede LUT'u float egriyle karsilastir")
    p.add_argument("-d", "--dir", default="images")
    p.add_argument("--camw", type=int, default=0, help="kamerayi donanim olcekleyiciyle bu genislige kucult (or. 960); 0 = kapali")
    p.add_argument("--camh", type=int, default=0, help="--camw ile birlikte yukseklik (or. 540)")
    p.add_argument("--camfps", type=int, default=0, help="kamera kare hizini bu degere dusur (or. 20); 0 = kapali")
    p.add_argument("--setup", action="store_true")
    a = p.parse_args()

    if a.setup and not ls.run_setup():
        sys.exit(1)
    enh = Enhancer(a.pkt, a.workw, a.workh, a.rlevels, a.jpeg, a.check)   # TIDL kameradan ONCE acilir
    ls.ensure_vscode_auto_preview(a.port)

    pipe = ls.build_pipeline_from_sdk(a.sensor, a.quality)
    if not pipe:
        pipe = ls.build_fallback_pipeline(ls.detect_video_device(), ls.detect_subdev(),
                                          *ls.detect_dcc_files(), 1920, 1080, a.quality)
    pipe = patch_pipeline(pipe, a.camw, a.camh, a.camfps)
    if a.camw:
        enh.dflag = cv2.IMREAD_COLOR                 # kare zaten kucuk: tam ac
    src, boxA, boxB, dst = ls.FrameBuffer(), ls.FrameBuffer(), ls.FrameBuffer(), ls.FrameBuffer()
    stop = threading.Event()
    gst = ls.start_gstreamer_reader(src, stop, pipe)

    fp = FpsPrinter(enh)

    def post_fn(it):
        jpg = enh.post(it)
        fp.tick()
        return jpg

    threads = [
        threading.Thread(target=run_stage, args=(enh.prep, src, boxA, stop), daemon=True),
        threading.Thread(target=run_stage, args=(enh.infer, boxA, boxB, stop), daemon=True),
        threading.Thread(target=run_stage, args=(post_fn, boxB, dst, stop), daemon=True),
    ]
    for t in threads:
        t.start()

    httpd = ls.ThreadedHTTPServer(("0.0.0.0", a.port), make_handler(dst, Path(a.dir)))

    def bye(*_):
        stop.set()
        threading.Thread(target=httpd.shutdown, daemon=True).start()
    signal.signal(signal.SIGINT, bye)
    signal.signal(signal.SIGTERM, bye)

    print("[+] Hazir: http://localhost:%d  (durdurmak icin tek Ctrl+C, komut satiri gelene kadar bekle)" % a.port)
    try:
        httpd.serve_forever()
    finally:
        stop.set()
        if gst.poll() is None:
            gst.terminate()
        httpd.server_close()
        for t in threads:
            t.join(timeout=10)          # calisan kareyi bitirsinler
        enh.s = None                    # TIDL oturumunu temiz birak
        gc.collect()
        print("[*] Kapandi.")


if __name__ == "__main__":
    main()
