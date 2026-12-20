#!/usr/bin/env python3
"""YER gosterimi: kamera (30 FPS) -> tespit -> yon komutu -> servo, hepsi kartta. Ekran: http://192.168.7.2:8090
  python3 gosteri.py                 servolari oynatir (once: sudo systemctl stop ucus)
  python3 gosteri.py --kuru          servosuz
  python3 gosteri.py --video X.mkv   kamera yerine kayit
  python3 gosteri.py --islemci       hizlandiricisiz, yavas (deneme icin)"""
import gc, glob, json, os, shutil, signal, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
BURASI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BURASI, ".."))   # src/model_calistir.py
sys.path.insert(0, "/opt/ucus")
# Model: repodaki model/ (yoksa /opt/ucus/model); MODEL_DIZINI ile degistirilebilir
MODEL_DIZINI = os.environ.get("MODEL_DIZINI") or next((d for d in (os.path.join(BURASI, "..", "..", "model"), "/opt/ucus/model") if os.path.exists(os.path.join(d, "model.onnx"))), "/opt/ucus/model")
import cv2, numpy as np
import yonelme
from model_calistir import Model, coz

KAMERA, G, Y, FPS = "/dev/v4l/by-id/*C920*video-index0", 640, 360, 30
ESIK, EN_AZ_GB = 0.35, 1.0  # bos yer bunun altina inince kayit durur, tespit ve servo surer
kuru = "--kuru" in sys.argv
video = sys.argv[sys.argv.index("--video") + 1] if "--video" in sys.argv else None


class Son:
    """Tek gozlu kutu: yalniz en yeni deger durur, yavas adim kuyruk biriktirmez."""
    def __init__(self): self.k, self.v, self.no = threading.Condition(), None, 0
    def koy(self, v):
        with self.k: self.v, self.no = v, self.no + 1; self.k.notify_all()
    def al(self, no):
        with self.k:
            while not self.k.wait_for(lambda: self.no != no, timeout=0.5):
                if dur.is_set(): sys.exit()     # goruntu hic gelmese de is parcacigi kapanabilsin
            return self.no, self.v


dur = threading.Event()
ham, hazir, ekran, yayin = Son(), Son(), Son(), Son()
durum = {"fps": 0, "kamera": 0, "ms": 0, "gecikme": 0, "kanatcik": 0, "irtifa": 0, "yatis": 0, "hedef": False, "kuru": kuru, "pwm": None, "kayit": False}


class Hiz:
    def __init__(self): self.n, self.t = 0, time.monotonic()
    def say(self, ad):
        self.n += 1; s = time.monotonic() - self.t
        if s >= 1: durum[ad] = round(self.n / s, 1); self.n, self.t = 0, time.monotonic()


def ac():
    if video: return cv2.VideoCapture(video)
    y = glob.glob(KAMERA)
    if not y: return None
    for a in ("focus_automatic_continuous=0", "focus_absolute=0", "exposure_dynamic_framerate=0"):
        subprocess.run(["v4l2-ctl", "-d", y[0], "-c", a], capture_output=True)
    c = cv2.VideoCapture(os.path.realpath(y[0]), cv2.CAP_V4L2)
    c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
    c.set(cv2.CAP_PROP_FRAME_WIDTH, G); c.set(cv2.CAP_PROP_FRAME_HEIGHT, Y); c.set(cv2.CAP_PROP_FPS, FPS)
    return c


def kamera():
    h, sonraki = Hiz(), 0
    while not dur.is_set():
        c = ac()
        while c is not None and not dur.is_set():
            ok, kare = c.read()
            if not ok: break
            if video:
                kare = cv2.resize(kare, (G, Y)); time.sleep(max(0, sonraki - time.monotonic())); sonraki = time.monotonic() + 1 / FPS
            ham.koy((time.monotonic(), kare)); h.say("kamera")
        if c is not None: c.release()
        if not video and not dur.is_set(): print("KAMERA YOK ya da mesgul, yeniden deneniyor", flush=True); time.sleep(1)


def hazirla(model):
    ust, no = (model.h - Y) // 2, 0
    tuval = np.full((model.h, model.w, 3), 114, np.uint8)
    while not dur.is_set():
        no, (t, kare) = ham.al(no)
        tuval[ust:ust + Y] = kare
        hazir.koy((t, kare, cv2.dnn.blobFromImage(tuval, 1 / 255.0, swapRB=True), ust))


class Canli:
    """yonelme.ana'ya dosya yerine dogrudan tespit verir (kutular 1280x720 olceginde)."""
    def __init__(self): self.k, self.l = threading.Lock(), []
    def oku(self):
        with self.k: l, self.l = self.l, []
        return l
    def calis(self, model):
        no, h = 0, Hiz()
        while not dur.is_set():
            no, (t, kare, x, ust) = hazir.al(no)
            b = time.monotonic(); c = model.oturum.run(None, {model.ad: x}); durum["ms"] = round((time.monotonic() - b) * 1000, 1)
            kutular = coz(c, 1.0, 0, ust, kare.shape, ESIK)
            with self.k: self.l.append({"kutular": [[v * 1280 / G for v in q[:4]] + [q[4]] for q in kutular]})
            durum["gecikme"] = round((time.monotonic() - t) * 1000); h.say("fps")
            ekran.koy((kare, kutular))


def bildir(yatis, burun, hedef, k, e, servo):
    durum.update(yatis=round(yatis, 1), burun=round(burun, 1), hedef=hedef, kanatcik=round(k, 2), irtifa=round(e, 2), pwm=servo.cikis if servo else None)


def cizici():
    """Kutulari cizer, bir kez sikistirir; ayni goruntu hem ekrana hem kayda gider."""
    no = 0
    while not dur.is_set():
        no, (kare, kutular) = ekran.al(no)
        for x1, y1, x2, y2, p in kutular:
            cv2.rectangle(kare, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            cv2.putText(kare, "IHA %.2f" % p, (int(x1), max(15, int(y1) - 6)), 0, 0.6, (0, 0, 255), 2)
        yayin.koy(cv2.imencode(".jpg", kare, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())


def kaydet():
    """Ekrandaki goruntuyu 60 sn'lik mkv parcalarina yazar. Hata olursa yalniz kayit durur."""
    kok = "/home/gemstone/kayitlar"
    yol = "%s/gosteri_%s_%s" % (kok, time.strftime("%Y%m%d-%H%M%S"), open("/proc/sys/kernel/random/boot_id").read()[:8])
    bos = lambda: shutil.disk_usage(kok).free / 1e9
    if bos() < EN_AZ_GB: return print("KAYIT YOK: disk dolu", flush=True)
    os.makedirs(yol); st = os.stat(kok); os.chown(yol, st.st_uid, st.st_gid)   # sudo'suz silinebilsin
    # ayri oturum: Ctrl+C ffmpeg'e gitmez, boru kapaninca son parcayi duzgun bitirir
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-use_wallclock_as_timestamps", "1", "-f", "mjpeg", "-i", "pipe:0", "-c", "copy",
                           "-f", "segment", "-segment_time", "60", "-reset_timestamps", "1", yol + "/%04d.mkv"],
                          stdin=subprocess.PIPE, start_new_session=True)
    print("KAYIT:", yol, flush=True); durum["kayit"] = True
    no, bak = 0, 0
    try:
        while True:
            no, j = yayin.al(no); ff.stdin.write(j); ff.stdin.flush()
            if time.monotonic() > bak:
                bak = time.monotonic() + 5
                if bos() < EN_AZ_GB: print("KAYIT DURDU: disk dolu", flush=True); break
    except OSError as e: print("KAYIT DURDU:", e, flush=True)
    durum["kayit"] = False
    try: ff.stdin.close()
    except OSError: pass
    ff.wait()


SAYFA = """<!doctype html><html lang=tr><meta charset=utf-8><title>TANYELİ – canlı tespit</title><style>
body{margin:0;background:#111;color:#eee;font:20px system-ui;text-align:center}img{width:min(100vw,calc((100vh - 40px)*16/9));display:block;margin:auto}</style>
<img src=/v><div id=b></div><script>setInterval(async()=>{const b=document.getElementById('b');try{const s=await(await fetch('/d')).json();
b.textContent=`${s.kayit?'● KAYIT':'kayıt yok'} · tespit ${s.fps} FPS · kamera ${s.kamera} FPS · gecikme ${s.gecikme} ms`+(s.kuru?' · servo kapalı':'')
}catch(e){b.textContent='bağlantı yok'}},300)</script></html>"""


class Sayfa(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/v":
            b = json.dumps(durum).encode() if self.path == "/d" else SAYFA.encode()
            self.send_response(200); self.send_header("Content-Type", "application/json" if self.path == "/d" else "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b); return
        self.send_response(200); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=k"); self.end_headers()
        no = 0
        try:
            while True:
                no, j = yayin.al(no)
                self.wfile.write(b"--k\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(j) + j + b"\r\n")
        except OSError: pass
    def log_message(self, *a): pass


def rapor():
    while True: time.sleep(5); print("   " + json.dumps(durum), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(2)
    model, canli = Model(os.path.join(MODEL_DIZINI, "model.onnx"), None if "--islemci" in sys.argv else os.path.join(MODEL_DIZINI, "artifacts")), Canli()
    print("model:", model.donanim, "| ekran: http://192.168.7.2:8090", flush=True)
    srv = ThreadingHTTPServer(("192.168.7.2", 8090), Sayfa); srv.daemon_threads = True
    isler = []
    for f, a in ((srv.serve_forever, ()), (kamera, ()), (hazirla, (model,)), (cizici, ()), (kaydet, ()), (rapor, ())):
        isler.append(threading.Thread(target=f, args=a, daemon=True)); isler[-1].start()
    cikarim = threading.Thread(target=canli.calis, args=(model,), daemon=True); cikarim.start()
    def kes(*_): raise KeyboardInterrupt
    for sn in (signal.SIGTERM, signal.SIGHUP): signal.signal(sn, kes)
    try: yonelme.ana(kuru, canli, bildir)
    except KeyboardInterrupt: pass
    finally:
        # Cikarim surerken cikmak hizlandiriciyi kilitli birakabilir: once bitir, sonra modeli birak
        for sn in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP): signal.signal(sn, signal.SIG_IGN)
        dur.set(); cikarim.join(10)
        for i in isler[1:4]: i.join(2)      # kamera, hazirla, cizici: OpenCV icindeyken cikilirsa program coker
        if cikarim.is_alive(): print("UYARI: cikarim bitmedi", flush=True)
        else: model.oturum = None; gc.collect(); print("HIZLANDIRICI BIRAKILDI", flush=True)
