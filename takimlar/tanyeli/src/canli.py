"""Yer testi ekrani: kamerayi akici gosterir, tespitleri ustune cizer. Kayit YAPMAZ, ucusta kullanilmaz (ucus.py kullanilir).
  cd /opt/ucus && python3 canli.py [SANIYE=600] [ADRES=192.168.7.2]      tarayicida http://192.168.7.2:8090"""
import glob
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sure = int(sys.argv[1]) if len(sys.argv) > 1 else 600
adres = sys.argv[2] if len(sys.argv) > 2 else "192.168.7.2"
kosul, son, bilgi = threading.Condition(), [0, b""], {"kamera": 0.0, "tespit": 0.0, "ms": 0, "donanim": "yukleniyor", "kutular": []}
SAYFA = """<!doctype html><meta charset=utf-8><title>Gemstone canli</title><style>body{margin:0;background:#111;color:#eee;font:16px sans-serif}
#k{position:relative;width:100%;max-width:1280px}img{width:100%;display:block}.b{position:absolute;border:2px solid #f33;color:#f33;font-weight:700}
p{margin:8px 12px}</style><p id=y>baglaniyor</p><div id=k><img id=i></div><script>
// Kareler tek tek istenir: biri bozuk gelir ya da baglanti koparsa son iyi kare ekranda kalir, yeniden denenir
async function kare(){let u;try{const r=await fetch('/k?'+Date.now(),{signal:AbortSignal.timeout(4000)});u=URL.createObjectURL(await r.blob());
const n=new Image();n.src=u;await n.decode();const e=i.src;i.src=u;if(e)setTimeout(()=>URL.revokeObjectURL(e),500);setTimeout(kare,20)}
catch(e){if(u)URL.revokeObjectURL(u);setTimeout(kare,300)}}
kare();
setInterval(async()=>{let d;try{d=await(await fetch('/d')).json()}catch(e){y.textContent='baglanti yok';return}
y.textContent=`Kamera ${d.kamera.toFixed(1)} fps | Tespit ${d.tespit.toFixed(1)} fps (${d.donanim}, ${d.ms} ms) | Bulunan IHA: ${d.kutular.length}`;
document.querySelectorAll('.b').forEach(e=>e.remove());for(const[a,b,c,e,p]of d.kutular){const q=document.createElement('div');q.className='b';
q.style.cssText=`left:${a/12.8}%;top:${b/7.2}%;width:${(c-a)/12.8}%;height:${(e-b)/7.2}%`;q.textContent='IHA '+p.toFixed(2);k.append(q)}},300)</script>"""


def kamera():
    c = glob.glob("/dev/v4l/by-id/*C920*video-index0")[0]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-f", "v4l2", "-input_format", "mjpeg", "-video_size", "1280x720", "-framerate", "30",
                          "-i", c, "-c", "copy", "-f", "mjpeg", "pipe:1"], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    b, t, n = b"", time.monotonic(), 0
    while True:
        d = p.stdout.read1(262144)
        if not d:
            break
        b += d
        while True:
            j = b.find(b"\xff\xd9")
            if j < 0:
                break
            kare, b = b[b.find(b"\xff\xd8"):j + 2], b[j + 2:]
            n += 1
            with kosul:
                son[0], son[1] = son[0] + 1, kare
                kosul.notify_all()
        if time.monotonic() - t > 2:
            bilgi["kamera"], t, n = n / (time.monotonic() - t), time.monotonic(), 0


def tespit():
    import cv2
    import numpy as np
    import ucus
    from model_calistir import Model
    a = ucus.ayar_oku()
    cv2.setNumThreads(2)
    m = Model(a["model"], a["artifacts"])
    bilgi["donanim"] = m.donanim
    no = 0
    while True:
        with kosul:
            kosul.wait_for(lambda: son[0] != no)
            no, j = son
        t = time.monotonic()
        k = cv2.imdecode(np.frombuffer(j, np.uint8), 1)
        if k is None:
            continue
        bilgi["kutular"] = m.bul(k, a["esik"])
        s = time.monotonic() - t
        bilgi["ms"], bilgi["tespit"] = round(s * 1000), 1 / s


class Sunucu(BaseHTTPRequestHandler):
    def yaz(self, tur, veri):
        self.send_response(200)
        self.send_header("Content-Type", tur)
        self.send_header("Content-Length", str(len(veri)))
        self.end_headers()
        self.wfile.write(veri)

    def do_GET(self):
        if self.path == "/d":
            return self.yaz("application/json", json.dumps(bilgi).encode())
        if self.path.startswith("/k"):
            return self.yaz("image/jpeg", son[1])
        if self.path != "/v":
            return self.yaz("text/html; charset=utf-8", SAYFA.encode())
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=k")
        self.end_headers()
        no = 0
        try:
            while True:
                with kosul:
                    kosul.wait_for(lambda: son[0] != no)
                    no, j = son
                self.wfile.write(b"--k\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(j) + j + b"\r\n")
        except OSError:
            pass

    def log_message(self, *a):
        pass


srv = ThreadingHTTPServer((adres, 8090), Sunucu)
srv.daemon_threads = True
for f in (srv.serve_forever, kamera, tespit):
    threading.Thread(target=f, daemon=True).start()
time.sleep(sure)
subprocess.run(["pkill", "-P", str(__import__("os").getpid())])
