"""Ucus programi: odagi kilitler, kamerayi hemen kaydeder, ayni goruntude tespit calistirir.
Oncelik: kayit > tespit > yayin. Kamerayi yalnizca bu programin ffmpeg'i acar."""
import glob
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BURASI = os.path.dirname(os.path.abspath(__file__))

# Tam hizli canli goruntu (8081): kameranin JPEG'i oldugu gibi (cozme/sikistirma yok, islemciye yuk yok),
# kutular tarayicida ciziliyor. Tespit kendi hizinda calisir, goruntu 30 fps akar.
CANLI = {"jpeg": None, "kutu": [], "t": 0.0, "fps": 0.0}
canli_kosul = threading.Condition()
SAYFA = b"""<!doctype html><meta name=viewport content="width=device-width"><title>IHA canli</title>
<body style="margin:0;background:#000;color:#0f0;font:16px monospace">
<div id=b style="position:fixed;top:4px;left:6px;z-index:2"></div>
<div style="position:relative;width:100vw"><img id=i src="/v" style="width:100%;display:block">
<canvas id=c style="position:absolute;left:0;top:0;width:100%;height:100%"></canvas></div>
<script>
const c=document.getElementById('c'),x=c.getContext('2d'),i=document.getElementById('i'),b=document.getElementById('b');
async function d(){try{const r=await(await fetch('/k',{cache:'no-store'})).json();
c.width=r.w;c.height=r.h;x.clearRect(0,0,r.w,r.h);x.lineWidth=4;x.strokeStyle='red';x.fillStyle='red';x.font='bold 28px monospace';
if(r.yas<1.0)for(const k of r.kutu){x.strokeRect(k[0],k[1],k[2]-k[0],k[3]-k[1]);x.fillText('IHA '+k[4].toFixed(2),k[0],Math.max(28,k[1]-8));}
b.textContent='tespit '+r.fps.toFixed(1)+' fps | '+r.kutu.length+' IHA';}catch(e){b.textContent='baglanti bekleniyor';}setTimeout(d,80);}
i.onerror=()=>setTimeout(()=>{i.src='/v?'+Date.now()},1000);d();
</script>"""


class Canli(BaseHTTPRequestHandler):
    genislik, yukseklik = 1280, 720

    def do_GET(self):
        if self.path.startswith("/k"):
            v = json.dumps({"kutu": CANLI["kutu"], "yas": time.monotonic() - CANLI["t"], "fps": CANLI["fps"],
                            "w": self.genislik, "h": self.yukseklik}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(v))); self.end_headers(); self.wfile.write(v); return
        if self.path.startswith("/v"):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=k"); self.end_headers()
            try:
                while True:
                    with canli_kosul:
                        canli_kosul.wait(2)
                        j = CANLI["jpeg"]
                    if j:
                        self.wfile.write(b"--k\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(j) + j + b"\r\n")
            except OSError:
                pass
            return
        self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(SAYFA))); self.end_headers(); self.wfile.write(SAYFA)

    def log_message(self, *a):
        pass
VARSAYILAN = {
    "kamera": "/dev/v4l/by-id/*C920*video-index0",
    "genislik": 1280, "yukseklik": 720, "fps": 30,
    "odak": 0,                # C920'de 0 = en uzak; odak_bul.py gunceller
    "pozlama": None,          # None = otomatik; or. 50 = 5 ms
    "kayit_klasoru": "/home/gemstone/kayitlar",
    "parca_sn": 30, "en_cok_dk": 30, "en_az_bos_gb": 3,
    "tespit": True, "esik": 0.35,
    "model": BURASI + "/model/model.onnx", "artifacts": BURASI + "/model/artifacts",
    "yayin_port": 8080, "yayin_fps": 5, "yayin_kalite": 50, "yayin_yuk_siniri": 3.5,
    "ffmpeg": ["ffmpeg"],
}


def gunluk(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ayar_oku():
    a = dict(VARSAYILAN)
    yol = os.environ.get("UCUS_AYAR", BURASI + "/ayar.json")
    if os.path.exists(yol):
        with open(yol, encoding="utf-8") as f:
            a.update(json.load(f))
    return a


def kamera_bekle(desen):
    bildirildi = False
    while True:
        y = sorted(glob.glob(desen))
        if y:
            return y[0]
        if not bildirildi:
            gunluk("kamera bekleniyor:", desen)
            bildirildi = True
        time.sleep(0.5)


def v4l2(cihaz, *a):
    r = subprocess.run(["v4l2-ctl", "-d", cihaz, *a], capture_output=True, text=True)
    return r.returncode == 0, (r.stdout + r.stderr).strip()


def kamera_ayarla(cihaz, ayar):
    """Otomatik odagi kapatir, odagi sabitler ve geri okuyarak dogrular."""
    v4l2(cihaz, "-c", "focus_automatic_continuous=0")
    v4l2(cihaz, "-c", "focus_absolute=%d" % ayar["odak"])
    v4l2(cihaz, "-c", "exposure_dynamic_framerate=0")  # karanlikta fps dusurmesin
    if ayar["pozlama"]:
        v4l2(cihaz, "-c", "auto_exposure=1")
        v4l2(cihaz, "-c", "exposure_time_absolute=%d" % ayar["pozlama"])
    _, c = v4l2(cihaz, "-C", "focus_automatic_continuous,focus_absolute")
    tamam = "focus_automatic_continuous: 0" in c and "focus_absolute: %d" % ayar["odak"] in c
    gunluk("odak", "KILITLI" if tamam else "KILITLENEMEDI", "|", c.replace("\n", ", "))
    return tamam


class Tespitci(threading.Thread):
    """En son kareyi tespit surecine verir; surec cokerse en cok 3 kez yeniden baslatir."""

    def __init__(self, ayar, jsonl):
        super().__init__(daemon=True)
        self.ayar, self.jsonl = ayar, jsonl
        self.kosul, self.son, self.sayi = threading.Condition(), None, 0

    def ver(self, no, jpeg):
        with self.kosul:
            self.son = (no, jpeg)  # eski kare atilir, kuyruk birikmez
            self.kosul.notify()

    def run(self):
        for deneme in range(4):
            try:
                self.calis()
            except Exception as e:
                gunluk("tespit hatasi:", repr(e))
            gunluk("tespit durdu (deneme %d/4); KAYIT DEVAM EDIYOR" % (deneme + 1))
            time.sleep(3)

    def calis(self):
        p = subprocess.Popen([sys.executable, BURASI + "/tespit.py", json.dumps(self.ayar)],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=BURASI)
        try:
            satir = p.stdout.readline()
            if not satir:
                return
            gunluk("tespit hazir:", satir.decode().strip())
            while True:
                with self.kosul:
                    while self.son is None:
                        self.kosul.wait()
                    (no, jpeg), self.son = self.son, None
                p.stdin.write(struct.pack("<II", no, len(jpeg)) + jpeg)
                p.stdin.flush()
                satir = p.stdout.readline()
                if not satir:
                    return
                self.jsonl.write(satir.decode().strip() + "\n")
                self.jsonl.flush()
                self.sayi += 1
                try:
                    s = json.loads(satir)
                    if "kutular" in s:
                        t = time.monotonic()
                        CANLI["fps"] = 0.9 * CANLI["fps"] + 0.1 / max(t - CANLI["t"], 1e-3)
                        CANLI["kutu"], CANLI["t"] = s["kutular"], t
                except ValueError:
                    pass
        finally:
            p.kill()
            p.wait()


def jpegler(akis):
    """MJPEG akisini tek tek JPEG'lere ayirir."""
    tampon = bytearray()
    while True:
        parca = akis.read1(1 << 18)
        if not parca:
            return
        tampon += parca
        while True:
            b = tampon.find(b"\xff\xd8")
            s = tampon.find(b"\xff\xd9", b + 2) if b >= 0 else -1
            if s < 0:
                break
            yield bytes(tampon[b:s + 2])
            del tampon[:s + 2]


def acilis_kimligi():
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            return f.read()[:8]
    except OSError:
        return "pc"


def main():
    ayar = ayar_oku()
    bos = lambda: shutil.disk_usage(ayar["kayit_klasoru"]).free / 1e9
    os.makedirs(ayar["kayit_klasoru"], exist_ok=True)
    kayit, disk_bitti = bos() >= ayar["en_az_bos_gb"], False
    if not kayit:
        gunluk("DISK DOLU: %.1f GB bos, KAYIT YOK, yalniz tespit calisacak" % bos())
    cihaz = kamera_bekle(ayar["kamera"])
    odak_tamam = kamera_ayarla(cihaz, ayar)

    # Saat karta internet gelmeden yanlis olabilir; acilis kimligi klasoru benzersiz yapar.
    klasor = os.path.join(ayar["kayit_klasoru"], "%s_%s" % (time.strftime("%Y%m%d-%H%M%S"), acilis_kimligi()))
    os.makedirs(klasor)
    with open(klasor + "/bilgi.json", "w", encoding="utf-8") as f:
        json.dump({"odak_kilitli": odak_tamam, **ayar}, f, indent=1, ensure_ascii=False)

    sure = ["-t", str(ayar["en_cok_dk"] * 60)] if kayit else []
    dosya = ["-map", "0:v", "-c", "copy", *sure, "-f", "segment", "-segment_time", str(ayar["parca_sn"]),
             "-reset_timestamps", "1", klasor + "/%04d.mkv"] if kayit else []
    ff = subprocess.Popen(
        [*ayar["ffmpeg"], "-hide_banner", "-loglevel", "warning", "-nostdin",
         "-f", "v4l2", "-input_format", "mjpeg",
         "-video_size", "%dx%d" % (ayar["genislik"], ayar["yukseklik"]), "-framerate", str(ayar["fps"]), "-i", cihaz,
         *dosya, "-map", "0:v", "-c", "copy", *sure, "-f", "mjpeg", "pipe:1"],
        stdout=subprocess.PIPE)
    signal.signal(signal.SIGTERM, lambda *_: ff.terminate())
    signal.signal(signal.SIGINT, lambda *_: ff.terminate())
    gunluk("KAYIT BASLADI:" if kayit else "KAYITSIZ BASLADI:", klasor)
    # Bazi kameralar yayin baslarken odagi sifirlar: 3 sn sonra yeniden uygula ve dogrula
    zaman = threading.Timer(3, kamera_ayarla, (cihaz, ayar))
    zaman.daemon = True
    zaman.start()

    jsonl = open(klasor + "/tespit.jsonl", "a", encoding="utf-8")
    tespitci = None
    if ayar["tespit"]:
        tespitci = Tespitci(ayar, jsonl)
        tespitci.start()

    if ayar.get("canli_port", 8081):
        try:
            Canli.genislik, Canli.yukseklik = ayar["genislik"], ayar["yukseklik"]
            srv = ThreadingHTTPServer(("0.0.0.0", ayar.get("canli_port", 8081)), Canli)
            srv.daemon_threads = True
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            gunluk("canli 30 fps goruntu: port", ayar.get("canli_port", 8081))
        except OSError as e:
            gunluk("canli goruntu acilamadi:", repr(e))

    no, son_no, son_t, son_tespit = 0, 0, time.monotonic(), 0
    for jpeg in jpegler(ff.stdout):  # boru her zaman bosaltilir: yavas tespit kaydi tikamaz
        with canli_kosul:
            CANLI["jpeg"] = jpeg
            canli_kosul.notify_all()
        if tespitci:
            tespitci.ver(no, jpeg)
        no += 1
        simdi = time.monotonic()
        if simdi - son_t >= 5:
            ts = tespitci.sayi if tespitci else 0
            gunluk("kamera %.1f fps | tespit %.1f fps | bos %.1f GB" % (
                (no - son_no) / (simdi - son_t), (ts - son_tespit) / (simdi - son_t), bos()))
            son_no, son_t, son_tespit = no, simdi, ts
            if kayit and not disk_bitti and bos() < ayar["en_az_bos_gb"]:
                gunluk("disk siniri, kayit kapatiliyor; servis kayitsiz yeniden baslayacak")
                disk_bitti = True
                ff.terminate()
    kod = ff.wait()
    gunluk("KAYIT BITTI: %d kare" % no)
    # Hic kare gelmediyse (kamera hatasi) servis yeniden baslatsin
    # Disk bittiyse de 1: servis yeniden baslar ve kayitsiz tespite gecer
    return 1 if disk_bitti or (no == 0 and kod != 0) else 0


if __name__ == "__main__":
    sys.exit(main())
