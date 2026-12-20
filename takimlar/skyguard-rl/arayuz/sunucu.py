"""SkyGuard-RL web arayüzü sunucusu (yalnız Python standart kütüphanesi + mevcut paketler).

Başlatma: takım klasöründe ./arayuz.sh   (TIDL için: sudo ./arayuz.sh)
Adres   : http://192.168.7.2:8080/

Uç noktalar
  GET  /                     arayüz
  GET  /video.mjpg           işlenmiş görüntü (MJPEG)
  GET  /olaylar              SSE: durum (~4 Hz), sensör (okundukça), imu, olay günlüğü
  GET  /api/kaynaklar        kameralar, örnek videolar, yüklenen videolar
  GET  /api/donanim          donanım özeti
  GET  /api/kayitlar         kayıt dosyaları
  POST /api/baslat           {"tur": "kamera"|"ornek"|"yuklenen", "kimlik": ..., "dongu": bool}
  POST /api/durdur
  POST /api/ayar             {"esik": 0.35, "takip": true, "hizli": false}
  POST /api/kayit            {"acik": true|false}
  POST /api/yukle            gövde = dosya, başlık X-Dosya-Adi (URL kodlu)
  GET  /indir/<dosya>        kayıt indir
"""

from __future__ import annotations

import argparse
import json
import math
import mimetypes
import os
import pwd
import re
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

BURASI = Path(__file__).resolve().parent
KOK = BURASI.parent
sys.path.insert(0, str(BURASI))
sys.path.insert(0, str(KOK / "src" / "skyguard"))

import donanim  # noqa: E402

VIDEO_UZANTI = {".mp4", ".avi", ".mov"}
EN_BUYUK_YUKLEME = 2 * 1024 ** 3
STATIK = BURASI / "statik"
# Kartta yüklü, çevrimdışı sunulan yazı tipleri (DejaVu: Bitstream Vera lisansı; URW: AGPL + yazı tipi istisnası)
YAZI_TIPLERI = {
    "mono.ttf": ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"],
    "mono-kalin.ttf": ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"],
    "dar.otf": ["/usr/share/fonts/opentype/urw-base35/NimbusSansNarrow-Regular.otf"],
    "dar-kalin.otf": ["/usr/share/fonts/opentype/urw-base35/NimbusSansNarrow-Bold.otf"],
}


def ornek_dizinleri() -> list[Path]:
    d = [BURASI / "ornekler"]
    kullanici = os.environ.get("SUDO_USER")
    if kullanici:
        try:
            d.append(Path(pwd.getpwnam(kullanici).pw_dir) / "Videos")
        except KeyError:
            pass
    d.append(Path.home() / "Videos")
    d += sorted(Path("/home").glob("*/Videos"))
    gorulen, sonuc = set(), []
    for x in d:
        r = x.resolve()
        if r not in gorulen:
            gorulen.add(r)
            sonuc.append(x)
    return sonuc


def videolar(dizinler: list[Path]) -> list[dict]:
    sonuc, gorulen = [], set()
    for d in dizinler:
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in VIDEO_UZANTI and p.is_file() and p.resolve() not in gorulen:
                gorulen.add(p.resolve())
                sonuc.append({"kimlik": str(p), "ad": p.name, "dizin": str(d), "boyut": p.stat().st_size})
    return sonuc


def guvenli_ad(ad: str) -> str:
    ad = Path(ad.replace("\\", "/")).name
    govde, uzanti = os.path.splitext(ad)
    govde = re.sub(r"[^A-Za-z0-9._-]+", "_", govde).strip("._") or "video"
    return govde[:80] + uzanti.lower()


class Uygulama:
    def __init__(self, motor, sensorler, yukleme_dizini: Path, kok_sysfs: str = "/"):
        self.motor = motor
        self.sensorler = sensorler
        self.yukleme_dizini = Path(yukleme_dizini)
        self.yukleme_dizini.mkdir(parents=True, exist_ok=True)
        self.kok_sysfs = kok_sysfs
        self.komut = threading.Lock()

    def kaynaklar(self) -> dict:
        kam = donanim.kameralar(self.kok_sysfs)
        return {
            "kameralar": [k for k in kam if k["yakalama"]],
            "kamera_olmayan": [k for k in kam if not k["yakalama"]],
            "ornekler": videolar(ornek_dizinleri()),
            "yuklenenler": videolar([self.yukleme_dizini]),
        }

    def baslat(self, istek: dict) -> tuple[int, dict]:
        tur, kimlik = istek.get("tur"), str(istek.get("kimlik", ""))
        dongu = bool(istek.get("dongu", False))
        if tur == "kamera":
            gecerli = {k["kaynak"]: k for k in donanim.kameralar(self.kok_sysfs) if k["yakalama"]}
            if kimlik not in gecerli:
                return 404, {"hata": "Kamera algılanmadı ya da bağlantısı kesildi", "kimlik": kimlik}
            self.motor.baslat(kimlik, f"kamera {gecerli[kimlik]['ad']}")
        elif tur in ("ornek", "yuklenen"):
            liste = videolar(ornek_dizinleri() if tur == "ornek" else [self.yukleme_dizini])
            yol = next((v["kimlik"] for v in liste if v["kimlik"] == kimlik), None)
            if yol is None:
                return 404, {"hata": "Video bulunamadı", "kimlik": kimlik}
            self.motor.baslat(yol, Path(yol).name, dongu=dongu)
        else:
            return 400, {"hata": "Bilinmeyen kaynak türü"}
        return 200, {"tamam": True}


def isleyici_sinifi(app: Uygulama):
    motor = app.motor

    class Isleyici(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "SkyGuardRL"

        def log_message(self, *a):
            pass

        # ---------------------------------------------------- yardımcılar
        def _gonder(self, kod: int, govde: bytes, tur: str, ek: dict | None = None):
            self.send_response(kod)
            self.send_header("Content-Type", tur)
            self.send_header("Content-Length", str(len(govde)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (ek or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(govde)

        def _json(self, kod: int, veri):
            self._gonder(kod, json.dumps(veri, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def _govde_json(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > 65536:
                return {}
            try:
                veri = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(veri, dict):
                    raise ValueError("Geçersiz istek")
                return veri
            except json.JSONDecodeError:
                raise ValueError("Geçersiz JSON")

        def _dosya(self, yol: Path, indir: bool = False):
            if not yol.is_file():
                return self.send_error(404)
            tur = mimetypes.guess_type(yol.name)[0] or "application/octet-stream"
            if yol.suffix in (".css", ".js", ".html", ".csv"):
                tur += "; charset=utf-8"
            boyut = yol.stat().st_size
            self.send_response(200)
            self.send_header("Content-Type", tur)
            self.send_header("Content-Length", str(boyut))
            if indir:
                self.send_header("Content-Disposition", f'attachment; filename="{yol.name}"')
            self.send_header("Cache-Control", "no-cache" if yol.suffix in (".html", ".js", ".css") else "max-age=86400")
            self.end_headers()
            with open(yol, "rb") as f:
                while True:
                    parca = f.read(1 << 16)
                    if not parca:
                        break
                    self.wfile.write(parca)

        # ---------------------------------------------------- GET
        def do_GET(self):
            yol = urlparse(self.path).path
            try:
                if yol in ("/", "/index.html"):
                    return self._dosya(STATIK / "index.html")
                if yol.startswith("/statik/"):
                    ad = Path(unquote(yol[len("/statik/"):])).name
                    return self._dosya(STATIK / ad)
                if yol.startswith("/yazitipi/"):
                    ad = yol.rsplit("/", 1)[1]
                    for aday in YAZI_TIPLERI.get(ad, []):
                        if os.path.isfile(aday):
                            return self._dosya(Path(aday))
                    return self.send_error(404)
                if yol == "/onizleme.jpg":
                    from urllib.parse import parse_qs
                    import cv2
                    secim = parse_qs(urlparse(self.path).query).get("video", [""])[0]
                    liste = videolar(ornek_dizinleri() + [app.yukleme_dizini])
                    if not any(v["kimlik"] == secim for v in liste):
                        return self.send_error(404)
                    cap = cv2.VideoCapture(secim, cv2.CAP_FFMPEG)
                    try:
                        ok, kare = cap.read()
                    finally:
                        cap.release()
                    if not ok:
                        return self.send_error(415)
                    return self._gonder(200, cv2.imencode(".jpg", kare)[1].tobytes(), "image/jpeg")
                if yol == "/video.mjpg":
                    return self._mjpeg()
                if yol == "/kare.jpg":
                    j = motor.tek_kare()
                    if j is None:
                        return self._json(404, {"hata": "Henüz işlenmiş kare yok"})
                    return self._gonder(200, j, "image/jpeg")
                if yol == "/olaylar":
                    return self._sse()
                if yol == "/api/kaynaklar":
                    return self._json(200, app.kaynaklar())
                if yol == "/api/donanim":
                    return self._json(200, app.sensorler.ozet())
                if yol == "/api/durum":
                    return self._json(200, motor.durum_json())
                if yol == "/api/kayitlar":
                    return self._json(200, motor.kayitlar())
                if yol.startswith("/indir/"):
                    ad = Path(unquote(yol[len("/indir/"):])).name
                    hedef = (motor.kayit_dizini / ad).resolve()
                    if hedef.parent != motor.kayit_dizini.resolve() or ad not in {k["ad"] for k in motor.kayitlar()}:
                        return self.send_error(404)
                    return self._dosya(hedef, indir=True)
                self.send_error(404)
            except (BrokenPipeError, ConnectionResetError):
                pass

        do_HEAD = do_GET

        def _mjpeg(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            with motor.kilit:
                motor.izleyici += 1
            no = -1
            try:
                while True:
                    no, j = motor.jpeg_bekle(no, 2.0)
                    if motor.durum in ("bekliyor", "hata"):
                        return
                    if j is None:
                        if motor.durum == "bitti":
                            return
                        continue
                    self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(j)).encode() + b"\r\n\r\n" + j + b"\r\n")
                    if motor.durum == "bitti":
                        self.wfile.write(b"--kare--\r\n")
                        return
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                with motor.kilit:
                    motor.izleyici -= 1

        def _sse(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            s = app.sensorler
            son_sensor, son_olay, son_imu = -1, 0, time.time() - 10
            # açılışta son olayları da gönder
            ilk = motor.olaylar_sonra(0)

            def yaz(tur: str, veri):
                self.wfile.write(f"event: {tur}\ndata: {json.dumps(veri, ensure_ascii=False)}\n\n".encode())

            try:
                yaz("donanim", s.ozet())
                if ilk:
                    yaz("olay", ilk)
                    son_olay = ilk[-1]["no"]
                while True:
                    yaz("durum", motor.durum_json())
                    surum, veri = s.anlik()
                    if surum != son_sensor:
                        son_sensor = surum
                        yaz("sensor", veri)
                    imu = s.imu_al(son_imu) if s.imu else []
                    if imu:
                        son_imu = imu[-1][0]
                        yaz("imu", imu)
                    yeni = motor.olaylar_sonra(son_olay)
                    if yeni:
                        son_olay = yeni[-1]["no"]
                        yaz("olay", yeni)
                    self.wfile.flush()
                    time.sleep(0.25)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        # ---------------------------------------------------- POST
        def do_POST(self):
            yol = urlparse(self.path).path
            try:
                if yol == "/api/yukle":
                    return self._yukle()
                istek = self._govde_json()
                if yol == "/api/baslat":
                    with app.komut:
                        kod, veri = app.baslat(istek)
                    return self._json(kod, veri)
                if yol == "/api/durdur":
                    with app.komut:
                        motor.durdur()
                    return self._json(200, {"tamam": True})
                if yol == "/api/ayar":
                    esik = istek.get("esik")
                    if esik is not None and not math.isfinite(float(esik)):
                        raise ValueError("Geçersiz eşik")
                    if any(not isinstance(istek.get(k, False), bool) for k in ("takip", "hizli")):
                        raise ValueError("Geçersiz ayar")
                    motor.ayarla(esik=float(esik) if esik is not None else None,
                                 takip=istek.get("takip"), hizli=istek.get("hizli"))
                    return self._json(200, motor.durum_json()["ayar"])
                if yol == "/api/kayit":
                    if not isinstance(istek.get("acik"), bool):
                        return self._json(400, {"hata": "Kayıt durumu belirtilmeli"})
                    if istek.get("acik"):
                        if motor.durum != "calisiyor":
                            return self._json(409, {"hata": "Önce bir kaynak başlatın"})
                        return self._json(200, {"kayit": motor.kayit_baslat()})
                    return self._json(200, {"bitti": motor.kayit_durdur()})
                self.send_error(404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except RuntimeError as e:
                self._json(409, {"hata": str(e)})
            except (ValueError, TypeError) as e:
                self._json(400, {"hata": str(e)})

        def _yukle(self):
            ad = guvenli_ad(unquote(self.headers.get("X-Dosya-Adi", "")))
            n = int(self.headers.get("Content-Length") or 0)
            if Path(ad).suffix not in VIDEO_UZANTI:
                self.close_connection = True
                return self._json(400, {"hata": "Yalnızca mp4, avi ve mov kabul edilir"})
            if n <= 0 or n > EN_BUYUK_YUKLEME:
                self.close_connection = True
                return self._json(413 if n > 0 else 400, {"hata": "Dosya boyutu geçersiz (en fazla 2 GB)"})
            bos = os.statvfs(app.yukleme_dizini)
            if n > bos.f_bavail * bos.f_frsize - 512 * 1024 ** 2:
                self.close_connection = True
                return self._json(507, {"hata": "Kartta yeterli disk alanı yok"})
            fd, yol = tempfile.mkstemp(dir=app.yukleme_dizini, suffix=".parca")
            gecici = Path(yol)
            kalan = n
            try:
                with os.fdopen(fd, "wb") as f:
                    while kalan > 0:
                        parca = self.rfile.read(min(1 << 20, kalan))
                        if not parca:
                            raise ConnectionError("bağlantı kesildi")
                        f.write(parca)
                        kalan -= len(parca)
                import cv2
                cap = cv2.VideoCapture(str(gecici), cv2.CAP_FFMPEG)
                ok = cap.isOpened() and cap.read()[0]
                cap.release()
                if not ok:
                    return self._json(415, {"hata": "Video çözülemedi (desteklenmeyen kodek ya da bozuk dosya)"})
                with app.komut:
                    hedef = app.yukleme_dizini / ad
                    i = 1
                    while hedef.exists():
                        hedef = app.yukleme_dizini / f"{Path(ad).stem}_{i}{Path(ad).suffix}"
                        i += 1
                    gecici.rename(hedef)
            except (ConnectionError, OSError) as e:
                self.close_connection = True
                return self._json(400, {"hata": f"Yükleme tamamlanamadı: {e}"})
            finally:
                gecici.unlink(missing_ok=True)
            motor.olay("kaynak", f"Video yüklendi: {hedef.name}")
            return self._json(200, {"kimlik": str(hedef), "ad": hedef.name})

    return Isleyici


def sunucu_kur(app: Uygulama, adres: str = "0.0.0.0", port: int = 8080) -> ThreadingHTTPServer:
    s = ThreadingHTTPServer((adres, port), isleyici_sinifi(app))
    s.daemon_threads = True
    return s


def tidl_kontrol(det):
    # İlk çalıştırma sırasında TI, DMA tamponlarını ve uzak çekirdekleri hazırlar.
    import cv2
    ornek = cv2.imread(str(KOK / "test-seti/goruntuler/ornek_006.jpg"))
    if ornek is None:
        import numpy as np
        ornek = np.zeros((det.boyut, det.boyut, 3), dtype=np.uint8)
    print("TIDL çıkarımı başlıyor", flush=True)
    zamanlar = {}
    tespitler = det.tespit_et(ornek, zamanlar=zamanlar)
    print(f"Tespit sayısı {len(tespitler)}, süreler {zamanlar}", flush=True)
    sayac = det.oturum.get_TI_benchmark_data()
    print(f"TI sayaçları {sayac}", flush=True)


def kullaniciya_don():
    if os.geteuid() != 0 or not os.environ.get("SUDO_USER"):
        return
    hesap = pwd.getpwnam(os.environ["SUDO_USER"])
    os.initgroups(hesap.pw_name, hesap.pw_gid)
    os.setgid(hesap.pw_gid)
    os.setuid(hesap.pw_uid)
    os.environ["HOME"] = hesap.pw_dir
    print(f"Web sunucusu kullanıcısı {hesap.pw_name}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="SkyGuard-RL web arayüzü")
    ap.add_argument("--adres", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--model", default=str(KOK / "model"))
    ap.add_argument("--cpu", action="store_true", help="TIDL yerine yalnız CPU")
    ap.add_argument("--kaynak", default=None, help="açılışta başlatılacak video dosyası ya da kamera")
    a = ap.parse_args()

    from motor import Motor
    from tespit import Dedektor

    import faulthandler
    faulthandler.dump_traceback_later(18)
    print("Model yükleniyor...", flush=True)
    det = Dedektor(a.model, tidl=not a.cpu)
    print(f"Sağlayıcı: {det.saglayici}" + (f"  (TIDL kullanılamadı: {det.tidl_hata})" if det.tidl_hata else ""),
          flush=True)
    sensorler = donanim.Sensorler()
    sensorler.hizlandirici_ayarla(det.saglayici == "TIDLExecutionProvider")
    tidl = det.saglayici == "TIDLExecutionProvider"
    if tidl:
        tidl_kontrol(det)
    kullaniciya_don()
    if tidl:
        tidl_kontrol(det)
    faulthandler.cancel_dump_traceback_later()
    sensorler.baslat()
    motor = Motor(det, BURASI / "kayitlar")
    app = Uygulama(motor, sensorler, BURASI / "yuklenen")
    motor.olay("sistem", f"Arayüz başladı, çıkarım birimi {'TIDL' if 'TIDL' in det.saglayici else 'CPU'}")
    if det.tidl_hata:
        motor.olay("hata", "TIDL kullanılamıyor, CPU ile çalışılıyor", ayrinti=det.tidl_hata)
    if not sensorler.imu:
        motor.olay("sistem", "IMU algılanmadı")
    if a.kaynak:
        motor.baslat(a.kaynak, Path(a.kaynak).name if os.path.isfile(a.kaynak) else a.kaynak)
    s = sunucu_kur(app, a.adres, a.port)
    print(f"Arayüz: http://192.168.7.2:{a.port}/  (dinlenen adres {a.adres}:{a.port})", flush=True)
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        sensorler.durdur()
        motor.durdur()
        s.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
