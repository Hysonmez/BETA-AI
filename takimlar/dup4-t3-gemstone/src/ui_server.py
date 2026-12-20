"""Yerel operatör kaydı. Yalnız 127.0.0.1 ve izinli yollar.

    py -3 src/ui_server.py --kayit kayitlar
"""

import base64
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.parse import parse_qs, unquote, urlparse
from urllib.request import urlopen

os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
os.environ.setdefault("OPENCV_VIDEOIO_DEBUG", "0")

KOK = Path(__file__).resolve().parents[1]
if str(KOK / "src") not in sys.path:
    sys.path.insert(0, str(KOK / "src"))

from app import KararBaglanti
from ui_feed import anlik
from vision.canli import CANLI
from vision.model_secim import katalog, sec
from vision.modul import GorselModul
from vision.oynatici import OYNATICI
from vision.pul_oturum import kos as pul_kos
from vision.pul_oturum import liste as pul_liste
from dogrulama_kayit import kaydet as dogrulama_kaydet
from dogrulama_kayit import kayit_oku, kare_yolu, oturumlar, referanslar, tamamla
from inceleme_kayit import kaydet as inceleme_kaydet
from inceleme_kayit import kayit_oku as inceleme_kayit_oku
from inceleme_kayit import kare_yolu as inceleme_kare_yolu
from inceleme_kayit import onceki_etiketler as inceleme_onceki_etiketler
from inceleme_kayit import oncelik_oturumlar as inceleme_oncelik_oturumlar
from inceleme_kayit import oturumlar as inceleme_oturumlar
from inceleme_kayit import parca_referans as inceleme_parca_referans
from inceleme_kayit import referans as inceleme_referans
from inceleme_kayit import tamamla as inceleme_tamamla


IZINLI = {
    "/ui/index.html": (KOK / "ui" / "index.html", "text/html; charset=utf-8"),
    "/ui/app.js": (KOK / "ui" / "app.js", "text/javascript; charset=utf-8"),
    "/ui/style.css": (KOK / "ui" / "style.css", "text/css; charset=utf-8"),
    "/ui/demo.html": (KOK / "ui" / "demo.html", "text/html; charset=utf-8"),
    "/ui/demo.js": (KOK / "ui" / "demo.js", "text/javascript; charset=utf-8"),
    "/ui/demo.css": (KOK / "ui" / "demo.css", "text/css; charset=utf-8"),
    "/ui/demo-oturum.json": (KOK / "ui" / "demo-oturum.json", "application/json; charset=utf-8"),
    "/ui/galeri.html": (KOK / "ui" / "galeri.html", "text/html; charset=utf-8"),
    "/ui/galeri.js": (KOK / "ui" / "galeri.js", "text/javascript; charset=utf-8"),
    "/ui/galeri.json": (KOK / "ui" / "galeri.json", "application/json; charset=utf-8"),
    "/ui/yuva-demo.json": (KOK / "ui" / "yuva-demo.json", "application/json; charset=utf-8"),
    "/ui/kalibrasyon.html": (KOK / "ui" / "kalibrasyon.html", "text/html; charset=utf-8"),
    "/ui/kalibrasyon.js": (KOK / "ui" / "kalibrasyon.js", "text/javascript; charset=utf-8"),
    "/ui/dogrulama.html": (KOK / "ui" / "dogrulama.html", "text/html; charset=utf-8"),
    "/ui/dogrulama.js": (KOK / "ui" / "dogrulama.js", "text/javascript; charset=utf-8"),
    "/ui/inceleme.html": (KOK / "ui" / "inceleme.html", "text/html; charset=utf-8"),
    "/ui/inceleme.js": (KOK / "ui" / "inceleme.js", "text/javascript; charset=utf-8"),
    "/examples/observation.json": (KOK / "examples" / "observation.json", "application/json; charset=utf-8"),
    "/examples/decision.json": (KOK / "examples" / "decision.json", "application/json; charset=utf-8"),
    "/examples/recovery.json": (KOK / "examples" / "recovery.json", "application/json; charset=utf-8"),
    "/examples/verification.json": (KOK / "examples" / "verification.json", "application/json; charset=utf-8"),
    "/configs/assembly_recipe.json": (KOK / "configs" / "assembly_recipe.json", "application/json; charset=utf-8"),
    "/docs/FIZIKSEL_DOGRULAMA_FORMU.json": (KOK / "docs" / "FIZIKSEL_DOGRULAMA_FORMU.json", "application/json; charset=utf-8"),
}


class YerelArayuz(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.client_address[0] not in ("127.0.0.1", "::1"):
            self.send_error(403)
            return
        yol = unquote(urlparse(self.path).path)
        if ".." in yol or "\\" in yol or "expected.json" in yol:
            self.send_error(404)
            return
        if yol == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        if yol in ("/", "/ui", "/ui/"):
            self.send_response(302)
            self.send_header("Location", "/ui/index.html")
            self.end_headers()
            return
        if yol == "/api/goruntu":
            dosya = guvenli_goruntu(parse_qs(urlparse(self.path).query).get("yol", [""])[0])
            if dosya is None:
                self.send_error(404)
                return
            tur = "image/png" if dosya.suffix.lower() == ".png" else "image/jpeg"
            self._govde(200, tur, dosya.read_bytes())
            return
        if yol == "/api/kamera/liste":
            self._json(200, {"kameralar": CANLI.liste()})
            return
        if yol == "/api/kamera/durum":
            self._json(200, CANLI.durum())
            return
        if yol == "/api/kamera/kare":
            jpeg, paket = CANLI.kare()
            if jpeg is None:
                self._json(409, paket)
                return
            paket["kare"] = base64.b64encode(jpeg).decode("ascii")
            self._json(200, paket)
            return
        if yol == "/api/oynatici/durum":
            self._json(200, OYNATICI.durum())
            return
        if yol == "/api/oynatici/klasorler":
            self._json(200, {"klasorler": OYNATICI.klasorler()})
            return
        if yol == "/api/model":
            self._json(200, katalog())
            return
        if yol == "/api/pul-demo":
            sorgu = parse_qs(urlparse(self.path).query)
            ad = sorgu.get("ad", [""])[0]
            if not ad:
                self._json(200, pul_liste())
                return
            try:
                self._json(200, pul_kos(ad, yenile=sorgu.get("yenile", ["0"])[0] == "1"))
            except FileNotFoundError:
                self._json(409, {"hata": "kayit_yok", "sentetik": True, "sabit_sonuc": False})
            except Exception as exc:
                self._json(500, {"hata": "cikarim", "neden": str(exc), "sentetik": True, "sabit_sonuc": False})
            return
        if yol == "/api/kalibrasyon/referanslar":
            self._json(200, {"referanslar": referanslar()})
            return
        if yol == "/api/kalibrasyon/aday":
            sorgu = parse_qs(urlparse(self.path).query)
            self._json(200, _kalibrasyon_aday(sorgu.get("yol", [""])[0]))
            return
        if yol == "/api/inceleme/oturumlar":
            sorgu = parse_qs(urlparse(self.path).query)
            liste = sorgu.get("liste", ["oncelik"])[0]
            tam = inceleme_oturumlar()
            kuyruk_kare = sum(len(oturum.get("kareler") or []) for oturum in tam)
            if liste == "tam":
                oturum_liste = tam
            else:
                oturum_liste = inceleme_oncelik_oturumlar() or tam
                liste = "oncelik" if inceleme_oncelik_oturumlar() else "tam"
            self._json(200, {
                "liste": liste,
                "oturumlar": oturum_liste,
                "kayitlar": (inceleme_kayit_oku().get("kareler") or {}),
                "onceki_etiketler": inceleme_onceki_etiketler(),
                "kuyruk_oturum": len(tam),
                "kuyruk_kare": kuyruk_kare,
                "resmi_bagimsiz_test": False,
                "otomatik_onay": False,
            })
            return
        if yol == "/api/inceleme/kare":
            sorgu = parse_qs(urlparse(self.path).query)
            dosya = inceleme_kare_yolu(sorgu.get("klasor", [""])[0], sorgu.get("dosya", [""])[0])
            if dosya is None:
                self.send_error(404)
                return
            self._govde(200, "image/jpeg", dosya.read_bytes())
            return
        if yol == "/api/inceleme/referans":
            sorgu = parse_qs(urlparse(self.path).query)
            self._json(200, inceleme_referans(sorgu.get("klasor", [""])[0], sorgu.get("dosya", [""])[0]))
            return
        if yol == "/api/inceleme/parca-referans":
            sorgu = parse_qs(urlparse(self.path).query)
            self._json(200, inceleme_parca_referans(sorgu.get("klasor", [""])[0], sorgu.get("dosya", [""])[0]))
            return
        if yol == "/api/inceleme/model":
            sorgu = parse_qs(urlparse(self.path).query)
            dosya = inceleme_kare_yolu(sorgu.get("klasor", [""])[0], sorgu.get("dosya", [""])[0])
            if dosya is None:
                self.send_error(404)
                return
            self._json(200, _model_tahmini(dosya))
            return
        if yol == "/api/dogrulama/oturumlar":
            self._json(200, {"oturumlar": oturumlar(), "kayitlar": (kayit_oku().get("kareler") or {})})
            return
        if yol == "/api/dogrulama/kare":
            sorgu = parse_qs(urlparse(self.path).query)
            dosya = kare_yolu(sorgu.get("klasor", [""])[0], sorgu.get("dosya", [""])[0])
            if dosya is None:
                self.send_error(404)
                return
            tur = "image/png" if dosya.suffix.lower() == ".png" else "image/jpeg"
            self._govde(200, tur, dosya.read_bytes())
            return
        if yol == "/api/dogrulama/model":
            sorgu = parse_qs(urlparse(self.path).query)
            dosya = kare_yolu(sorgu.get("klasor", [""])[0], sorgu.get("dosya", [""])[0])
            if dosya is None:
                self.send_error(404)
                return
            self._json(200, _model_tahmini(dosya))
            return
        if yol == "/api/durum":
            govde = json.dumps(
                anlik(self.server.kayit_koku),
                ensure_ascii=False,
            ).encode("utf-8")
            self._govde(200, "application/json; charset=utf-8", govde)
            return
        izin = IZINLI.get(yol)
        if izin is None or not izin[0].is_file():
            self.send_error(404)
            return
        self._govde(200, izin[1], izin[0].read_bytes())

    def do_POST(self):
        if self.client_address[0] not in ("127.0.0.1", "::1"):
            self.send_error(403)
            return
        yol = unquote(urlparse(self.path).path)
        sorgu = parse_qs(urlparse(self.path).query)
        if yol == "/api/model":
            sonuc = sec(sorgu.get("surum", [""])[0])
            if sonuc.get("secildi"):
                OYNATICI.modul = GorselModul()
                OYNATICI._sifirla()
                CANLI.modul = GorselModul()
                CANLI.bag = KararBaglanti(CANLI.recete)
                CANLI.son_karar = None
                CANLI.son_gozlem = None
                CANLI.son_kurtarma = None
                CANLI.son_dogrulama = None
                CANLI.plan = None
            self._json(200 if sonuc.get("secildi") else 409, sonuc)
            return
        if yol == "/api/kamera/ac":
            indeks = int(sorgu.get("indeks", ["0"])[0])
            self._json(200, CANLI.ac(indeks))
            return
        if yol == "/api/kamera/kapat":
            self._json(200, CANLI.kapat())
            return
        if yol == "/api/kamera/oturum/baslat":
            self._json(200, CANLI.oturum_baslat())
            return
        if yol == "/api/kamera/oturum/bitir":
            self._json(200, CANLI.oturum_bitir())
            return
        if yol == "/api/kamera/video/baslat":
            self._json(200, CANLI.video_baslat())
            return
        if yol == "/api/kamera/video/bitir":
            self._json(200, CANLI.video_bitir())
            return
        if yol == "/api/kamera/yeniden":
            self._json(200, CANLI.yeniden())
            return
        if yol == "/api/oynatici/klasor":
            self._json(200, OYNATICI.ac_klasor(sorgu.get("ad", [""])[0]))
            return
        if yol == "/api/oynatici/oynat":
            self._json(200, OYNATICI.oynat())
            return
        if yol == "/api/oynatici/durdur":
            self._json(200, OYNATICI.durdur())
            return
        if yol == "/api/oynatici/ileri":
            ham = sorgu.get("nesil", [None])[0]
            nesil = int(ham) if ham is not None and str(ham).isdigit() else None
            self._json(200, OYNATICI.ileri(nesil))
            return
        if yol == "/api/oynatici/yeniden":
            self._json(200, OYNATICI.yeniden())
            return
        if yol == "/api/oynatici/geri":
            self._json(200, OYNATICI.geri())
            return
        if yol == "/api/oynatici/basa":
            self._json(200, OYNATICI.basa())
            return
        if yol == "/api/oynatici/sifirla":
            self._json(200, OYNATICI.sifirla())
            return
        if yol == "/api/oynatici/recete":
            self._json(200, OYNATICI.recete(sorgu.get("ad", ["uretim"])[0]))
            return
        if yol == "/api/oynatici/yukle-basla":
            self._json(200, OYNATICI.yukle_basla())
            return
        if yol == "/api/oynatici/yukle-dosya":
            try:
                uzunluk = int(self.headers.get("Content-Length") or "0")
                govde = json.loads(self.rfile.read(uzunluk).decode("utf-8"))
            except (ValueError, UnicodeError, json.JSONDecodeError):
                self._json(400, {"hata": "Görüntü okunamadı."})
                return
            self._json(200, OYNATICI.yukle_dosya(govde.get("ad"), govde.get("veri")))
            return
        if yol == "/api/oynatici/dosya":
            try:
                uzunluk = int(self.headers.get("Content-Length") or "0")
                govde = json.loads(self.rfile.read(uzunluk).decode("utf-8"))
            except (ValueError, UnicodeError, json.JSONDecodeError):
                self._json(400, {"hata": "Görüntü okunamadı."})
                return
            self._json(200, OYNATICI.dosya_ekle(govde.get("ad"), govde.get("veri")))
            return
        if yol == "/api/kalibrasyon/kaydet":
            try:
                uzunluk = int(self.headers.get("Content-Length") or "0")
                govde = json.loads(self.rfile.read(uzunluk).decode("utf-8"))
            except (ValueError, UnicodeError, json.JSONDecodeError):
                self._json(400, {"ok": False, "neden": "kayit_okunamadi"})
                return
            self._json(200, _kalibrasyon_kaydet(govde))
            return
        if yol == "/api/inceleme/kaydet":
            try:
                uzunluk = int(self.headers.get("Content-Length") or "0")
                govde = json.loads(self.rfile.read(uzunluk).decode("utf-8"))
            except (ValueError, UnicodeError, json.JSONDecodeError):
                self._json(400, {"ok": False, "neden": "kayit_okunamadi"})
                return
            self._json(200, inceleme_kaydet(govde))
            return
        if yol == "/api/inceleme/tamamla":
            self._json(200, inceleme_tamamla())
            return
        if yol == "/api/dogrulama/kaydet":
            try:
                uzunluk = int(self.headers.get("Content-Length") or "0")
                govde = json.loads(self.rfile.read(uzunluk).decode("utf-8"))
            except (ValueError, UnicodeError, json.JSONDecodeError):
                self._json(400, {"ok": False, "neden": "kayit_okunamadi"})
                return
            self._json(200, dogrulama_kaydet(govde))
            return
        if yol == "/api/dogrulama/tamamla":
            self._json(200, tamamla())
            return
        if yol == "/api/oynatici/video":
            try:
                uzunluk = int(self.headers.get("Content-Length") or "0")
                govde = json.loads(self.rfile.read(uzunluk).decode("utf-8"))
            except (ValueError, UnicodeError, json.JSONDecodeError):
                self._json(400, {"hata": "Video okunamadı."})
                return
            self._json(200, OYNATICI.video_ekle(govde.get("ad"), govde.get("veri")))
            return
        self.send_error(404)

    def _json(self, kod, kayit):
        govde = json.dumps(kayit, ensure_ascii=False).encode("utf-8")
        self._govde(kod, "application/json; charset=utf-8", govde)

    def log_message(self, bicim, *args):
        return

    def _govde(self, kod, tur, govde):
        self.send_response(kod)
        self.send_header("Content-Type", tur)
        self.send_header("Content-Length", str(len(govde)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(govde)


def guvenli_goruntu(ham):
    """Takım klasöründeki görüntü. Üst klasör ve puan dosyası açılmaz."""
    if not isinstance(ham, str) or not ham or "expected.json" in ham or ".." in ham:
        return None
    try:
        aday = Path(ham)
        hedef = aday.resolve() if aday.is_absolute() else (KOK / aday).resolve()
        kok = KOK.resolve()
        hedef.relative_to(kok)
    except (OSError, ValueError):
        return None
    if hedef.suffix.lower() not in (".jpg", ".jpeg", ".png") or not hedef.is_file():
        return None
    return hedef


def _kalibrasyon_aday(yol):
    """Önceden hesaplanmış aday kutular. Doğrulanmış profile yazmaz."""
    if not isinstance(yol, str) or not yol or yasak_kalibrasyon(yol):
        return {"ok": False, "neden": "test_goruntusu_kalibrasyona_alinmaz", "dogrulanmis": False}
    try:
        import importlib.util
        arac = KOK / "gelistirme" / "yuva_otomatik.py"
        spec = importlib.util.spec_from_file_location("yuva_otomatik", arac)
        modul = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(modul)
        return modul.goruntu_aday(yol)
    except Exception as exc:
        return {"ok": False, "neden": str(exc), "dogrulanmis": False}


def yasak_kalibrasyon(yol):
    metin = str(yol).replace("\\", "/").lower()
    return any(parca in metin for parca in ("test-seti", "bagimsiz", "v24"))


def _kalibrasyon_kaydet(govde):
    """Aday profil. Doğrulanmış dosyanın üzerine yazılmaz."""
    if not isinstance(govde, dict):
        return {"ok": False, "neden": "kayit_yok"}
    goruntu = govde.get("goruntu")
    kamera = str(govde.get("kamera") or "aday").strip() or "aday"
    if not isinstance(goruntu, str) or not goruntu:
        return {"ok": False, "neden": "goruntu_yok"}
    metin = goruntu.replace("\\", "/").lower()
    if any(parca in metin for parca in ("test-seti", "bagimsiz", "v24")):
        return {"ok": False, "neden": "test_goruntusu_kalibrasyona_alinmaz"}
    kaynak = guvenli_goruntu(goruntu)
    if kaynak is None:
        return {"ok": False, "neden": "goruntu_yok"}
    import cv2
    img = cv2.imread(str(kaynak))
    if img is None:
        return {"ok": False, "neden": "goruntu_okunamadi"}
    yuvalar = {}
    for ad in ("washer", "circlip", "cover"):
        kutu = govde.get(ad)
        if not (isinstance(kutu, list) and len(kutu) == 4 and all(isinstance(v, (int, float)) for v in kutu)):
            yuvalar[ad] = {"manuel": None, "merkez": None, "yaricap": None}
            continue
        x, y, w, h = [int(v) for v in kutu]
        yuvalar[ad] = {"manuel": [x, y, w, h], "merkez": [x + w / 2.0, y + h / 2.0], "yaricap": max(w, h) / 2.0}
    cikti = KOK / "gelistirme" / "kalibrasyon_aday" / (kamera + ".json")
    kayit = {
        "profil": "aday-" + kamera,
        "kamera": kamera,
        "dogrulanmis": False,
        "fiziksel_olcum": False,
        "sentetik": False,
        "referans_goruntu": str(kaynak.relative_to(KOK)).replace("\\", "/"),
        "boyut": [int(img.shape[1]), int(img.shape[0])],
        "yuvalar": yuvalar,
        "not": "Aday profil. Dogrulanmadan MISSING uretmez. Karar yoluna kendiliginden baglanmaz.",
    }
    cikti.parent.mkdir(parents=True, exist_ok=True)
    cikti.write_text(json.dumps(kayit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"ok": True, "cikti": str(cikti.relative_to(KOK)).replace("\\", "/"), "dogrulanmis": False}


def _model_tahmini(dosya):
    """İsteğe bağlı tanı. expected.json yazmaz ve varsayılan ekranda yoktur."""
    try:
        import cv2
        from vision.modul import GorselModul
        from vision.runtime import tespit
        modul = GorselModul()
        goruntu = cv2.imread(str(dosya))
        if goruntu is None or not modul.model_hazir:
            return {"karar_girdisi": False, "neden": "model_veya_goruntu_yok"}
        kutular = tespit(modul.oturum(), goruntu, 0.5)
        return {
            "karar_girdisi": False,
            "expected_degildir": True,
            "kutular": [
                {"sinif": k.get("name"), "guven": k.get("confidence"), "bbox": k.get("bbox")}
                for k in kutular
            ],
        }
    except Exception as exc:
        return {"karar_girdisi": False, "neden": str(exc)}


def ac_sunucu(kayit_koku, port=8765):
    sunucu = ThreadingHTTPServer(("127.0.0.1", port), YerelArayuz)
    sunucu.kayit_koku = Path(kayit_koku)
    return sunucu


def cek(port):
    try:
        with urlopen("http://127.0.0.1:{0}/api/durum".format(port), timeout=2) as yanit:
            return json.loads(yanit.read().decode("utf-8"))
    except (URLError, TimeoutError, OSError, json.JSONDecodeError):
        return {"bagli": False, "uyari": "baglanti_kesildi", "cikarim_yapildi": False}


def main():
    kayit = KOK / "kayitlar"
    port = 8765
    argumanlar = sys.argv[1:]
    if "--kayit" in argumanlar:
        kayit = Path(argumanlar[argumanlar.index("--kayit") + 1])
    if "--port" in argumanlar:
        port = int(argumanlar[argumanlar.index("--port") + 1])
    sunucu = ac_sunucu(kayit, port)
    print("http://127.0.0.1:{0}/ui/".format(sunucu.server_address[1]))
    sunucu.serve_forever()


if __name__ == "__main__":
    main()
