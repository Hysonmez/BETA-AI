"""Sahin - CANLI MASA DEMOSU (kartta calisir). Degerlendirme programi DEGILDIR (o: degerlendir.sh -> konum.py).

Asagi bakan kamera, basili haritanin (SWISSIMAGE 2024, 1:2500) ustunde elle gezdirilir. Kart her kareyi konum.py'nin
AYNI hattiyla (XFeat hizlandiricida, on eleme, iki asamali oylama, 60 oy esigi) kartta sakli 2021 haritasina gore konumlar;
sonuc canli olarak ekrana (tarayicidan izlenen akis ya da pencere) cizilir. Basili harita baska yildan oldugu icin
kartin "ezberden" bulmasi mumkun degildir.

Gercek ucustan farklar (durust not, README'de de var):
  - Pusula: kartin manyetometresi kagidin kuzeyini bilemez. Yon, bir onceki KABUL edilen karenin gorsel yonunden alinir
    (baslangicta --yon; kamera kagidin ust kenarina dogru tutulur). Gercek ucusta yonu pusula verir.
  - Barometre: kamera yuksekligi elle yaklasik sabit tutulur, yer izi --yer-izi ile verilir; sonra kabul edilen karelerin
    olceginden guncellenir. Gercek ucusta barometre verir.
  - Onceki konum: GPS yok; programin kendi son kabul ettigi konum kullanilir. Kabul gelmedikce belirsizlik zamanla buyur
    (--en-hiz); --genis-esik'i asarsa basili alanin tamaminda genis arama yapilir (ilk kare de boyle: "kalkis").

Ornekler:
  kartta USB kamera : python3 src/demo.py --kaynak /dev/video2 --yer-izi 350 --goster web:8080   (PC'de http://<kart>:8080)
  ag akisi (PC kamerasi): python3 src/demo.py --kaynak http://192.168.7.59:8090/ --goster web:8080
  dosyadan (sinama) : python3 src/demo.py --kaynak kareler/ --kare-arasi 2 --goster yok --kayit cikti/
"""
import argparse, csv, glob, json, math, os, pathlib, signal, sys, threading, time, urllib.request

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np

BURASI = pathlib.Path(__file__).resolve().parent
TAKIM = BURASI.parent
sys.path.insert(0, str(BURASI))
import konum as K  # noqa: E402

RESIM_UZANTI = (".jpg", ".jpeg", ".png", ".bmp")


def secenekler(argv=None):
    an = argparse.ArgumentParser(description="Sahin canli masa demosu")
    an.add_argument("--kaynak", required=True,
                    help="kamera no (0), aygit (/dev/video2), 'gst:<GStreamer hatti>', video dosyasi ya da resim klasoru")
    an.add_argument("--cozunurluk", default="1280x960", help="canli kameradan istenen boyut (GxY)")
    an.add_argument("--kirp", type=float, default=1.0,
                    help="karenin ortasindan kullanilan 4:3 bolgenin genislik orani (dar acili kamera etkisi)")
    an.add_argument("--yer-izi", type=float, default=None, help="kullanilan bolgenin genisligi, ARAZI metresi")
    an.add_argument("--yukseklik-mm", type=float, default=None, help="(yer izi yerine) kameranin kagittan yuksekligi")
    an.add_argument("--yatay-aci", type=float, default=62.2, help="kameranin yatay gorus acisi (IMX219: 62,2 derece)")
    an.add_argument("--olcek", type=float, default=2500, help="basili haritanin olcegi (1:2500)")
    an.add_argument("--yon", type=float, default=0.0, help="baslangic yonu (0 = karenin ustu kagidin ustune bakiyor)")
    an.add_argument("--yon-takip", choices=["acik", "kapali"], default="acik")
    an.add_argument("--olcek-takip", choices=["acik", "kapali"], default="acik")
    an.add_argument("--alan", default="210,450,980,662.5", help="basili alan: x0,y0,genislik,yukseklik (harita metresi)")
    an.add_argument("--en-hiz", type=float, default=20.0, help="kameranin en hizli hareketi (arazi m/sn); belirsizlik buyumesi")
    an.add_argument("--taban-hata", type=float, default=75.0, help="onceki konum hatasinin alt siniri (m; sinavlarla ayni)")
    an.add_argument("--genis-esik", type=float, default=250.0, help="belirsizlik bunu asarsa butun alanda genis arama (m)")
    an.add_argument("--top-k", type=int, default=4096, help="sorgu karesinden alinan en guclu nokta sayisi (canlida 1536 hizli)")
    an.add_argument("--harita-seyrek", type=int, default=0,
                    help="harita noktalarini NxN piksellik hucrede 1 noktaya seyrelt (0=tam, canlida 8 hizli)")
    an.add_argument("--gorsel-takip", choices=["acik", "kapali"], default="kapali",
                    help="iki kare arasi hafif optik akisla anlik konum takibi (hareket kopmasini onler)")
    an.add_argument("--takip-hata", type=float, default=45.0,
                    help="gorsel takip aktif ve guvenliyken yerel arama taban hatasi (m)")
    an.add_argument("--kare-arasi", type=float, default=2.0, help="dosya/klasor kaynaginda kareler arasi varsayilan sure (sn)")
    an.add_argument("--goster", default="web:8080", help="web:PORT | pencere | yok")
    an.add_argument("--canli-kamera-url", default=None,
                    help="tarayicida sol kutuda dogrudan gosterilecek kamera akisi (or. http://127.0.0.1:8090/video); "
                         "verilirse kart yalniz haritayi ve yalniz yeni konumda cizer (30 FPS akici kamera, %0 ekran yuku)")
    an.add_argument("--kayit", default=None, help="kayit klasoru: demo_kayit.csv (+ --kayit-goruntu ile ekran kareleri)")
    an.add_argument("--kayit-goruntu", action="store_true")
    an.add_argument("--n", type=int, default=0, help="dosya/klasor kaynaginda en fazla n kare")
    an.add_argument("--canli-taklit", action="store_true",
                    help="video dosyasini kendi hizinda CANLI kamera gibi oynat (canli yolu kamerasiz sinamak icin)")
    an.add_argument("--model", default=str(TAKIM / "model/xfeat_1024.onnx"))
    an.add_argument("--derlenmis", default=str(TAKIM / "model/tidl_xfeat_1024"))
    an.add_argument("--harita", default=str(TAKIM / "model/harita_2021_0.5m.npz"))
    an.add_argument("--harita-gorsel", default=str(TAKIM / "model/harita_2021_1m_gorsel.jpg"),
                    help="ekranda gosterilen harita resmi (2021, 1 m/piksel, sol-ust = harita 0,0)")
    an.add_argument("--arka", choices=["otomatik", "tidl", "cpu"], default="otomatik")
    a = an.parse_args(argv)
    if a.yer_izi is None:
        if a.yukseklik_mm is None:
            an.error("--yer-izi ya da --yukseklik-mm gerekli")
        # gorulen kagit genisligi (mm) x olcek = arazi metresi
        a.yer_izi = 2 * a.yukseklik_mm * math.tan(math.radians(a.yatay_aci / 2)) * a.kirp * a.olcek / 1000
    a.alan = [float(v) for v in a.alan.split(",")]
    return a


def log(*m):
    print(*m, file=sys.stderr, flush=True)


def kirp_kutusu(h, w, kirp):
    """Karenin ortasindaki en buyuk 4:3 bolgenin kirp orani: (x0, y0, genislik, yukseklik)."""
    cw, ch = (h * 4 // 3, h) if w * 3 > h * 4 else (w, w * 3 // 4)
    cw, ch = max(8, int(cw * kirp)), max(6, int(ch * kirp))
    return (w - cw) // 2, (h - ch) // 2, cw, ch


def hazirla(fr, kirp):
    """Kirp kutusu -> 640x480 (konum.py'nin bekledigi boyut)."""
    x0, y0, cw, ch = kirp_kutusu(*fr.shape[:2], kirp)
    img = cv2.resize(fr[y0:y0 + ch, x0:x0 + cw], (K.IMG_W, K.IMG_H), interpolation=cv2.INTER_AREA)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img, (x0, y0, cw, ch)


def harita_seyrelt(nokta, tanim, hucre_px):
    """Harita noktalarini hucre_px x hucre_px izgarada hucre basina 1 noktaya seyreltir (uzamsal dengeli)."""
    if hucre_px <= 0:
        return nokta, tanim
    gx = (nokta[:, 0] // hucre_px).astype(np.int64)
    gy = (nokta[:, 1] // hucre_px).astype(np.int64)
    anahtar = gy * 100000 + gx
    _, ilk = np.unique(anahtar, return_index=True)
    ilk.sort()
    return nokta[ilk], tanim[ilk]


def hazirla_gri_kucuk(fr, kirp):
    """Gorsel takip (optik akis) icin kirpilmis 320x240 gri kare (~1 ms)."""
    x0, y0, cw, ch = kirp_kutusu(*fr.shape[:2], kirp)
    kes = fr[y0:y0 + ch, x0:x0 + cw]
    if kes.ndim == 3:
        kes = cv2.cvtColor(kes, cv2.COLOR_BGR2GRAY)
    return cv2.resize(kes, (320, 240), interpolation=cv2.INTER_AREA)


class GorselTakip:
    """Iki ardisik kare arasindaki kayma, donme ve olcek degisimini LK optik akis + RANSAC ile olcer (~15 ms)."""

    def __init__(self, kirp=1.0):
        self.kirp = kirp
        self.onceki = None

    def sifirla(self):
        self.onceki = None

    def adim(self, fr, yon_derece, yer_izi_m):
        """-> (dmx, dmy, dyon_derece, olcek_s, inlier) ya da None (ilk kare / guvenilmez)."""
        gri = hazirla_gri_kucuk(fr, self.kirp)
        if self.onceki is None:
            self.onceki = gri
            return None
        p0 = cv2.goodFeaturesToTrack(self.onceki, maxCorners=100, qualityLevel=0.02, minDistance=12)
        if p0 is None or len(p0) < 15:
            self.onceki = gri
            return None
        p1, st, _ = cv2.calcOpticalFlowPyrLK(self.onceki, gri, p0, None, winSize=(21, 21), maxLevel=3)
        self.onceki = gri
        if p1 is None or st is None:
            return None
        ok = st.ravel() == 1
        if int(ok.sum()) < 15:
            return None
        M, inl = cv2.estimateAffinePartial2D(p0[ok], p1[ok], method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if M is None or inl is None:
            return None
        n_inl = int(inl.sum())
        if n_inl < 15:
            return None
        s = math.hypot(M[0, 0], M[1, 0])
        if not (0.80 <= s <= 1.25):
            return None
        cx, cy = 160.0, 120.0
        nx = M[0, 0] * cx + M[0, 1] * cy + M[0, 2]
        ny = M[1, 0] * cx + M[1, 1] * cy + M[1, 2]
        dx_px, dy_px = cx - nx, cy - ny
        if math.hypot(dx_px, dy_px) > 100.0:
            return None
        d_yon = -math.degrees(math.atan2(M[1, 0], M[0, 0]))
        mpp = yer_izi_m / 320.0
        rad = math.radians(yon_derece)
        c, sn = math.cos(rad), math.sin(rad)
        dmx = (c * dx_px - sn * dy_px) * mpp
        dmy = (sn * dx_px + c * dy_px) * mpp
        return dmx, dmy, d_yon, s, n_inl


class Kaynak:
    """Canli kamera: arka planda surekli okur, her zaman EN SON kareyi verir (islenemeyen kareler atlanir).
    Dosya/klasor: kareleri sirayla verir, zaman = sira x --kare-arasi."""

    def __init__(self, a):
        k = a.kaynak
        self.a = a
        self.dosyalar = None
        self.canli = False
        if os.path.isdir(k):
            self.dosyalar = sorted(p for p in glob.glob(os.path.join(k, "*")) if p.lower().endswith(RESIM_UZANTI))
            if a.n:
                self.dosyalar = self.dosyalar[:a.n]
            if not self.dosyalar:
                sys.exit(f"HATA: {k} icinde resim yok")
            log(f"kaynak: klasor, {len(self.dosyalar)} kare")
            return
        if k.startswith("gst:"):
            self.cap = cv2.VideoCapture(k[4:], cv2.CAP_GSTREAMER)
            self.canli = True
        elif k.isdigit() or k.startswith("/dev/video"):
            self.cap = cv2.VideoCapture(int(k) if k.isdigit() else k, cv2.CAP_V4L2)
            gx, gy = (int(v) for v in a.cozunurluk.lower().split("x"))
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, gx)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, gy)
            self.cap.set(cv2.CAP_PROP_FPS, 15)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.v4l2 = True
            self.canli = True
        elif k.split("://")[0] in ("http", "https"):
            self.canli = True
            self.ag_adres = k
            self.cap = None
            self.taklit_fps = 0
            self.bitti = False
            self.kilit = threading.Lock()
            self.son = (None, 0.0, -1)
            self._son_jpg = (None, 0.0, -1)
            self._cozulen_no = -1
            self.dur = False
            self.okuma_hatasi = 0
            yol_kucuk = k.split("?")[0].lower()
            self.tek_kare = yol_kucuk.endswith((".jpg", ".jpeg")) or "/shot" in yol_kucuk
            if self.tek_kare:
                # Tek kare (snapshot) modu: arka plan thread'i YOK, isci her yeni karede tam o anki taze JPEG'i ceker.
                # Sifir tampon gecikmesi, sifir arka plan CPU yuku, sifir USB agi tikanmasi!
                self._tek_no = 0
                log(f"kaynak: canli tek-kare (sifir gecikme) {k}")
            else:
                log(f"kaynak: canli MJPEG akisi (istege bagli cozme) {k}")
                threading.Thread(target=self._oku_mjpeg, daemon=True).start()
            return
        elif k.split("://")[0] in ("rtsp", "tcp", "udp"):
            self.cap = cv2.VideoCapture(k, cv2.CAP_FFMPEG)
            self.canli = True
            self.ag_adres = k                                      # kopunca yeniden acmak icin
        else:
            self.cap = cv2.VideoCapture(k)
            self.canli = a.canli_taklit
        self.taklit_fps = self.cap.get(cv2.CAP_PROP_FPS) if a.canli_taklit else 0
        self.ag_adres = getattr(self, "ag_adres", None)
        self.bitti = False
        if not self.cap.isOpened():
            sys.exit(f"HATA: kaynak acilamadi: {k}")
        log(f"kaynak: {'canli kamera' if self.canli else 'video dosyasi'} {k}, "
            f"{int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
        if self.canli:
            self.kilit = threading.Lock()
            self.son = (None, 0.0, -1)
            self.dur = False
            self.okuma_hatasi = 0
            threading.Thread(target=self._oku, daemon=True).start()

    def _oku(self):
        no = 0
        v4l2 = getattr(self, "v4l2", False)
        son_coz = 0.0
        while not self.dur:
            if v4l2:
                # V4L2 kamerada tamponu surekli bosalt (sifir gecikme), ama CPU'yu bogmamak icin en cok ~14 Hz decode et
                ok = self.cap.grab()
                if ok:
                    simdi = time.monotonic()
                    if simdi - son_coz < 0.070:
                        continue
                    ok, fr = self.cap.retrieve()
                    son_coz = simdi
                else:
                    fr = None
            else:
                ok, fr = self.cap.read()
            if not ok and self.taklit_fps:
                self.bitti = True                                  # taklit video bitti
                return
            if self.taklit_fps:
                time.sleep(1 / self.taklit_fps)
            if not ok:
                self.okuma_hatasi += 1
                if self.okuma_hatasi % 50 == 1:
                    log(f"UYARI: kameradan kare okunamadi ({self.okuma_hatasi}. kez)")
                if self.ag_adres and self.okuma_hatasi % 20 == 0:
                    # ag akisi koptu (telefon/aktarma yeniden basladi): baglantiyi yeniden ac
                    self.cap.release()
                    self.cap = cv2.VideoCapture(self.ag_adres, cv2.CAP_FFMPEG)
                    log(f"UYARI: ag akisi yeniden acildi: {'basarili' if self.cap.isOpened() else 'acilamadi'}")
                    if not self.cap.isOpened():
                        time.sleep(1)
                time.sleep(0.05)
                continue
            if self.okuma_hatasi:
                log(f"kaynak geri geldi ({self.okuma_hatasi} basarisiz okumadan sonra)")
                self.okuma_hatasi = 0
            with self.kilit:
                self.son = (fr, time.time(), no)
            no += 1

    def _oku_mjpeg(self):
        """HTTP MJPEG akisindan ham JPEG karelerini (FFD8..FFD9) decode etmeden ayirir; en son kareyi saklar."""
        no = 0
        while not self.dur:
            try:
                with urllib.request.urlopen(self.ag_adres, timeout=5) as resp:
                    if self.okuma_hatasi:
                        log(f"kaynak geri geldi ({self.okuma_hatasi} basarisiz baglantidan sonra)")
                        self.okuma_hatasi = 0
                    buf = bytearray()
                    while not self.dur:
                        parca = resp.read(32768)
                        if not parca:
                            break
                        buf.extend(parca)
                        # Tamamlanmis son JPEG'i bul; arada birikmis eskileri atla
                        son_jpg = None
                        while True:
                            bas = buf.find(b"\xff\xd8")
                            if bas < 0:
                                if len(buf) > 4096:
                                    del buf[:-2]
                                break
                            bit = buf.find(b"\xff\xd9", bas + 2)
                            if bit < 0:
                                if bas > 0:
                                    del buf[:bas]
                                break
                            son_jpg = bytes(buf[bas:bit + 2])
                            del buf[:bit + 2]
                            no += 1
                        if son_jpg is not None:
                            with self.kilit:
                                self._son_jpg = (son_jpg, time.time(), no - 1)
            except Exception as e:
                self.okuma_hatasi += 1
                if self.okuma_hatasi % 10 == 1:
                    log(f"UYARI: MJPEG akisi okunamadi ({self.okuma_hatasi}. kez): {e}")
                time.sleep(0.5)

    def en_son(self, yeni_cek=True):
        if getattr(self, "tek_kare", False):
            if not yeni_cek:
                with self.kilit:
                    return self.son
            try:
                with urllib.request.urlopen(self.ag_adres, timeout=3) as resp:
                    jpg = resp.read()
                t = time.time()
                fr = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                if fr is not None:
                    if self.okuma_hatasi:
                        log(f"kaynak geri geldi ({self.okuma_hatasi} basarisiz denemeden sonra)")
                        self.okuma_hatasi = 0
                    with self.kilit:
                        no = self._tek_no
                        self._tek_no += 1
                        self.son = (fr, t, no)
                        return self.son
            except Exception as e:
                self.okuma_hatasi += 1
                if self.okuma_hatasi % 10 == 1:
                    log(f"UYARI: tek kare alinamadi ({self.okuma_hatasi}. kez): {e}")
                time.sleep(0.3)
            with self.kilit:
                return self.son
        with self.kilit:
            if getattr(self, "_son_jpg", None) is not None and self._son_jpg[0] is not None:
                jpg, t, no = self._son_jpg
                if no == self._cozulen_no:
                    return self.son
            else:
                return self.son
        fr = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if fr is not None:
            with self.kilit:
                self.son = (fr, t, no)
                self._cozulen_no = no
        return self.son

    def en_son_gri_kucuk(self):
        """Gorsel takip icin kucuk gri kare (~1,5 ms: libjpeg 1/4 olcekli okuma)."""
        if getattr(self, "tek_kare", False):
            try:
                with urllib.request.urlopen(self.ag_adres, timeout=2) as resp:
                    jpg = resp.read()
                t = time.time()
                gri = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
                return gri, t
            except Exception:
                return None, 0.0
        fr, t, _ = self.en_son(yeni_cek=False)
        return fr, t

    def sirali(self):
        """(kare, zaman_sn, ad) uretir; zaman yapay: sira x --kare-arasi."""
        if self.dosyalar is not None:
            for i, p in enumerate(self.dosyalar):
                fr = cv2.imread(p)
                if fr is None:
                    log("UYARI: okunamadi, atlandi:", p)
                    continue
                yield fr, i * self.a.kare_arasi, os.path.basename(p)
        else:
            i = 0
            while True:
                ok, fr = self.cap.read()
                if not ok or (self.a.n and i >= self.a.n):
                    break
                yield fr, i * self.a.kare_arasi, f"kare_{i:05d}"
                i += 1


def bulunan_yon(Htop):
    """Kare pikseli -> harita pikseli donusumunden karenin yonu (konum.py'nin yon tanimiyla: 0 = karenin ustu kuzey)."""
    p = cv2.perspectiveTransform(np.float32([[[K.IMG_W / 2, K.IMG_H / 2]], [[K.IMG_W / 2, K.IMG_H / 2 - 100]]]), Htop)
    v = p[1, 0] - p[0, 0]
    return math.degrees(math.atan2(v[0], -v[1])) % 360


class Takip:
    """Her kare icin ipucunu (yon, yer izi, onceki konum + belirsizligi) programin kendi gecmisinden kurar ve
    konum.konum_bul'u cagirir. Ipucu kurali modul aciklamasinda."""

    ALANLAR = ["kare_no", "ad", "zaman_sn", "kabul", "x_m", "y_m", "yon_derece", "yer_izi_m", "inlier", "olcek", "yontem",
               "onceki_x_m", "onceki_y_m", "onceki_hata_m", "yaricap_m", "sure_ms", "ag_ms", "son_islem_ms", "esle_ms",
               "oylama_ms", "n_sorgu", "n_harita", "n_esle"]

    def __init__(self, a, ag, harita):
        self.a, self.ag, self.harita = a, ag, harita
        self.temel = K.secenekler(["--test-seti", "-", "--cikti", "-"])   # konum.py'nin varsayilanlari, aynen
        self.temel.top_k = a.top_k
        self.yon, self.yer_izi = a.yon, a.yer_izi
        self.son_fix = None                # (x_m, y_m, zaman)
        self.iz = []                       # kabul edilen konumlar (x, y)
        self.son = None                    # son sonuc (ekran icin)
        self.sayac = dict(islenen=0, kabul=0)
        self.kilit = threading.Lock()
        self.vo = GorselTakip(a.kirp) if a.gorsel_takip == "acik" else None
        self.vo_toplam = [0.0, 0.0, 0.0]   # kumulatif (x_m, y_m, yon) kaymasi (XFeat sirasindaki hareketi korumak icin)
        self.vo_konum = None               # [x_m, y_m, yon, yer_izi, son_t, guvenli]
        self.genis_deneme = 0              # genis aramada eski aciya (or. 27 deg) kilitlenmeyi onler
        self.ardisik_red = 0               # ust uste red sayaci: 2 redde 15 sn beklemeden genise gec
        self.yazici = None
        if a.kayit:
            pathlib.Path(a.kayit).mkdir(parents=True, exist_ok=True)
            self.f = open(pathlib.Path(a.kayit) / "demo_kayit.csv", "w", newline="")
            self.yazici = csv.DictWriter(self.f, fieldnames=self.ALANLAR)
            self.yazici.writeheader()

    def vo_guncelle(self, fr, t):
        """Hafif gorsel takip adimi: son harita kilidi guncelse anlik konumu kaydirir."""
        if self.vo is None or fr is None:
            return
        with self.kilit:
            sf = self.son_fix
            vk = list(self.vo_konum) if self.vo_konum is not None else None
        if sf is None or (t - sf[2]) > 6.0:
            self.vo.sifirla()
            with self.kilit:
                if self.vo_konum is not None:
                    self.vo_konum[5] = False
            return
        yon = vk[2] if vk is not None else self.yon
        iz_m = vk[3] if vk is not None else self.yer_izi
        res = self.vo.adim(fr, yon, iz_m)
        if res is None:
            return
        dmx, dmy, dyon, s, _ = res
        x0, y0, gen, yuk = self.a.alan
        with self.kilit:
            self.vo_toplam[0] += dmx
            self.vo_toplam[1] += dmy
            self.vo_toplam[2] += dyon
            if self.vo_konum is not None:
                nx = max(x0 - 200.0, min(x0 + gen + 200.0, self.vo_konum[0] + dmx))
                ny = max(y0 - 200.0, min(y0 + yuk + 200.0, self.vo_konum[1] + dmy))
                nyon = (self.vo_konum[2] + dyon) % 360.0 if self.a.yon_takip == "acik" else self.vo_konum[2]
                niz = self.vo_konum[3] / s if self.a.olcek_takip == "acik" else self.vo_konum[3]
                niz = max(0.6 * self.a.yer_izi, min(1.6 * self.a.yer_izi, niz))
                self.vo_konum = [nx, ny, nyon, niz, t, True]

    def ipucu_kur(self, t):
        a, b = self.a, argparse.Namespace(**vars(self.temel))
        x0, y0, gen, yuk = a.alan
        with self.kilit:
            sf = self.son_fix
            vk = list(self.vo_konum) if self.vo_konum is not None else None
            yon_t, iz_t = self.yon, self.yer_izi
        vo_var = vk is not None and vk[5] and sf is not None and (t - sf[2]) <= 6.0
        if sf is None:
            belirsizlik = None
        elif vo_var:
            # Gorsel takip konumu tasiyor: taban hata daha dar, belirsizlik cok yavas buyur
            belirsizlik = max(a.takip_hata, 20.0 + 4.0 * max(0.0, t - sf[2]))
        else:
            belirsizlik = max(a.taban_hata, 20.0 + a.en_hiz * max(0.0, t - sf[2]))
        if belirsizlik is None or belirsizlik > a.genis_esik or self.ardisik_red >= 2:
            # kalkis, uzun sure ya da 2 ust uste red: 15 sn beklemeden basili alanin tamaminda 4 yonlu arama
            b.on_eleme, b.pencere = "kapali", max(gen, yuk) + 40
            o = (x0 + gen / 2, y0 + yuk / 2)
            belirsizlik = None
            adaylar = [a.yon % 360.0, (a.yon + 90.0) % 360.0, (a.yon + 180.0) % 360.0, (a.yon + 270.0) % 360.0]
            fark0 = abs(((self.yon - a.yon + 180.0) % 360.0) - 180.0)
            if fark0 > 15.0 and self.son_fix is not None and self.ardisik_red < 2:
                adaylar = [self.yon % 360.0] + adaylar
            yon_t = adaylar[self.genis_deneme % len(adaylar)]
            if self.genis_deneme > 0 or self.ardisik_red >= 2:
                iz_t = a.yer_izi
            self.genis_deneme += 1
        elif vo_var:
            b.on_eleme, b.onceki_hata = "acik", belirsizlik
            # Optik akis aktifken yon/olcek/egiklik payi dar (R ~165 m -> ~65 m, ~5x az harita noktasi).
            # Bir karede tutmazsa vo_konum[5]=False olur ve sonraki kare normal genis yaricapla arar.
            b.yon_hata, b.olcek_hata, b.egiklik_payi, b.guvenlik_payi = 4.0, 0.05, 10.0, 10.0
            b.grup = 96
            o = (vk[0], vk[1])
            yon_t, iz_t = vk[2], vk[3]
            self.genis_deneme = 0
        else:
            b.on_eleme, b.onceki_hata = "acik", belirsizlik
            o = sf[:2]
            self.genis_deneme = 0
        ipucu = dict(yon_tahmin_derece=yon_t, yer_izi_tahmin_m=iz_t, onceki_x_m=o[0], onceki_y_m=o[1])
        return ipucu, b, belirsizlik

    def isle(self, fr, t, ad=""):
        with self.kilit:
            vo_bas = tuple(self.vo_toplam)
        img, _ = hazirla(fr, self.a.kirp)
        ipucu, b, belirsizlik = self.ipucu_kur(t)
        s = K.konum_bul(self.ag, img, ipucu, self.harita, b)
        gsd = self.harita[2]
        H = s.pop("donusum")
        m = s.pop("merkez_px")
        satir = dict(kare_no=self.sayac["islenen"], ad=ad, zaman_sn=round(t, 3), kabul=int(s["kabul"]),
                     yon_derece=round(ipucu["yon_tahmin_derece"], 2), yer_izi_m=round(ipucu["yer_izi_tahmin_m"], 1),
                     onceki_x_m=round(ipucu["onceki_x_m"], 2), onceki_y_m=round(ipucu["onceki_y_m"], 2),
                     onceki_hata_m="" if belirsizlik is None else round(belirsizlik, 1),
                     **{k: (round(v, 3) if isinstance(v, float) else ("" if v is None else v))
                        for k, v in s.items() if k in self.ALANLAR and k != "kabul"})
        kose_m = None
        if H is not None:
            kose_m = cv2.perspectiveTransform(np.float32([[[0, 0]], [[K.IMG_W, 0]], [[K.IMG_W, K.IMG_H]], [[0, K.IMG_H]]]),
                                              H)[:, 0] * gsd
        with self.kilit:
            self.sayac["islenen"] += 1
            if s["kabul"]:
                x, y = m[0] * gsd, m[1] * gsd
                satir.update(x_m=round(x, 2), y_m=round(y, 2))
                self.sayac["kabul"] += 1
                self.ardisik_red = 0
                self.son_fix = (x, y, t)
                self.iz.append((x, y))
                if self.a.yon_takip == "acik" and H is not None:
                    self.yon = bulunan_yon(H)
                if self.a.olcek_takip == "acik":
                    o = float(s["olcek"])
                    yeni = ipucu["yer_izi_tahmin_m"] * o
                    if 0.6 * self.a.yer_izi <= yeni <= 1.6 * self.a.yer_izi:
                        self.yer_izi = yeni
                    else:
                        log(f"UYARI: yer izi {yeni:.0f} m (olcek {o:.3f}) sinir disi, {self.yer_izi:.0f} m'de birakildi")
                # XFeat calisirken biriken VO hareketini ekle ki canli takip geriye sicramasin
                dvx = self.vo_toplam[0] - vo_bas[0]
                dvy = self.vo_toplam[1] - vo_bas[1]
                dvyon = self.vo_toplam[2] - vo_bas[2]
                self.vo_konum = [x + dvx, y + dvy, (self.yon + dvyon) % 360.0, self.yer_izi, t, True]
            else:
                self.ardisik_red += 1
                if self.iz and self.iz[-1] is not None:
                    self.iz.append(None)                               # bulunamayan kare: iz cizgisi burada kopar
                # Daraltilmis VO tahmini tutmadiysa bir sonraki karede normal cembere don
                if self.vo_konum is not None:
                    self.vo_konum[5] = False
            self.son = dict(satir=satir, kose_m=kose_m if s["kabul"] else None, belirsizlik=belirsizlik,
                            onceki=(ipucu["onceki_x_m"], ipucu["onceki_y_m"]), hizlandirici=self.ag.hizlandirici)
        if self.yazici:
            self.yazici.writerow(satir)
            self.f.flush()
        return satir

    def iz_temizle(self):
        with self.kilit:
            self.iz.clear()

    def durum(self):
        with self.kilit:
            return dict(son=self.son, iz=list(self.iz), sayac=dict(self.sayac), son_fix=self.son_fix,
                        vo_konum=list(self.vo_konum) if self.vo_konum is not None else None)

    def durum_json(self):
        d = self.durum()
        son = d["son"]
        satir = son["satir"] if son else None
        vk = d["vo_konum"]
        simdi = time.time()
        vo_aktif = bool(vk is not None and vk[5] and d["son_fix"] is not None and (simdi - d["son_fix"][2]) <= 6.0)
        return dict(
            alan=self.a.alan,
            islenen=d["sayac"]["islenen"],
            kabul_say=d["sayac"]["kabul"],
            kabul=bool(satir and satir["kabul"]),
            x_m=satir.get("x_m") if (satir and satir["kabul"]) else None,
            y_m=satir.get("y_m") if (satir and satir["kabul"]) else None,
            oy=int(satir["inlier"]) if satir else 0,
            sure_ms=round(float(satir["sure_ms"]), 0) if satir else 0,
            ag_ms=round(float(satir["ag_ms"]), 0) if satir else 0,
            yontem=satir["yontem"] if satir else "",
            yaricap_m=float(satir["yaricap_m"]) if (satir and satir["yaricap_m"] != "") else None,
            yon=float(satir["yon_derece"]) if satir else self.yon,
            yer_izi=float(satir["yer_izi_m"]) if satir else self.yer_izi,
            hizlandirici=bool(son["hizlandirici"]) if son else False,
            son_fix=list(d["son_fix"][:2]) if d["son_fix"] else None,
            belirsizlik=son["belirsizlik"] if son else None,
            kose_m=[[round(float(p[0]), 1), round(float(p[1]), 1)] for p in son["kose_m"]] if (son and son["kose_m"] is not None) else None,
            iz=[[round(p[0], 1), round(p[1], 1)] if p is not None else None for p in d["iz"][-120:]],
            vo_aktif=vo_aktif,
            vo_x=round(vk[0], 1) if vo_aktif else None,
            vo_y=round(vk[1], 1) if vo_aktif else None,
            vo_yon=round(vk[2], 1) if vo_aktif else None,
            vo_iz=round(vk[3], 1) if vo_aktif else None,
        )


class Ekran:
    """Sol: kameranin gordugu (kullanilan bolge cerceveli). Sag: kartin 2021 haritasinda basili alan, iz ve son konum.
    Yazilar ASCII (OpenCV'nin yazi tipi Turkce harf cizemiyor)."""

    def __init__(self, a):
        self.a = a
        im = cv2.imread(a.harita_gorsel)
        if im is None:
            sys.exit(f"HATA: harita resmi okunamadi: {a.harita_gorsel}")
        self.mpp = 2000.0 / im.shape[1]                       # gorsel 2 km'yi kapsar
        x0, y0, gen, yuk = a.alan
        self.HW = 720
        self.s = self.HW / gen                                # ekran pikseli / metre
        kes = im[int(y0 / self.mpp):int((y0 + yuk) / self.mpp), int(x0 / self.mpp):int((x0 + gen) / self.mpp)]
        self.harita = cv2.resize(kes, (self.HW, int(round(yuk * self.s))), interpolation=cv2.INTER_AREA)

    def px(self, x, y):
        return int(round((x - self.a.alan[0]) * self.s)), int(round((y - self.a.alan[1]) * self.s))

    def _harita_ve_yazi(self, d):
        m = self.harita.copy()
        iz = d["iz"]
        for i in range(1, len(iz)):
            if iz[i - 1] is not None and iz[i] is not None:
                cv2.line(m, self.px(*iz[i - 1]), self.px(*iz[i]), (0, 200, 0), 2, cv2.LINE_AA)
        for p in iz:
            if p is not None:
                cv2.circle(m, self.px(*p), 3, (0, 255, 0), -1, cv2.LINE_AA)
        son = d["son"]
        satir = son["satir"] if son else None
        if son and son["kose_m"] is not None:
            cv2.polylines(m, [np.int32([self.px(*p) for p in son["kose_m"]])], True, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(m, self.px(satir["x_m"], satir["y_m"]), 7, (0, 0, 255), -1, cv2.LINE_AA)
        elif d["son_fix"] is not None:
            p = self.px(*d["son_fix"][:2])
            cv2.circle(m, p, 7, (0, 140, 255), 2, cv2.LINE_AA)
            if son and son["belirsizlik"]:
                cv2.circle(m, p, int(son["belirsizlik"] * self.s), (0, 140, 255), 1, cv2.LINE_AA)
        if satir is None:
            yazi = [("Bekleniyor: ilk kare isleniyor (kalkis = butun alan)", (255, 255, 255))]
        else:
            if satir["kabul"]:
                yazi = [(f"BULUNDU  x={satir['x_m']:.0f} m  y={satir['y_m']:.0f} m   oy {satir['inlier']} (esik 60)", (0, 255, 0))]
            else:
                yazi = [(f"BILMIYORUM  oy {satir['inlier']} < 60  -> konum uydurulmaz", (0, 140, 255))]
            arama = "genis (butun alan)" if satir["onceki_hata_m"] == "" else \
                f"yerel +-{satir['onceki_hata_m']:.0f} m (R={float(satir['yaricap_m'] or 0):.0f} m)"
            hiz = "EVET (C7x)" if son["hizlandirici"] else "HAYIR (CPU)"
            yazi.append((f"arama: {arama}  yon {satir['yon_derece']:.0f} deg  iz {satir['yer_izi_m']:.0f} m", (230, 230, 230)))
            yazi.append((f"sure {satir['sure_ms']:.0f} ms (ag {satir['ag_ms']:.0f} ms, {hiz})  "
                         f"kare {d['sayac']['islenen']}  kabul {d['sayac']['kabul']}", (230, 230, 230)))
        return m, yazi

    def ciz_harita(self, d):
        """Yalniz harita + durum yazisi (tarayici sol kamerayi dogrudan 30 FPS gosterdiginde kullanilir)."""
        m, yazi = self._harita_ve_yazi(d)
        W, H = self.HW + 20, m.shape[0] + 150
        e = np.full((H, W, 3), 30, np.uint8)
        e[10:10 + m.shape[0], 10:10 + m.shape[1]] = m
        f = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(e, "kartta sakli harita: SWISSIMAGE 2021 (c) swisstopo  |  basili kagit: 2024",
                    (10, m.shape[0] + 32), f, 0.48, (200, 200, 200), 1, cv2.LINE_AA)
        y = m.shape[0] + 68
        for i, (t, r) in enumerate(yazi):
            cv2.putText(e, t, (10, y + i * 28), f, 0.62 if i == 0 else 0.52, r, 2 if i == 0 else 1, cv2.LINE_AA)
        return e

    def ciz(self, fr, d):
        m, yazi = self._harita_ve_yazi(d)
        W, H = 640 + 20 + self.HW + 20, max(480, m.shape[0]) + 190
        e = np.full((H, W, 3), 30, np.uint8)
        y_ust = 50
        if fr is not None:
            h, w = fr.shape[:2]
            x0, y0, cw, ch = kirp_kutusu(h, w, self.a.kirp)
            k = min(640 / w, 480 / h)
            g = cv2.resize(fr, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
            e[y_ust:y_ust + g.shape[0], 10:10 + g.shape[1]] = g
            cv2.rectangle(e, (10 + int(x0 * k), y_ust + int(y0 * k)), (10 + int((x0 + cw) * k), y_ust + int((y0 + ch) * k)),
                          (0, 220, 255), 2)
        hx = 640 + 30
        e[y_ust:y_ust + m.shape[0], hx:hx + m.shape[1]] = m
        f = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(e, "SAHIN | GNSS'siz gorsel konum | T3 Gemstone O1 kartinda canli", (10, 32), f, 0.8, (255, 255, 255), 2,
                    cv2.LINE_AA)
        cv2.putText(e, "kamera (cerceve = kullanilan bolge)", (10, y_ust + 480 + 22), f, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(e, "kartta sakli harita: SWISSIMAGE 2021 (c) swisstopo  |  basili kagit: 2024", (hx, y_ust + m.shape[0] + 22),
                    f, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        y = y_ust + max(480, m.shape[0]) + 60
        for i, (t, r) in enumerate(yazi):
            cv2.putText(e, t, (10, y + i * 32), f, 0.75 if i == 0 else 0.6, r, 2 if i == 0 else 1, cv2.LINE_AA)
        return e


class Yayin:
    """Tarayicidan izlenen akis (MJPEG veya canli HTML5 Canvas + JSON): http://<kart>:PORT/ ."""

    def __init__(self, port, canli_kamera_url=None, dur_cb=None, harita_img=None, durum_cb=None, cam_cb=None, temizle_cb=None):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        yayin = self
        self.jpg, self.kilit, self.yeni = None, threading.Lock(), threading.Condition()
        self.canli_kamera_url = canli_kamera_url
        self.dur_cb = dur_cb
        self.durum_cb = durum_cb
        self.cam_cb = cam_cb
        self.temizle_cb = temizle_cb
        self.harita_jpg = None
        if harita_img is not None:
            _, hb = cv2.imencode(".jpg", harita_img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            self.harita_jpg = hb.tobytes()
            self.hw, self.hh = harita_img.shape[1], harita_img.shape[0]
        else:
            self.hw, self.hh = 720, 487

        class Isleyici(BaseHTTPRequestHandler):
            def log_message(self, *x):
                pass

            def do_GET(self):
                if self.path.startswith("/durum.json"):
                    veri = json.dumps(yayin.durum_cb() if yayin.durum_cb else {}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(veri)))
                    self.end_headers()
                    self.wfile.write(veri)
                elif self.path.startswith("/harita.jpg") and yayin.harita_jpg is not None:
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "max-age=3600")
                    self.send_header("Content-Length", str(len(yayin.harita_jpg)))
                    self.end_headers()
                    self.wfile.write(yayin.harita_jpg)
                elif self.path.startswith("/temizle"):
                    if yayin.temizle_cb:
                        yayin.temizle_cb()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.end_headers()
                    self.wfile.write(b"ok\n")
                elif self.path.startswith("/dur"):
                    if yayin.dur_cb:
                        yayin.dur_cb()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.end_headers()
                    self.wfile.write(b"durduruluyor\n")
                elif self.path.startswith("/cam") and yayin.cam_cb is not None:
                    # Karta dogrudan takili USB kamera icin hafif (~10 FPS, 640x480) MJPEG akisi
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    try:
                        while True:
                            fr = yayin.cam_cb()
                            if fr is not None:
                                h, w = fr.shape[:2]
                                if w > 640:
                                    fr = cv2.resize(fr, (640, int(h * 640 / w)), interpolation=cv2.INTER_AREA)
                                ok, b = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 65])
                                if ok:
                                    j = b.tobytes()
                                    self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                                                     str(len(j)).encode() + b"\r\n\r\n" + j + b"\r\n")
                                    self.wfile.flush()
                            time.sleep(0.10)
                    except (BrokenPipeError, ConnectionResetError):
                        return
                elif self.path.startswith("/akis"):
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    try:
                        son_gonderilen = None
                        while True:
                            with yayin.yeni:
                                if yayin.jpg is son_gonderilen:
                                    yayin.yeni.wait(timeout=2)
                                j = yayin.jpg
                            if j is None:
                                continue
                            son_gonderilen = j
                            self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                                             str(len(j)).encode() + b"\r\n\r\n" + j + b"\r\n")
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        return
                else:
                    if yayin.canli_kamera_url:
                        html = (
                            "<!doctype html><html><head><meta charset='utf-8'><title>SAHIN Canli</title>"
                            "<style>body{margin:0;background:#1e1e1e;color:#eee;font-family:sans-serif;padding:10px}"
                            "h2{margin:0 0 10px 0;font-size:20px}.row{display:flex;gap:14px;align-items:flex-start}"
                            ".cam{position:relative;flex:1;max-width:48%;background:#000}"
                            ".cam img{width:100%;display:block}"
                            ".cerceve{position:absolute;top:0;bottom:0;left:50%;transform:translateX(-50%);"
                            "aspect-ratio:4/3;height:100%;border:3px solid #ffd400;box-sizing:border-box;pointer-events:none}"
                            ".map{flex:1.15;max-width:52%}canvas{width:100%;display:block;border-radius:4px}"
                            ".alt{font-size:13px;color:#bbb;margin-top:6px}"
                            ".durum{margin-top:8px;padding:10px 12px;background:#262626;border-radius:6px;line-height:1.5}"
                            ".bas{font-size:19px;font-weight:700}.det{font-size:14px;color:#ddd}</style></head><body>"
                            "<h2>SAHIN | GNSS'siz gorsel konum | T3 Gemstone O1 kartinda canli "
                            "<button onclick=\"fetch('/temizle')\" style='float:right;background:#333;color:#eee;"
                            "border:1px solid #666;border-radius:4px;padding:4px 10px;cursor:pointer;font-size:13px'>"
                            "Izi Temizle</button></h2>"
                            "<div class='row'>"
                            f"<div class='cam'><img src='{yayin.canli_kamera_url}'><div class='cerceve'></div>"
                            "<div class='alt'>canli kamera (sari cerceve = kullanilan 4:3 bolge)</div></div>"
                            "<div class='map'>"
                            f"<canvas id='c' width='{yayin.hw}' height='{yayin.hh}'></canvas>"
                            "<div class='alt'>kartta sakli harita: SWISSIMAGE 2021 (c) swisstopo | basili kagit: 2024 "
                            "| <span style='color:#ff4444'>&#9679; harita kilidi</span> "
                            "<span style='color:#00e5ff'>&#9675; anlik gorsel takip</span></div>"
                            "<div class='durum'><div id='b' class='bas'>Bekleniyor...</div>"
                            "<div id='d1' class='det'></div><div id='d2' class='det'></div></div>"
                            "</div></div>"
                            "<script>"
                            "const c=document.getElementById('c'),x=c.getContext('2d'),img=new Image();"
                            "let yuk=false, sonD=null, sm=null;"
                            "img.onload=()=>{yuk=true; x.drawImage(img,0,0,c.width,c.height);}; img.src='/harita.jpg';"
                            "function px(a,mx,my){return [(mx-a[0])*c.width/a[2], (my-a[1])*c.height/a[3]];}"
                            "function aciLerp(a,b,t){let d=((b-a+540)%360)-180; return (a+d*t+360)%360;}"
                            "function yaziGuncelle(d){"
                            "const b=document.getElementById('b'),d1=document.getElementById('d1'),d2=document.getElementById('d2');"
                            "if(d.islenen===0){b.style.color='#fff';b.textContent='Bekleniyor: ilk kare isleniyor...';}"
                            "else if(d.kabul){b.style.color='#00ff66';const tx=d.vo_aktif?d.vo_x:d.x_m,ty=d.vo_aktif?d.vo_y:d.y_m;"
                            "b.textContent=`BULUNDU  x=${Math.round(tx)} m  y=${Math.round(ty)} m   oy ${d.oy} (esik 60)`;}"
                            "else if(d.vo_aktif){b.style.color='#00e5ff';"
                            "b.textContent=`GORSEL TAKIP  x=${Math.round(d.vo_x)} m  y=${Math.round(d.vo_y)} m  (harita kilidi tazeleniyor)`;}"
                            "else{b.style.color='#ff9800';b.textContent=`BILMIYORUM  oy ${d.oy} < 60  -> konum uydurulmaz`;}"
                            "d1.textContent=`arama: ${d.yontem||'-'}${d.yaricap_m?' (R='+Math.round(d.yaricap_m)+' m)':''}  yon ${Math.round(d.yon)} deg  yer izi ${Math.round(d.yer_izi)} m`;"
                            "d2.textContent=`harita kilidi: ${d.sure_ms} ms (ag ${d.ag_ms} ms, ${d.hizlandirici?'C7x':'CPU'})  |  kare ${d.islenen}  kabul ${d.kabul_say}`;}"
                            "function kareCiz(){requestAnimationFrame(kareCiz); const d=sonD; if(!yuk||!d||!d.alan)return;"
                            "x.drawImage(img,0,0,c.width,c.height); const a=d.alan,s=c.width/a[2];"
                            "x.strokeStyle='#00c800';x.lineWidth=2.5;x.beginPath();let ac=false;"
                            "for(const p of (d.iz||[])){if(!p){ac=false;continue;}const [u,v]=px(a,p[0],p[1]);"
                            "if(!ac){x.moveTo(u,v);ac=true;}else x.lineTo(u,v);}x.stroke();"
                            "x.fillStyle='#00ff00';for(const p of (d.iz||[])){if(!p)continue;const[u,v]=px(a,p[0],p[1]);"
                            "x.beginPath();x.arc(u,v,3,0,6.29);x.fill();}"
                            "if(d.kose_m){x.strokeStyle='#ffff00';x.lineWidth=2;x.beginPath();"
                            "d.kose_m.forEach((p,i)=>{const[u,v]=px(a,p[0],p[1]);i?x.lineTo(u,v):x.moveTo(u,v);});x.closePath();x.stroke();}"
                            "if(d.kabul&&d.x_m!=null){const[u,v]=px(a,d.x_m,d.y_m);x.fillStyle='#ff2222';x.beginPath();x.arc(u,v,6.5,0,6.29);x.fill();}"
                            "else if(d.son_fix){const[u,v]=px(a,d.son_fix[0],d.son_fix[1]);x.strokeStyle='#ff8c00';x.lineWidth=2;"
                            "x.beginPath();x.arc(u,v,7,0,6.29);x.stroke();"
                            "if(d.belirsizlik){x.lineWidth=1;x.beginPath();x.arc(u,v,d.belirsizlik*s,0,6.29);x.stroke();}}"
                            "if(d.vo_aktif&&d.vo_x!=null){"
                            "if(!sm||Math.hypot(d.vo_x-sm.x,d.vo_y-sm.y)>150){sm={x:d.vo_x,y:d.vo_y,yon:d.vo_yon||0,iz:d.vo_iz||350};}"
                            "else{sm.x+=(d.vo_x-sm.x)*0.30; sm.y+=(d.vo_y-sm.y)*0.30; sm.yon=aciLerp(sm.yon,d.vo_yon||0,0.30); sm.iz+=(d.vo_iz-sm.iz)*0.25;}"
                            "const[u,v]=px(a,sm.x,sm.y), gw=sm.iz*s, gh=gw*0.75, rad=sm.yon*Math.PI/180;"
                            "x.save();x.translate(u,v);x.rotate(rad);x.strokeStyle='#00e5ff';x.lineWidth=2;"
                            "x.strokeRect(-gw/2,-gh/2,gw,gh);x.restore();"
                            "x.strokeStyle='#00e5ff';x.lineWidth=3;x.beginPath();x.arc(u,v,9,0,6.29);x.stroke();}"
                            "else{sm=null;}}"
                            "requestAnimationFrame(kareCiz);"
                            "async function poll(){while(true){try{const r=await fetch('/durum.json',{cache:'no-store'});"
                            "if(r.ok){const d=await r.json();sonD=d;yaziGuncelle(d);}}catch(e){}"
                            "await new Promise(r=>setTimeout(r,150));}} poll();"
                            "</script></body></html>"
                        ).encode("utf-8")
                    else:
                        html = b"<html><body style='margin:0;background:#1e1e1e'><img src='/akis' style='width:100%'></body></html>"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(html)

        self.sunucu = ThreadingHTTPServer(("0.0.0.0", port), Isleyici)
        threading.Thread(target=self.sunucu.serve_forever, daemon=True).start()
        log(f"ekran: tarayicida http://<kartin-adresi>:{port}/")

    def koy(self, e):
        ok, b = cv2.imencode(".jpg", e, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with self.yeni:
            self.jpg = b.tobytes()
            self.yeni.notify_all()


def main(argv=None):
    a = secenekler(argv)
    log(f"yer izi {a.yer_izi:.0f} m (kullanilan bolge genisligi, arazi), baslangic yonu {a.yon:.0f} deg, alan {a.alan}")
    z = np.load(a.harita)
    H_nokta, H_tanim, gsd = z["nokta"].astype(np.float32), z["tanim"].astype(np.float32), float(z["gsd"])
    if a.harita_seyrek > 0:
        eski_n = len(H_nokta)
        H_nokta, H_tanim = harita_seyrelt(H_nokta, H_tanim, a.harita_seyrek)
        log(f"harita seyreltildi ({a.harita_seyrek} px): {eski_n} -> {len(H_nokta)} nokta | top_k={a.top_k} | gorsel_takip={a.gorsel_takip}")
    temel = K.secenekler(["--test-seti", "-", "--cikti", "-"])
    harita = (H_nokta, H_tanim, gsd, K.KaroluHarita(H_nokta, H_tanim, temel.karo))
    ag = K.Ag(a.model, a.derlenmis, a.arka)
    takip = Takip(a, ag, harita)
    ekran = Ekran(a)
    dur, isci_th, vo_th = threading.Event(), None, None
    kaynak = Kaynak(a)
    def _durdur(*_):
        dur.set()
        kaynak.dur = True
    signal.signal(signal.SIGTERM, _durdur)
    yayin = Yayin(int(a.goster.split(":")[1]), a.canli_kamera_url, _durdur,
                  harita_img=ekran.harita, durum_cb=takip.durum_json,
                  cam_cb=lambda: kaynak.en_son(yeni_cek=False)[0],
                  temizle_cb=takip.iz_temizle) if a.goster.startswith("web:") else None
    pencere = a.goster == "pencere"
    kayit_dir = pathlib.Path(a.kayit) if a.kayit else None

    def goster(e, no=None, web_e=None):
        if yayin and not a.canli_kamera_url:
            yayin.koy(e if web_e is None else web_e)
        if pencere:
            cv2.imshow("Sahin demo", e)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                raise KeyboardInterrupt
        if kayit_dir and a.kayit_goruntu and no is not None:
            cv2.imwrite(str(kayit_dir / f"ekran_{no:05d}.jpg"), e, [cv2.IMWRITE_JPEG_QUALITY, 85])

    try:
        if not kaynak.canli:
            for fr, t, ad in kaynak.sirali():
                if dur.is_set():
                    break
                takip.vo_guncelle(fr, t)
                s = takip.isle(fr, t, ad)
                goster(ekran.ciz(fr, takip.durum()), s["kare_no"])
                log(f"{ad}: {'KABUL' if s['kabul'] else 'yok  '} oy {s['inlier']:4d} {s['yontem']:5s} "
                    f"x {s.get('x_m', '')} y {s.get('y_m', '')}  {s['sure_ms']:.0f} ms")
        else:
            isleniyor = threading.Event()

            def isci():
                son_no = -1
                while not dur.is_set():
                    fr, t, no = kaynak.en_son(yeni_cek=True)
                    if fr is None or no == son_no:
                        isleniyor.clear()
                        time.sleep(0.02)
                        continue
                    isleniyor.set()
                    son_no = no
                    s = takip.isle(fr, t, f"kare_{no:05d}")
                    log(f"kare {no}: {'KABUL' if s['kabul'] else 'yok  '} oy {s['inlier']:4d} {s['yontem']:5s} "
                        f"{s['sure_ms']:.0f} ms")
            isci_th = threading.Thread(target=isci, daemon=True)
            isci_th.start()

            if a.gorsel_takip == "acik":
                def vo_isci():
                    while not dur.is_set():
                        t0 = time.perf_counter()
                        gri, t = kaynak.en_son_gri_kucuk()
                        if gri is not None:
                            takip.vo_guncelle(gri, t)
                        kalan = 0.18 - (time.perf_counter() - t0)
                        if kalan > 0:
                            time.sleep(kalan)
                vo_th = threading.Thread(target=vo_isci, daemon=True)
                vo_th.start()

            son_islenen = -1
            son_cizim = 0.0
            ayri_cam = bool(a.canli_kamera_url)
            while not dur.is_set() and not (kaynak.bitti and not isleniyor.is_set()):
                d = takip.durum()
                yeni_sonuc = d["sayac"]["islenen"] != son_islenen
                simdi = time.perf_counter()
                # ayri_cam aciksa tarayici /durum.json ile 10 Hz cizer (kart %0 cizim yuku);
                # kart yalniz --kayit-goruntu varsa yeni konum karesinde 1 kez diske yazar.
                if (not ayri_cam and (yeni_sonuc or simdi - son_cizim >= 0.5)) or (ayri_cam and yeni_sonuc and (pencere or a.kayit_goruntu)):
                    fr, _, _ = kaynak.en_son(yeni_cek=False)
                    goster(ekran.ciz(fr, d), d["sayac"]["islenen"] if (a.kayit_goruntu and yeni_sonuc) else None)
                    son_cizim = simdi
                if yeni_sonuc:
                    son_islenen = d["sayac"]["islenen"]
                time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        dur.set()
        kaynak.dur = True
        if vo_th is not None:
            vo_th.join(timeout=3)
        if isci_th is not None:
            isci_th.join(timeout=15)
        takip.ag = None
        K._ag_kapat(ag)
    d = takip.durum()["sayac"]
    log(f"bitti: {d['islenen']} kare islendi, {d['kabul']} kabul")


if __name__ == "__main__":
    main()
