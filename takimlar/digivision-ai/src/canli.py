"""Canlı demo: kamera -> TIDL tespit -> takip/sayım -> tarayıcıda MJPEG yayını.

Kaynaklar:
  --kaynak imx219        RPi Kamera V2 (CSI0), TI ISP (tiovxisp) ile
  --kaynak /dev/videoN   USB kamera
  --kaynak dosya.mp4     video dosyası (masaüstünde deneme için)
Tarayıcı: http://<kart-ip>:8080/
Kamera boru hattı T3 Gemstone examples/ai (Apache-2.0) örneğinden uyarlanmıştır.
"""
import argparse
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tespit import Tespitci, ciz, sinif_nms  # noqa: E402
from takip import Takipci, _iou  # noqa: E402
from kamera_hareketi import KameraHareketi  # noqa: E402

def imx219(w, h, bicim='NV12'):
    """IMX219 (CSI0) -> VPAC ISP (Bayer->NV12, 2A) -> VPAC ölçekleyici (w x h) -> appsink.
    Küçültme donanımda yapılır: canlı kipte kare doğrudan model boyutunda (960x540) gelir, A53'te
    yeniden boyutlandırma kalmaz. bicim='NV12' iken renk çevirme OpenCV'de (NEON, çok çekirdek),
    'BGR' iken GStreamer videoconvert'te (tek çekirdek, yavaş) yapılır.
    Not: tiovxmultiscaler ROI kırpması SDK 10/11'de hatalı (TI E2E 1531570); kesitler A53'te kırpılır."""
    son = ('video/x-raw,format=NV12 ! appsink drop=true sync=false max-buffers=1' if bicim == 'NV12' else
           'videoconvert ! video/x-raw,format=BGR ! appsink drop=true sync=false max-buffers=1')
    return ('v4l2src device=/dev/video-imx219-cam0 ! '
            'video/x-bayer,width=1920,height=1080,format=rggb ! '
            'tiovxisp sink_0::device=/dev/v4l-subdev2 sensor-name=SENSOR_SONY_IMX219_RPI '
            'dcc-isp-file=/opt/imaging/imx219/linear/dcc_viss_1920x1080.bin '
            'sink_0::dcc-2a-file=/opt/imaging/imx219/linear/dcc_2a_1920x1080.bin format-msb=7 ! '
            f'tiovxmultiscaler ! video/x-raw,format=NV12,width={w},height={h} ! '
            'queue leaky=2 max-size-buffers=1 ! ' + son)


def usb(dev):
    return (f'v4l2src device={dev} ! video/x-raw,format=YUY2,width=1280,height=720,framerate=30/1 ! '
            'videoconvert ! video/x-raw,format=BGR ! appsink drop=true sync=false max-buffers=1')


class Kaynak:
    """Kamera ayrı iş parçacığında okunur, yalnız EN YENİ kare tutulur: model kameradan yavaşsa
    eski kareler sıraya girmez, ekrandaki görüntü geriden gelmez."""
    def __init__(self, k, cozunurluk=(1920, 1080), bicim='NV12', bellek=False):
        self.dosya = os.path.isfile(k)
        self.nv12 = False
        self.bellek = None
        if self.dosya:
            self.cap = cv2.VideoCapture(k)
            if bellek:  # klip önceden çözülür: A53'te yazılım H.264 çözme tespitle yarışmaz (kamerada ISP yapar)
                # Kareler YUV420 (I420) tutulur: BGR'nin yarısı yer; okurken BGR'ye çevirme ~9 ms (NEON).
                self.bellek, toplam = [], 0
                sinir = float(os.environ.get('BELLEK_GB', '1.2')) * 1e9
                print('kaynak: klip belleğe alınıyor (1080p klipte 10 sn video ~10 sn sürer)...', flush=True)
                while toplam < sinir:
                    ok, kare = self.cap.read()
                    if not ok:
                        break
                    if len(self.bellek) % 100 == 99:
                        print(f'kaynak: {len(self.bellek) + 1} kare yüklendi...', flush=True)
                    y = cv2.cvtColor(kare, cv2.COLOR_BGR2YUV_I420)
                    self.bellek.append(y); toplam += y.nbytes
                fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
                print(f'kaynak: {len(self.bellek)} kare ({len(self.bellek) / fps:.0f} sn) belleğe alındı'
                      + (' (sınıra ulaşıldı, klip başa sararak oynar)' if toplam >= sinir else ''), flush=True)
        elif k == 'imx219':
            self.cap = cv2.VideoCapture(imx219(*cozunurluk, bicim), cv2.CAP_GSTREAMER)
            self.nv12 = bicim == 'NV12'
            if not self.cap.isOpened() and bicim == 'NV12':  # OpenCV NV12 kabul etmezse BGR yoluna dön
                self.cap = cv2.VideoCapture(imx219(*cozunurluk, 'BGR'), cv2.CAP_GSTREAMER)
                self.nv12 = False
        else:
            self.cap = cv2.VideoCapture(usb(k), cv2.CAP_GSTREAMER)
        if not self.cap.isOpened():
            raise SystemExit(f'kaynak açılamadı: {k}')
        self.kare, self.sira, self.kosul = None, 0, threading.Condition()
        self.bitti = threading.Event()
        self.is_ = threading.Thread(target=self._dongu, daemon=True)
        self.is_.start()

    def kapat(self):
        self.bitti.set()
        self.is_.join(timeout=3)
        self.cap.release()

    def _dongu(self):
        # Dosya kaynağı videonun kendi hızında oynatılır (gerçek zaman). Çözme kare süresinden uzun
        # sürerse beklemeden devam eder; kareler atlanmaz, video yavaşlar.
        fps = self.cap.get(cv2.CAP_PROP_FPS) if self.dosya else 0
        aralik = 1.0 / fps if 1 <= fps <= 120 else 1 / 30
        sonraki = time.perf_counter()
        while not self.bitti.is_set():
            k = self._oku()
            if k is None:
                time.sleep(0.01); continue
            with self.kosul:
                self.kare, self.sira = k, self.sira + 1
                self.kosul.notify_all()
            if self.dosya:
                sonraki = max(sonraki + aralik, time.perf_counter() - aralik)
                time.sleep(max(0.0, sonraki - time.perf_counter()))

    def son(self, onceki_sira):
        """onceki_sira'dan yeni bir kare gelene kadar bekle; (sıra, kare) döndür. Kapanışta (None, None)."""
        with self.kosul:
            self.kosul.wait_for(lambda: self.sira > onceki_sira or self.bitti.is_set(), timeout=1.0)
            if self.sira <= onceki_sira:
                return None, None
            return self.sira, self.kare

    def _oku(self):
        if self.bellek:
            self._b = (getattr(self, '_b', -1) + 1) % len(self.bellek)
            return cv2.cvtColor(self.bellek[self._b], cv2.COLOR_YUV2BGR_I420)
        ok, kare = self.cap.read()
        if ok and self.nv12 and kare.ndim == 2:  # (h*3/2, w) NV12 -> BGR
            kare = cv2.cvtColor(kare, cv2.COLOR_YUV2BGR_NV12)
        if not ok and self.dosya:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, kare = self.cap.read()
        return kare if ok else None


SAYFA = '''<!doctype html><meta charset="utf-8"><title>DUP1-DigiVision AI - T3 Gemstone O1</title>
<body style="margin:0;background:#111;color:#ddd;font:15px/1.45 sans-serif">
<img src="/video" style="width:100%;display:block">
<div style="padding:10px 16px">
<b style="color:#fff;font-size:17px">Nasıl çalışıyor?</b> &nbsp;
<span style="color:#ffa028">■ taşıt</span> &nbsp; <span style="color:#50dc3c">■ insan</span> &nbsp; #numara: takip kimliği
<ol style="margin:6px 0 8px 18px;padding:0">
<li><b>Kaynak:</b> 1080p drone görüntüsü (eğitimde görülmemiş) ya da kamera</li>
<li><b>Hassas kip:</b> kare %15 örtüşmeli 2×2 parçaya bölünür; uzaktaki küçük insanlar ~1,7 kat büyür</li>
<li><b>Model:</b> kendi eğittiğimiz YOLOX-s-lite, 960×544, INT8 — kartın <b>2 C7x/MMA hızlandırıcısında</b> (TIDL, 200/200 katman); iki çekirdek ardışık kareleri paralel işler</li>
<li><b>ARM CPU:</b> kutu çözme, NMS, parça sonuçlarını birleştirme</li>
<li><b>Takip ve sayım:</b> drone hareketi optik akışla telafi edilir; her nesneye numara, benzersiz sayım</li>
</ol>
<b>Resmî jüri betiği, kartta</b> (400 test görüntüsü, eğitimde yok): mAP@0.5 <b>0,796</b> · çok ölçekli 0,813 · tam kare kip <b>16,7 FPS</b>
</div>'''


def bekleme_karesi(metin):
    im = np.full((540, 960, 3), 24, np.uint8)
    cv2.putText(im, metin, (40, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return cv2.imencode('.jpg', im)[1].tobytes()


class Yayin(BaseHTTPRequestHandler):
    jpeg, sira = None, 0
    kilit = threading.Lock()

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == '/':
            sayfa = SAYFA.encode('utf-8')
            self.send_response(200); self.send_header('Content-Type', 'text/html'); self.end_headers()
            self.wfile.write(sayfa)
            return
        if self.path != '/video':
            self.send_error(404); return
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=kare')
        self.end_headers()
        try:
            while True:
                with Yayin.kilit:
                    j = Yayin.jpeg
                if j is not None:
                    self.wfile.write(b'--kare\r\nContent-Type: image/jpeg\r\n\r\n' + j + b'\r\n')
                time.sleep(0.03)
        except (BrokenPipeError, ConnectionResetError):
            pass


def bilgi_ciz(kare, fps, hizl_ms, arka, sayim, anlik, kip='canli'):
    s = [f'{arka} [{kip}]  {fps:4.1f} FPS  kare {hizl_ms:4.0f} ms',
         f'anlik: tasit (turuncu) {anlik[0]}  insan (yesil) {anlik[1]}',
         f'toplam (benzersiz): tasit {sayim[0]}  insan {sayim[1]}']
    cv2.rectangle(kare, (0, 0), (430, 70), (0, 0, 0), -1)
    for i, t in enumerate(s):
        cv2.putText(kare, t, (8, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    # Sağ üst: kartın adı ve kartın saati (her karede ilerler): görüntünün o an kartta üretildiğini gösterir.
    W = kare.shape[1]
    sag = [f'CANLI  {KART_ADI}', time.strftime('%d.%m.%Y %H:%M:%S')]
    cv2.rectangle(kare, (W - 300, 0), (W, 52), (0, 0, 0), -1)
    cv2.circle(kare, (W - 284, 16), 6, (0, 0, 255), -1)
    for i, t in enumerate(sag):
        cv2.putText(kare, t, (W - 270, 21 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return kare


KART_ADI = os.uname().nodename


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kaynak', default='imx219')
    ap.add_argument('--model', required=True)
    ap.add_argument('--artifacts', default=None)
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--guven', type=float, default=0.2)
    ap.add_argument('--cekirdekler', default='1,2', help="C7x çekirdekleri; '1' = tek")
    ap.add_argument('--bicim', default='NV12', choices=['NV12', 'BGR'], help='kamera çıkışı renk çevirme yolu')
    ap.add_argument('--cizim', default='tespit', choices=['tespit', 'iz'],
                    help='tespit: her karenin tüm tespitleri (+ eşleşen iz no); iz: yalnız onaylı izler')
    ap.add_argument('--kesitler', default='2', help="hassas kip: '2' = 2x2 (varsayılan), '2,3' = çok ölçekli (yavaş, daha doğru)")
    ap.add_argument('--bellek', action='store_true', help='video dosyası: kareleri önceden belleğe al (kısa klipler)')
    ap.add_argument('--cizim-esik', type=float, default=0.3, help='ekrana çizilecek en düşük skor')
    ap.add_argument('--kip', default='canli', choices=['canli', 'hassas', 'hibrit'],
                    help='canli: tam kare, ardışık kareler iki C7x\'e dağıtılır; hassas: her karede 2x2 kesit '
                         '(iki C7x\'e ikişer); hibrit: C7x_1 her kareyi tam işler, C7x_2 her karede bir kesiti '
                         'sırayla tarar, kesit sonuçları 0,5 sn tutulup tam kare sonuçlarıyla birleşir')
    a = ap.parse_args()

    # Yayın sunucusu en başta açılır: model ve klip yüklenirken tarayıcı "hazırlanıyor" karesini gösterir
    # (uzaktan port yönlendirmesinde bağlantı reddi mesajları da çıkmaz).
    Yayin.jpeg = bekleme_karesi('Hazirlaniyor: model ve kaynak yukleniyor...')
    threading.Thread(target=ThreadingHTTPServer(('0.0.0.0', a.port), Yayin).serve_forever, daemon=True).start()
    print(f'yayın sunucusu açık: http://<kart-ip>:{a.port}/ (hazırlanıyor)', flush=True)
    det = Tespitci(a.model, a.artifacts, tidl=not a.cpu, guven=a.guven,
                   cekirdekler=[int(x) for x in a.cekirdekler.split(',')])
    trk = Takipci()
    kamera = KameraHareketi()  # drone kaydığında izleri kameranın hareketiyle taşı (küçük hedeflerde kimlik korunur)
    # Canlı kipte VPAC kareyi model boyutuna indirir; hassas kip kesitler için tam çözünürlük ister.
    kesitler = tuple(int(x) for x in a.kesitler.split(','))
    kay = Kaynak(a.kaynak, (960, 540) if a.kip == 'canli' else (1920, 1080), a.bicim, a.bellek)
    kesit_onbellek = {}  # hibrit kip: kesit no -> (zaman, kutular, skorlar, sınıflar)
    print(f'{det.arka} ile çalışıyor ({a.kip}); tarayıcı: http://<kart-ip>:{a.port}/', flush=True)
    durum = {'son_sira': 0, 'fps': 0.0, 'onceki': time.perf_counter(), 'ms': 0.0}
    kilit = threading.Lock()
    alinan = [0]
    alim_kilidi = threading.Lock()
    dur = threading.Event()
    from concurrent.futures import ThreadPoolExecutor
    cizim_havuzu, bekleyen_cizim = ThreadPoolExecutor(2), threading.BoundedSemaphore(2)
    sonuc, sonuc_kosul = {}, threading.Condition()  # sıra no -> (kare, kutular, skorlar, sınıflar, ms)

    def isci(i):
        """Her iş parçacığı kendi C7x'iyle çalışır. Canlı kipte iki işçi ardışık kareleri
        paralel işler (çıkarım hızı ~2 kat); sonuçlar sıra numarasıyla yeniden sıralanır."""
        while not dur.is_set():
            with alim_kilidi:  # iki işçi aynı kareyi almasın
                sira, kare = kay.son(alinan[0])
                if kare is None:
                    continue
                alinan[0] = sira
            kare = kare.copy()
            t = time.perf_counter()
            if a.kip == 'hassas':
                k, s, c = det.tespit_hassas(kare, kesitler=kesitler, cekirdek=i)
            elif a.kip == 'hibrit' and i == 1:
                # C7x_2: sıradaki kesiti tara, önbelleğe yaz; ekranı C7x_1 günceller.
                H, W = kare.shape[:2]
                parcalar = det._parcalar(H, W, (2,), 0.15)
                no = sira % len(parcalar)
                kk, ss, cc = det._parca_isle(kare, parcalar[no], 1)
                with kilit:
                    kesit_onbellek[no] = (sira, kk, ss, cc)
                continue
            else:
                k, s, c = det.tespit(kare, i)
                if a.kip == 'hibrit':
                    with kilit:  # en çok 2 kare eski kesit sonuçları (yavaş kartta süre ölçütü bayat kutu bırakıyordu)
                        taze = [v for v in kesit_onbellek.values() if 0 <= sira - v[0] <= 2]
                    if taze:
                        k = np.concatenate([k] + [v[1] for v in taze]); s = np.concatenate([s] + [v[2] for v in taze])
                        c = np.concatenate([c] + [v[3] for v in taze])
                        t_ = sinif_nms(k, s, c, det.nms_esik)
                        k, s, c = k[t_], s[t_], c[t_]
            ms = (time.perf_counter() - t) * 1000
            km_hazir = kamera.hazirla(kare)  # küçültme işçilerde paralel
            with sonuc_kosul:  # takip sunum iş parçacığında, çizim/JPEG havuzda: C7x işçisi sonraki kareye geçer
                sonuc[sira] = (kare, k, s, c, ms, km_hazir)
                sonuc_kosul.notify()

    def sunum():
        """Tespit sonuçlarını sıra numarasıyla sırayla alır: kamera hareketi, takip, çizim, JPEG.
        Önceden bunlar işçilerin içindeydi; kare başına ~60 ms CPU işi sürerken C7x boş bekliyordu."""
        while not dur.is_set():
            with sonuc_kosul:
                sonuc_kosul.wait_for(lambda: sonuc or dur.is_set(), timeout=0.5)
                if not sonuc:
                    continue
                for eski in [x for x in sonuc if x <= durum['son_sira']]:
                    sonuc.pop(eski)  # daha yeni bir kare zaten gösterildi
                while len(sonuc) > 2:  # sunum geride kalırsa en eskileri atla (gecikme birikmesin)
                    sonuc.pop(min(sonuc))
                if not sonuc:
                    continue
                sira = min(sonuc)
                kare, k, s, c, ms, km_hazir = sonuc.pop(sira)
            durum['son_sira'] = sira
            izler = trk.guncelle(k, s, c, kamera.tahmin(kare, k, km_hazir))
            simdi = time.perf_counter()
            durum['fps'] = 0.9 * durum['fps'] + 0.1 / max(simdi - durum['onceki'], 1e-6)
            durum['onceki'], durum['ms'] = simdi, 0.9 * durum['ms'] + 0.1 * ms
            anlik = {0: int((c == 0).sum()), 1: int((c == 1).sum())}
            fps, mms, sayim = durum['fps'], durum['ms'], dict(trk.sayim)
            iz_kutu = np.array([z['kutu'] for z in izler], np.float32).reshape(-1, 4)
            iz_sinif = np.array([z['sinif'] for z in izler]); iz_id = [z['id'] for z in izler]
            if a.cizim == 'tespit':
                # Ekranda bu karenin TÜM tespitleri (bilgisayardaki değerlendirmeyle aynı); onaylı
                # (3 kare görülmüş) bir izle örtüşenlere iz numarası yazılır. Yalnız onaylı izleri
                # çizmek yeni görünen ya da hızlı hareket eden nesneleri birkaç kare kutusuz bırakıyordu.
                # Düşük skorlu (0,2-0,3) tespitler takipçiye eşleşme için verilir, ekrana çizilmez.
                g = np.asarray(s) >= a.cizim_esik
                kg, cg = np.asarray(k, np.float32).reshape(-1, 4)[g], np.asarray(c)[g]
                gos = [None] * len(kg)
                if len(kg) and len(iz_kutu):
                    m = _iou(kg, iz_kutu); j = m.argmax(1)
                    gos = [iz_id[j[d]] if m[d, j[d]] >= 0.3 else None for d in range(len(kg))]
                iz_kutu, iz_sinif, iz_id = kg, cg, gos
                anlik = {0: int((cg == 0).sum()), 1: int((cg == 1).sum())}
            if bekleyen_cizim.acquire(blocking=False):  # en çok 2 kare çiziliyor; fazlası atlanır (takip sürer)
                cizim_havuzu.submit(ciz_yayinla, sira, kare, iz_kutu, iz_sinif, iz_id, fps, mms, sayim, anlik)

    def ciz_yayinla(sira, kare, iz_kutu, iz_sinif, iz_id, fps, mms, sayim, anlik):
        try:
            _ciz_yayinla(sira, kare, iz_kutu, iz_sinif, iz_id, fps, mms, sayim, anlik)
        finally:
            bekleyen_cizim.release()

    def _ciz_yayinla(sira, kare, iz_kutu, iz_sinif, iz_id, fps, mms, sayim, anlik):
        # Yayın görüntüsü en çok 960 genişlik: A53'te büyük JPEG kodlaması pahalı.
        olcek = min(1.0, 960 / kare.shape[1])
        if olcek < 1:
            kare = cv2.resize(kare, (int(kare.shape[1] * olcek), int(kare.shape[0] * olcek)),
                              interpolation=cv2.INTER_AREA)
        if len(iz_kutu):
            ciz(kare, iz_kutu * olcek, None, iz_sinif, iz_id)
        bilgi_ciz(kare, fps, mms, det.arka, sayim, anlik, a.kip)
        ok, j = cv2.imencode('.jpg', kare, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with Yayin.kilit:
                if sira > Yayin.sira:  # paralel kodlamada eski kare yenisinin üstüne yazılmasın
                    Yayin.jpeg, Yayin.sira = j.tobytes(), sira

    n = len(det.oturumlar)  # hassas kipte de her C7x ayrı kare işler (kare düzeyinde boru hattı)
    if a.kip == 'hibrit' and n < 2:
        print('hibrit kip iki C7x ister; canlı kipe geçildi', flush=True)
        a.kip = 'canli'
    isciler = [threading.Thread(target=isci, args=(i,), daemon=True) for i in range(n)]
    isciler.append(threading.Thread(target=sunum, daemon=True))
    [t.start() for t in isciler]
    # Sinyal işleyicisi TIDL oturumları açıldıktan SONRA kurulur (TI kütüphaneleri SIGINT'i kendine
    # alır). Kapanışta işçilerin süren çıkarımı bitirmesi beklenir: hızlandırıcıyla iletişim yarıda
    # kesilirse kart yeniden başlatılmadan model açılamayabilir. kill -9 kullanmayın; SIGTERM yeterli.
    import signal
    for sg in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sg, lambda *_: dur.set())
    while not dur.is_set():
        time.sleep(0.2)
    print('kapatılıyor: süren çıkarımlar bitiriliyor', flush=True)
    for t in isciler:
        t.join(timeout=3)
    kay.kapat()
    det.oturumlar.clear()


if __name__ == '__main__':
    main()
