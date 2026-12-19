"""Canlı gösterim: kaynak görüntüyü kartta işler, kutuları ve kararı çizer, tarayıcıya MJPEG yayınlar.

Kaynak: kamera numarası (0), video dosyası ya da ağ akışı (ör. telefondan RTSP/HTTP).
Yayın: http://<kart-ip>:8765/  (kartın ekranı olmadığı için sonuç dizüstünde izlenir)
MAVLink (isteğe bağlı): --mavlink tcp:127.0.0.1:5762 -> aynı karttaki ArduPilot/SITL (SERIAL1)

Kararı veren katman iki türlüdür:
  varsayılan      karar.py: AUTO görevinde ilerlerken izolatör görülünce dur (GUIDED), incele, devam et
  --hat-takip     hat_takip.py: aracı hat haritası boyunca kendisi götürür, her direkte inceleme yapar

Örnek:
  sudo su; source /opt/t3-edgeai-env
  python3 src/canli.py --kaynak video.mp4 --mavlink tcp:127.0.0.1:5762 --arac plane
  python3 src/canli.py --kaynak video.mp4 --mavlink tcp:127.0.0.1:5762 --gorev-baslat --hat-takip sitl/hat.txt
"""
import argparse
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cikarim import Hattat  # noqa: E402
from hat_takip import HatHaritasi, HatTakip, HatTakipAyarlari, hat_dosyasi_oku  # noqa: E402
from karar import KararAyarlari, KararKatmani  # noqa: E402
from mavlink_mini import MavlinkGonderici  # noqa: E402
from pano import ASCII, Pano  # noqa: E402

RENK = {0: (60, 200, 255), 1: (80, 255, 80)}
AD = {0: "direk", 1: "izolator"}
son_jpeg = None
kare_no = 0
kilit = threading.Lock()


class Yayin(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
        self.end_headers()
        gonderilen = -1
        try:
            while True:
                with kilit:
                    veri, no = son_jpeg, kare_no
                if veri and no != gonderilen:  # yalnız yeni kareyi gönder (aynı kareyi tekrar yollayıp ağı doldurma)
                    self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\n\r\n" + veri + b"\r\n")
                    gonderilen = no
                time.sleep(0.03)
        except (BrokenPipeError, ConnectionResetError):
            pass


CANLI_ONEKLER = ("rtsp://", "rtmp://", "http://", "https://", "udp://", "tcp://", "srt://")


class CanliKaynak:
    """Kamera ya da ağ akışı (ör. DJI Fly'ın RTMP yayını, MediaMTX üzerinden RTSP): ayrı bir iş parçacığı kareleri
    sürekli okur ve yalnız en yenisini tutar. İşleme akıştan yavaş olduğunda OpenCV tamponunda biriken eski
    kareler gecikmeyi büyütmesin diye. Akış koparsa ya da henüz başlamadıysa yeniden bağlanmayı dener."""

    def __init__(self, kaynak):
        self.kaynak = kaynak
        self.kare, self.no, self.verilen = None, 0, 0
        self.kilit = threading.Condition()
        self.cap = self._ac()
        threading.Thread(target=self._oku, daemon=True).start()

    def _ac(self):
        # ağ akışında FFmpeg arka ucu: GStreamer arka ucu akış yokken boru hattı hatalarıyla günlüğü dolduruyordu
        if isinstance(self.kaynak, str):
            cap = cv2.VideoCapture(self.kaynak, cv2.CAP_FFMPEG)
        else:
            cap = cv2.VideoCapture(self.kaynak)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _oku(self):
        while True:
            ok, kare = self.cap.read() if self.cap.isOpened() else (False, None)
            if not ok:
                self.cap.release()
                time.sleep(1.0)
                self.cap = self._ac()
                continue
            with self.kilit:
                self.kare, self.no = kare, self.no + 1
                self.kilit.notify_all()

    def read(self, bekleme=5.0):
        """En yeni kareyi döndürür; daha önce verilmemiş bir kare gelene kadar en çok `bekleme` sn bekler."""
        with self.kilit:
            if not self.kilit.wait_for(lambda: self.no > self.verilen, timeout=bekleme):
                return False, None
            self.verilen = self.no
            return True, self.kare

    def get(self, ozellik):
        return self.cap.get(ozellik)


def ciz(kare, tespitler, durum, komut, fps, tidl, ag_ms, alt_satir=None, serit_goster=True):
    o = kare.shape[1] / 1280  # kare sonra 1280 genişliğe küçültülür; çizgi ve yazılar okunur kalsın
    for x1, y1, x2, y2, s, c in tespitler:
        if s < 0.3:
            continue
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(kare, p1, p2, RENK[c], max(2, round(2 * o)))
        cv2.putText(kare, f"{AD[c]} {s:.2f}", (p1[0], max(int(16 * o), p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55 * o, RENK[c], max(1, round(1.5 * o)), cv2.LINE_AA)
    if serit_goster:
        serit = f"{'C7x/TIDL' if tidl else 'CPU'} | {fps:.1f} FPS | ag {ag_ms:.0f} ms | durum: {durum}"
        cv2.rectangle(kare, (0, 0), (kare.shape[1], 28), (20, 20, 20), -1)
        cv2.putText(kare, serit, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1)
    if alt_satir:
        h = kare.shape[0]
        cv2.rectangle(kare, (0, h - 30), (kare.shape[1], h), (20, 20, 20), -1)
        cv2.putText(kare, alt_satir, (8, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1)
    if komut:
        cv2.putText(kare, f"KOMUT: {komut}".translate(ASCII), (8, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
    return kare


def main():
    global son_jpeg, kare_no
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", default="0")
    ap.add_argument("--model-dizini", default=str(Path(__file__).resolve().parent.parent / "model"))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--mavlink", default=None, help="tcp:ip:port ya da udp:ip:port (ör. tcp:127.0.0.1:5762)")
    ap.add_argument("--arac", default="plane", choices=["plane", "copter"])
    ap.add_argument("--gorev-baslat", action="store_true",
                    help="benzetim (SITL) için: aracı silahlandırıp AUTO görevini başlatır")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--dongu", action="store_true", help="video dosyası bitince başa sar (uzun ölçüm/gösterim)")
    ap.add_argument("--karar-bekleme", type=float, default=None,
                    help="görev başlatıldıktan sonra karar katmanının devreye girmesi için beklenecek sn "
                         "(VTOL kalkış ve geçiş sırasında araç durdurulmasın; --gorev-baslat ile varsayılan 25)")
    ap.add_argument("--kaynak-hizinda", action="store_true",
                    help="video dosyasını kendi kare hızında oynat (FPS göstergesi yine işleme hızını gösterir)")
    ap.add_argument("--hat-takip", default=None, metavar="HAT_DOSYASI",
                    help="hat takibi: aracı bu dosyadaki direkler boyunca götür (ör. sitl/hat.txt; --mavlink gerekir)")
    ap.add_argument("--yan-mesafe", type=float, default=8.0, help="hat takibinde hattın sağında uzaklık (m)")
    ap.add_argument("--ucus-irtifa", type=float, default=25.0, help="hat takibinde uçuş irtifası (m, eve göre)")
    ap.add_argument("--pano", action="store_true",
                    help="yayında kamera + hat haritası + olay akışını tek karede göster (1920x1080)")
    ap.add_argument("--juri-sonuc", default=None, metavar="SONUC_JSON",
                    help="panoda gösterilecek, olcum/calistir.py'nin bu kartta ürettiği sonuc.json")
    ap.add_argument("--kayit", default=None, metavar="KLASOR",
                    help="yayınlanan her kareyi zaman damgasıyla JPEG olarak kaydet; src/kayit_videoya.py "
                         "bunları gerçek zamanlı bir videoya çevirir (kartta ek kodlama yükü olmasın diye)")
    a = ap.parse_args()
    if a.hat_takip and not a.mavlink:
        sys.exit("--hat-takip için --mavlink gerekir")
    # pkill/systemd durdurduğunda da kayıt dosyası ve TIDL oturumu düzgün kapansın
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    # hat takibi kalkışın bitmesini kendisi bekler (BEKLE durumu)
    karar_bekleme = a.karar_bekleme if a.karar_bekleme is not None else (
        25.0 if a.gorev_baslat and not a.hat_takip else 0.0)

    kaynak = int(a.kaynak) if a.kaynak.isdigit() else a.kaynak
    canli_kaynak = isinstance(kaynak, int) or kaynak.startswith(CANLI_ONEKLER)
    if canli_kaynak:
        cap = CanliKaynak(kaynak)  # akış henüz başlamamış olabilir; gelene kadar bekler
        print(f"canlı kaynak: {a.kaynak} (yalnız en yeni kare işlenir)", flush=True)
    else:
        cap = cv2.VideoCapture(kaynak)
        if not cap.isOpened():
            sys.exit(f"kaynak açılamadı: {a.kaynak}")
    mav = None
    if a.mavlink:
        mav = MavlinkGonderici(a.mavlink)
        if a.gorev_baslat:
            mav.heartbeat()
            mav.mod_degistir(10 if a.arac == "plane" else 3)  # AUTO
            time.sleep(0.5)
            mav.silahlandir(zorla=True)
            print("SITL: AUTO + ARM gönderildi", flush=True)
    hattat = Hattat(Path(a.model_dizini), esik=0.25, cpu_zorla=a.cpu)
    if a.hat_takip:
        mav.telemetri_baslat()
        karar = HatTakip(HatHaritasi(hat_dosyasi_oku(a.hat_takip)),
                         HatTakipAyarlari(arac=a.arac, yan_mesafe=a.yan_mesafe, ucus_irtifa=a.ucus_irtifa), mav)
    else:
        karar = KararKatmani(KararAyarlari(arac=a.arac), mav)
    pano = Pano(karar if a.hat_takip else None, mav, a.arac, a.juri_sonuc) if a.pano else None
    sunucu = ThreadingHTTPServer(("0.0.0.0", a.port), Yayin)
    threading.Thread(target=sunucu.serve_forever, daemon=True).start()
    if a.kayit:
        Path(a.kayit).mkdir(parents=True, exist_ok=True)
    print(f"yayın: http://<kart-ip>:{a.port}/  | TIDL: {hattat.tidl_aktif}", flush=True)

    son_kalp, son_komut, son_komut_zamani = 0.0, None, 0.0
    sure_kuyrugu = []
    karar_basi = time.time() + karar_bekleme
    kare_araligi = 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 30.0) if a.kaynak_hizinda and not canli_kaynak else 0.0
    son_kare = 0.0
    try:
        while True:
            ok, kare = cap.read()
            if not ok:
                if canli_kaynak:  # akış kısa süre koptu ya da henüz başlamadı
                    print(f"{time.strftime('%H:%M:%S')} canlı kaynaktan kare gelmiyor, bekleniyor", flush=True)
                    continue
                if a.dongu:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
            bas = time.perf_counter()
            tespitler = hattat.tespit(kare)
            if time.time() < karar_basi:
                durum, komut = f"KALKIS ({karar_basi - time.time():.0f} sn)", None
            else:
                durum, komut = karar.guncelle(tespitler, kare.shape[1], kare.shape[0])
            sure_kuyrugu = (sure_kuyrugu + [time.perf_counter() - bas])[-30:]
            if komut:
                son_komut, son_komut_zamani = komut, time.time()
                print(f"{time.strftime('%H:%M:%S')} {durum}: {komut}", flush=True)
                if pano:
                    pano.olay(komut)
            if mav and time.time() - son_kalp > 1.0:
                mav.heartbeat()
                if a.hat_takip and mav.telemetri.ev_enlem is None:
                    mav.telemetri_baslat()  # SITL ev konumunu GPS kilidinden sonra belirler; gelene kadar iste
                son_kalp = time.time()
            fps = len(sure_kuyrugu) / max(sum(sure_kuyrugu), 1e-6)
            ag_ms = np.mean(hattat.direk.sureler[-5:] + hattat.izolator.sureler[-20:]) if hattat.direk.sureler else 0
            goster = son_komut if time.time() - son_komut_zamani < 3 else None
            alt_satir = karar.ozet() if a.hat_takip and not pano else None
            kucuk = cv2.resize(ciz(kare, tespitler, durum, goster, fps, hattat.tidl_aktif, ag_ms, alt_satir,
                                   serit_goster=pano is None), (1280, 720))
            if pano:
                kucuk = pano.ciz(kucuk, durum, fps, ag_ms, hattat.tidl_aktif)
            ok, jpeg = cv2.imencode(".jpg", kucuk, [cv2.IMWRITE_JPEG_QUALITY, 75])
            with kilit:
                son_jpeg = jpeg.tobytes()
                kare_no += 1
            if a.kayit:
                (Path(a.kayit) / f"{kare_no:06d}_{time.time():.3f}.jpg").write_bytes(son_jpeg)
            if kare_araligi:
                time.sleep(max(0.0, kare_araligi - (time.time() - son_kare)))
                son_kare = time.time()
    finally:
        hattat.kapat()
        sunucu.shutdown()


if __name__ == "__main__":
    main()
