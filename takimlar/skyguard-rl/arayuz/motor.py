"""SkyGuard-RL arayüzü: tespit/takip döngüsü, yayın ve kayıt.

Mevcut kod yeniden kullanılır:
  * tespit.Dedektor  — TIDL/CPU çıkarımı
  * takip.Takipci    — iz takibi ve hareket temelli İHA/kuş ayrımı
  * canli.Kaynak     — kamera/video okuma; canli.ciz / ciz_izler — kare üstü çizim

Tespit döngüsünü yavaşlatmamak için iş bölümü:
  algılama iş parçacığı : kare oku -> tespit -> takip -> hafif anlık görüntü (kopya yok)
  yayın iş parçacığı    : yalnızca izleyen varsa ya da kayıt açıksa çiz + JPEG + video/CSV yaz
"""

from __future__ import annotations

import csv
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import cv2

KOK = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(KOK / "src" / "skyguard"))
from canli import Kaynak, ciz, ciz_izler  # noqa: E402
from takip import Takipci, ayar_yukle, csv_yaz  # noqa: E402

# Arayüz paleti (BGR): güvenlik turuncusu #E8561C = İHA, soluk zeytin #66733A = kuş
PALET = {0: (28, 86, 232), 1: (58, 115, 102)}
KAGIT = (227, 235, 238)  # #EEEBE3

NEDEN_TR = {
    "havada asili": "asılı kalma",
    "sekil degisiyor": "şekil değişiyor",
    "kati govde": "katı gövde",
    "ani donus": "ani dönüş",
    "dikey hareket": "dikey hareket",
}


def neden_turkce(neden: str) -> str:
    if neden.startswith("kanat ") and neden.endswith("Hz"):
        return f"kanat çırpma {neden[6:-2]} Hz"
    return NEDEN_TR.get(neden, neden)


def tidl_neden(hata: str | None) -> str | None:
    """Dedektor.tidl_hata metnini kullanıcıya anlaşılır kısa açıklamaya çevirir."""
    if not hata:
        return None
    if "Create state function failed" in hata and os.geteuid() != 0:
        return "/dev/mem erişim izni gerekiyor"
    if "TIDLExecutionProvider yok" in hata:
        return "onnxruntime TIDL sağlayıcısını bildirmiyor"
    if "derlenmiş TIDL dosyaları yok" in hata:
        return "model/artifacts/ altında derlenmiş TIDL dosyası yok"
    return hata


@dataclass
class Ayarlar:
    esik: float = 0.35
    iou: float = 0.5
    takip: bool = True
    hizli: bool = False


@dataclass
class Olcum:
    fps: float = 0.0
    on_isleme_ms: float = 0.0
    model_ms: float = 0.0
    son_isleme_ms: float = 0.0
    takip_ms: float = 0.0
    toplam_ms: float = 0.0
    kare: int = 0
    kaynak_fps: float = 0.0
    yayin_fps: float = 0.0
    atlanan_kayit: int = 0
    atlanan_kare: int = 0


@dataclass
class Anlik:
    """Yayın iş parçacığına verilen kare + çizim bilgisi (izlerin kopyası)."""
    kare: object
    no: int
    t: float
    izler: list
    tespitler: list
    takip: bool
    fps: float
    model_ms: float
    saglayici: str = ""


def _iz_kopya(iz) -> SimpleNamespace:
    return SimpleNamespace(kimlik=iz.kimlik, sinif=iz.sinif, p_son=iz.p_son, kutu=iz.kutu.copy(),
                           gecmis=list(iz.gecmis), nedenler=list(iz.nedenler),
                           p_dedektor=iz.p_dedektor, ozellik=dict(iz.ozellik))


class Motor:
    def __init__(self, dedektor, kayit_dizini: Path, hareket_ayar: str | None = None,
                 genislik: int = 1280, yukseklik: int = 720):
        self.det = dedektor
        self.kayit_dizini = Path(kayit_dizini)
        self.kayit_dizini.mkdir(parents=True, exist_ok=True)
        self.hareket_ayar = ayar_yukle(hareket_ayar or str(Path(dedektor.model_dizini) / "hareket_ayar.json"))
        self.genislik, self.yukseklik = genislik, yukseklik
        self.ayar = Ayarlar(hizli="CPU" in dedektor.saglayici)
        self.olcum = Olcum()
        self.kilit = threading.RLock()
        self.durum = "bekliyor"   # bekliyor | aciliyor | calisiyor | bitti | hata
        self.hata = None
        self.kaynak_bilgi: dict = {}
        self.izler_ozet: list = []
        self.olaylar: deque = deque(maxlen=300)
        self.olay_no = 0
        self._izlenen_iha: dict[int, dict] = {}
        self._takipci: Takipci | None = None
        self._biten_i = 0
        self._is: threading.Thread | None = None
        self._dur = threading.Event()
        self._oturum_t0 = time.monotonic()
        # yayın
        self.izleyici = 0
        self._tek_kare_istek = -1e9
        self._kuyruk: deque = deque(maxlen=48)
        self._kosul = threading.Condition()
        self._yayinda = False
        self._kayit_kilit = threading.Lock()
        self.jpeg: bytes | None = None
        self.jpeg_no = 0
        self._jpeg_kosul = threading.Condition()
        self._kayit = None
        self.kayit_listesi_surum = 0
        threading.Thread(target=self._yayin_dongu, name="yayin", daemon=True).start()

    # ------------------------------------------------------------ olaylar
    def olay(self, tur: str, metin: str, **ek):
        with self.kilit:
            self.olay_no += 1
            self.olaylar.append({"no": self.olay_no, "tur": tur, "metin": metin,
                                 "oturum_sn": round(time.monotonic() - self._oturum_t0, 1),
                                 "duvar": time.time(), **ek})

    # ------------------------------------------------------------ kaynak
    def baslat(self, tanim: str, etiket: str, dongu: bool = False) -> None:
        self.durdur()
        with self.kilit:
            self.durum, self.hata = "aciliyor", None
            self.kaynak_bilgi = {"tanim": tanim, "etiket": etiket, "dongu": dongu}
        self._dur.clear()
        self._is = threading.Thread(target=self._calistir, args=(tanim, etiket, dongu),
                                    name="algilama", daemon=True)
        self._is.start()

    def durdur(self) -> None:
        if self._is and self._is.is_alive():
            self._dur.set()
            self._is.join(timeout=5)
            if self._is.is_alive():
                raise RuntimeError("Kaynak hâlâ kapanıyor. Biraz sonra tekrar deneyin.")
        self._is = None
        with self._kosul:
            self._kosul.wait_for(lambda: not self._yayinda and not self._kuyruk)
        with self._jpeg_kosul:
            self.jpeg = None
        with self.kilit:
            self.durum, self.hata = "bekliyor", None
            self.olcum = Olcum()
            self.kaynak_bilgi = {}

    def _calistir(self, tanim: str, etiket: str, dongu: bool):
        try:
            kaynak = Kaynak(tanim, self.genislik, self.yukseklik, dongu)
        except Exception as e:
            with self.kilit:
                self.durum, self.hata = "hata", str(e)
            self.olay("hata", f"Kaynak açılamadı: {etiket}", ayrinti=str(e))
            return
        if not kaynak.dosya:  # kamera: ilk kare gelmezse anlaşılır hata ver
            t0 = time.monotonic()
            while kaynak.kare is None and time.monotonic() - t0 < 5 and not self._dur.is_set():
                time.sleep(0.05)
            if kaynak.kare is None and not self._dur.is_set():
                kaynak.kapat()
                with self.kilit:
                    self.durum, self.hata = "hata", "Kameradan 5 sn içinde kare gelmedi"
                self.olay("hata", f"Kameradan görüntü alınamadı: {etiket}")
                return
        with self.kilit:
            self.durum = "calisiyor"
            self.kaynak_bilgi["dosya"] = kaynak.dosya
            self.olcum = Olcum(kaynak_fps=round(kaynak.fps, 2))
            self._takipci = None
            self._izlenen_iha = {}
            self._biten_i = 0
            self.izler_ozet = []
        self.olay("kaynak", f"Kaynak açıldı: {etiket}")
        try:
            self._dongu(kaynak)
        except Exception as e:
            with self.kilit:
                self.durum, self.hata = "hata", f"Döngü hatası: {e}"
            self.olay("hata", "İşleme döngüsü durdu", ayrinti=str(e))
        finally:
            with self.kilit:
                if self.durum == "calisiyor":
                    self.durum = "bekliyor"
            kaynak.kapat()
            self._takip_bitir()
            self.kayit_durdur()

    def _yeni_takipci(self):
        return Takipci(self.hareket_ayar, drone_sinif=self.det.siniflar.index("drone")
                       if "drone" in self.det.siniflar else 0)

    def _dongu(self, kaynak: Kaynak):
        n, fps, son = 0, 0.0, time.perf_counter()
        baslangic = time.perf_counter()
        son_goruntu = baslangic
        hizli_onceki = self.ayar.hizli
        while not self._dur.is_set():
            kare = kaynak.oku()
            if kare is False:
                with self.kilit:
                    self.durum = "bitti"
                self.olay("kaynak", f"Video bitti ({n - self.olcum.atlanan_kare} kare işlendi)")
                return
            if kare is None:
                if time.perf_counter() - son_goruntu > 5:
                    raise RuntimeError("Kamera bağlantısı kesildi")
                time.sleep(0.002)
                continue
            son_goruntu = time.perf_counter()
            if n == 0:
                with self.kilit:
                    self.kaynak_bilgi["boyut"] = [int(kare.shape[1]), int(kare.shape[0])]
            ay = self.ayar
            if ay.hizli != hizli_onceki:  # hız değişince gerçek zaman çizelgesini yeniden kur
                baslangic, hizli_onceki = time.perf_counter() - n / kaynak.fps, ay.hizli
            if kaynak.dosya and not ay.hizli:
                bekle = n / kaynak.fps - (time.perf_counter() - baslangic)
                if bekle > 0:
                    if self._dur.wait(bekle):
                        return
                elif bekle < -1.0 / kaynak.fps:
                    # işleme videodan yavaş: gerçek zamanı korumak için geride kalan kareleri atla
                    # (takip zamanı kare numarasından alındığı için hareket analizi doğru kalır)
                    # Geride kalındı: yalnız önden çözülmüş hazır kareler atlanır (elimizdeki kare n
                    # de atlananlardan sayılır). Atlamak için yeni kare çözmeyi beklemek, çözme
                    # videodan yavaşsa (ör. 10 bit H.265) geride kaldıkça daha uzun donmaya yol açar.
                    yeni, atilan = kaynak.son_hazir()
                    if yeni is not None:
                        n += atilan + 1
                        self.olcum.atlanan_kare += atilan + 1
                        kare = yeni
                    # Çözücü videoya yetişemiyorsa saat kaydırılır: video donmak yerine çözme
                    # hızında, kesintisiz ve biraz yavaş akar.
                    if n / kaynak.fps - (time.perf_counter() - baslangic) < -0.5:
                        baslangic = time.perf_counter() - n / kaynak.fps
            z: dict = {}
            tes = self.det.tespit_et(kare, esik=ay.esik, iou=ay.iou, zamanlar=z, sinif_bagimsiz=ay.takip)
            t_takip = time.perf_counter()
            izler = []
            if ay.takip:
                if self._takipci is None:
                    self._takipci = self._yeni_takipci()
                t = n / kaynak.fps if kaynak.dosya else t_takip
                izler = self._takipci.guncelle(tes, t)
                self._olaylari_isle(izler, t)
            elif self._takipci is not None:
                self._takip_bitir()
            simdi = time.perf_counter()
            takip_ms = (simdi - t_takip) * 1000
            fps = (0.9 * fps + 0.1 / max(simdi - son, 1e-6)) if n else 1.0 / max(simdi - son, 1e-6)
            son = simdi
            with self.kilit:
                o = self.olcum
                o.fps, o.kare = fps, n + 1
                o.on_isleme_ms, o.model_ms = z["on_isleme_ms"], z["model_ms"]
                o.son_isleme_ms, o.takip_ms = z["son_isleme_ms"], takip_ms
                o.toplam_ms = z["toplam_ms"] + takip_ms
                if ay.takip:
                    self.izler_ozet = [self._iz_ozet(iz) for iz in izler]
                else:
                    self.izler_ozet = []
            if self.izleyen_var() or self._kayit is not None:
                a = Anlik(kare, n, (n / kaynak.fps) if kaynak.dosya else time.time(),
                          [_iz_kopya(iz) for iz in izler], tes, ay.takip, fps, z["model_ms"],
                          self.det.saglayici)
                with self._kosul:
                    # Sonlandırma sırasında yazıcının kuyruğunu yeniden doldurma.
                    if not self._kayit or not self._kayit.get("kapaniyor"):
                        if self._kayit is not None and len(self._kuyruk) == self._kuyruk.maxlen:
                            self.olcum.atlanan_kayit += 1
                        self._kuyruk.append(a)
                        self._kosul.notify()
            n += 1

    def _iz_ozet(self, iz) -> dict:
        ad = self.det.siniflar[iz.sinif]
        g = iz.gecmis
        return {"kimlik": iz.kimlik, "sinif": ad,
                "olasilik": round(iz.p_son if iz.sinif == 0 else 1 - iz.p_son, 3),
                "p_dedektor": round(iz.p_dedektor, 3),
                "sure_sn": round(g[-1][0] - self._ilk_t(iz), 1),
                "nedenler": [neden_turkce(x) for x in iz.nedenler],
                "kanat_hz": iz.ozellik.get("kanat_frekans_hz"),
                "asili_oran": iz.ozellik.get("asili_oran")}

    def _ilk_t(self, iz) -> float:
        k = self._izlenen_iha.get(iz.kimlik)
        return k["ilk_t"] if k else iz.gecmis[0][0]

    def _olaylari_isle(self, izler, t: float):
        for iz in izler:
            k = self._izlenen_iha.get(iz.kimlik)
            if k is None:
                self._izlenen_iha[iz.kimlik] = k = {"ilk_t": iz.gecmis[0][0], "iha": False}
            k["son_t"] = t
            if iz.sinif == 0 and not k["iha"]:
                k["iha"] = True
                olas = iz.p_son
                neden = ", ".join(neden_turkce(x) for x in iz.nedenler)
                self.olay("iha", f"İHA #{iz.kimlik} ilk kez görüldü", iz=iz.kimlik,
                          olasilik=round(olas, 2), neden=neden,
                          video_sn=round(t, 2) if self.kaynak_bilgi.get("dosya") else None)
        tk = self._takipci
        while tk and self._biten_i < len(tk.biten):
            iz = tk.biten[self._biten_i]
            self._biten_i += 1
            k = self._izlenen_iha.pop(iz.kimlik, None)
            if k and k["iha"]:
                sure = k.get("son_t", iz.son_t) - k["ilk_t"]
                self.olay("iha_bitti", f"İHA #{iz.kimlik} görüş alanından çıktı", iz=iz.kimlik,
                          sure_sn=round(sure, 1))

    def _takip_bitir(self):
        tk = self._takipci
        if tk is None:
            return
        for kimlik, k in list(self._izlenen_iha.items()):
            if k["iha"]:
                self.olay("iha_bitti", f"İHA #{kimlik} izlemesi sona erdi", iz=kimlik,
                          sure_sn=round(k.get("son_t", k["ilk_t"]) - k["ilk_t"], 1))
        self._izlenen_iha = {}
        with self._kayit_kilit:
            if self._kayit is not None:
                self._kayit["ozet_izler"].extend(tk.tum_izler())
            self._takipci = None
            self._biten_i = 0
        with self.kilit:
            self.izler_ozet = []

    # ------------------------------------------------------------ ayarlar
    def ayarla(self, esik=None, takip=None, hizli=None):
        with self.kilit:
            if esik is not None:
                self.ayar.esik = float(min(max(esik, 0.05), 0.95))
            if takip is not None:
                self.ayar.takip = bool(takip)
            if hizli is not None:
                self.ayar.hizli = bool(hizli)

    # ------------------------------------------------------------ kayıt
    def kayit_baslat(self) -> str:
        with self._kayit_kilit, self._kosul:
            if self.durum != "calisiyor" or self._dur.is_set():
                raise RuntimeError("Önce bir kaynak başlatın")
            if self._kayit is not None:
                return self._kayit["ad"]
            self._kuyruk.clear()
            self.olcum.atlanan_kayit = 0
            ad = time.strftime("kayit_%Y%m%d_%H%M%S") + f"_{time.time_ns() % 1000000:06d}"
            fps = self.olcum.kaynak_fps
            if not self.kaynak_bilgi.get("dosya") or not self.ayar.hizli:
                fps = self.olcum.fps or fps
            self._kayit = {"ad": ad, "yazici": None, "csv": None, "csv_yazici": None, "kare": 0,
                           "fps": fps or 25.0, "ozet_izler": []}
        self.olay("kayit", f"Kayıt başladı: {ad}")
        return ad

    def kayit_durdur(self) -> dict | None:
        with self._kayit_kilit:
            with self._kosul:
                k = self._kayit
                if k is None:
                    return None
                k["kapaniyor"] = True
                # Yazıcının tek sahibi yayın iş parçacığıdır. Son kareyi de bekle.
                self._kosul.wait_for(lambda: not self._yayinda and not self._kuyruk)
            try:
                if k["yazici"] is not None:
                    k["yazici"].release()
                if k["csv"] is not None:
                    k["csv"].close()
                izler = k["ozet_izler"]
                if self._takipci:
                    izler.extend(self._takipci.tum_izler())
                if izler:
                    csv_yaz(self.kayit_dizini / f"{k['ad']}_ozet.csv", izler, self.det.siniflar)
            except OSError as hata:
                self.olay("hata", "Kayıt tamamlanamadı", ayrinti=str(hata))
            finally:
                with self._kosul:
                    self._kayit = None
                    self.kayit_listesi_surum += 1
            self.olay("kayit", f"Kayıt bitti: {k['ad']} ({k['kare']} kare)")
            return {"ad": k["ad"], "kare": k["kare"]}

    def kayitlar(self) -> list[dict]:
        with self._kosul:
            aktif = self._kayit["ad"] if self._kayit else None
        sonuc = []
        for p in sorted(self.kayit_dizini.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if p.suffix.lower() in (".mp4", ".avi", ".csv") and not (aktif and p.name.startswith(aktif)):
                st = p.stat()
                sonuc.append({"ad": p.name, "boyut": st.st_size, "zaman": st.st_mtime})
        return sonuc

    def _kare_yaz(self, k: dict, a: Anlik, kare):
        if k["yazici"] is None:
            h, w = kare.shape[:2]
            for uzanti, kod in ((".mp4", "avc1"), (".mp4", "mp4v"), (".avi", "MJPG")):
                yol = self.kayit_dizini / f"{k['ad']}{uzanti}"
                yz = cv2.VideoWriter(str(yol), cv2.VideoWriter_fourcc(*kod), k["fps"], (w, h))
                if yz.isOpened():
                    k["yazici"] = yz
                    break
            if k["yazici"] is None:
                raise RuntimeError("Video kodlayıcısı açılamadı")
            f = open(self.kayit_dizini / f"{k['ad']}_izler.csv", "w", newline="", encoding="utf-8")
            k["csv"], k["csv_yazici"] = f, csv.writer(f)
            k["csv_yazici"].writerow(["kare", "zaman_sn", "iz", "sinif", "olasilik", "x1", "y1", "x2", "y2",
                                      "nedenler"])
        if k["yazici"] is not None:
            k["yazici"].write(kare)
        k["kare"] += 1
        w = k["csv_yazici"]
        if a.takip:
            for iz in a.izler:
                x1, y1, x2, y2 = (round(float(v), 1) for v in iz.kutu)
                olas = iz.p_son if iz.sinif == 0 else 1 - iz.p_son
                w.writerow([a.no, round(a.t, 3), iz.kimlik, self.det.siniflar[iz.sinif], round(olas, 4),
                            x1, y1, x2, y2, "|".join(neden_turkce(x) for x in iz.nedenler)])
        else:
            for t in a.tespitler:
                w.writerow([a.no, round(a.t, 3), "", self.det.siniflar[t.sinif], round(t.skor, 4),
                            round(t.x1, 1), round(t.y1, 1), round(t.x2, 1), round(t.y2, 1), ""])

    # ------------------------------------------------------------ yayın
    def _ciz(self, a: Anlik):
        # Kaynak.oku her kareyi bir kez devreder, çizimden sonra tekrar kullanılmaz.
        kare = a.kare
        if a.takip:
            ciz_izler(kare, a.izler, self.det.siniflar, a.fps, a.model_ms, a.saglayici,
                      renkler=PALET, kalinlik=1, ust_bilgi=False, uyari=False, yazi_rengi=KAGIT)
        else:
            ciz(kare, a.tespitler, self.det.siniflar, a.fps, a.model_ms, a.saglayici,
                renkler=PALET, kalinlik=1, ust_bilgi=False, uyari=False, yazi_rengi=KAGIT)
        return kare

    def _yayin_dongu(self):
        # Linux nice değeri yalnız bu iş parçacığı için geçerlidir.
        os.nice(5)
        sayac: deque = deque(maxlen=30)
        while True:
            with self._kosul:
                while not self._kuyruk:
                    self._kosul.wait()
                k = self._kayit
                if k is not None:
                    a = self._kuyruk.popleft()
                else:
                    a = self._kuyruk.pop()
                    self._kuyruk.clear()
                if a.no == 0:
                    sayac.clear()
                self._yayinda = True
            try:
                kare = self._ciz(a)
                if k is not None:
                    self._kare_yaz(k, a, kare)
                if self.izleyen_var() and (k is None or not self._kuyruk):
                    ok, buf = cv2.imencode(".jpg", kare, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if ok:
                        with self._jpeg_kosul:
                            self.jpeg = buf.tobytes()
                            self.jpeg_no += 1
                            self._jpeg_kosul.notify_all()
                        sayac.append(time.monotonic())
                        if len(sayac) > 1:
                            self.olcum.yayin_fps = round((len(sayac) - 1) / max(sayac[-1] - sayac[0], 1e-6), 1)
            except Exception as e:
                self.olay("hata", "Kare işlenemedi", ayrinti=str(e))
                continue
            finally:
                with self._kosul:
                    self._yayinda = False
                    self._kosul.notify_all()

    def izleyen_var(self) -> bool:
        """MJPEG izleyicisi var ya da son 3 sn içinde tek kare (/kare.jpg) istendi."""
        return self.izleyici > 0 or time.monotonic() - self._tek_kare_istek < 3.0

    def tek_kare(self) -> bytes | None:
        self._tek_kare_istek = time.monotonic()
        with self._jpeg_kosul:
            if self.jpeg is None:
                self._jpeg_kosul.wait(1.5)
            return self.jpeg

    def jpeg_bekle(self, son_no: int, zaman_asimi: float = 2.0):
        with self._jpeg_kosul:
            self._jpeg_kosul.wait_for(
                lambda: self.jpeg_no != son_no and self.jpeg is not None, zaman_asimi)
            return self.jpeg_no, self.jpeg

    # ------------------------------------------------------------ durum
    def durum_json(self) -> dict:
        with self.kilit:
            o = self.olcum
            kayit = self._kayit
            return {
                "durum": self.durum, "hata": self.hata, "kaynak": dict(self.kaynak_bilgi),
                "saglayici": "TIDL" if "TIDL" in self.det.saglayici else "CPU",
                "tidl_hata": getattr(self.det, "tidl_hata", None),
                "tidl_neden": tidl_neden(getattr(self.det, "tidl_hata", None)),
                "ayar": {"esik": self.ayar.esik, "takip": self.ayar.takip, "hizli": self.ayar.hizli},
                "olcum": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in vars(o).items()},
                "izler": list(self.izler_ozet),
                "kayit": kayit["ad"] if kayit else None,
                "kayit_kare": kayit["kare"] if kayit else 0,
                "izleyici": self.izleyici,
                "kayit_surum": self.kayit_listesi_surum,
            }

    def olaylar_sonra(self, no: int) -> list[dict]:
        with self.kilit:
            return [o for o in self.olaylar if o["no"] > no]
