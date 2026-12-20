"""Gösterim panosu: kamera + tespitler, hat haritası üzerinde aracın konumu, olay akışı ve kart bilgisi tek karede.

Kartın ekranı olmadığı için pano tarayıcıya (MJPEG) yayınlanır ve istenirse dosyaya kaydedilir.
Yazılar cv2.putText ile çizildiği için Türkçe karakter kullanılmaz.
"""
import math
import platform
import time

import cv2
import numpy as np

from hat_takip import enlem_boylamdan_ne

GENISLIK, YUKSEKLIK = 1920, 1080
UST = 56                       # üst şerit
KAMERA_W, KAMERA_H = 1280, 720
ZEMIN = (24, 24, 24)
YAZI = (230, 230, 230)
SOLUK = (150, 150, 150)
TURUNCU = (40, 140, 255)
YESIL = (90, 210, 90)
SARI = (40, 200, 240)
MAVI = (230, 160, 40)

# ArduPlane / ArduCopter özel mod numaraları (yalnız gösterim için)
PLANE_MOD_ADI = {0: "MANUAL", 5: "FBWA", 10: "AUTO", 11: "RTL", 12: "LOITER", 15: "GUIDED", 17: "QSTABILIZE",
                 18: "QHOVER", 19: "QLOITER", 20: "QLAND", 21: "QRTL"}
COPTER_MOD_ADI = {0: "STABILIZE", 3: "AUTO", 4: "GUIDED", 5: "LOITER", 6: "RTL", 9: "LAND", 17: "BRAKE"}


ASCII = str.maketrans({"ı": "i", "İ": "I", "ö": "o", "Ö": "O", "ü": "u", "Ü": "U", "ş": "s", "Ş": "S",
                       "ç": "c", "Ç": "C", "ğ": "g", "Ğ": "G", "°": " derece", "â": "a"})


def _yaz(img, metin, xy, olcek=0.6, renk=YAZI, kalin=1):
    # cv2.putText yalnız ASCII çizer; karar.py'nin Türkçe olay metinleri "??" olmasın
    cv2.putText(img, metin.translate(ASCII), xy, cv2.FONT_HERSHEY_SIMPLEX, olcek, renk, kalin, cv2.LINE_AA)


class Pano:
    def __init__(self, takip=None, mav=None, arac="plane", juri_sonuc=None):
        self.takip = takip
        self.mav = mav
        self.mod_adi = PLANE_MOD_ADI if arac == "plane" else COPTER_MOD_ADI
        self.olaylar = []
        self.iz = []
        self.cihaz = f"{platform.node()} ({platform.machine()})"
        self._harita_donusumu = None
        self.juri = None
        if juri_sonuc:
            # olcum/calistir.py'nin bu kartta yazdığı sonuc.json: test setindeki ölçülmüş başarım
            import json
            s = json.loads(open(juri_sonuc, encoding="utf-8").read())
            e = s.get("ek_metrikler", {})
            self.juri = (f"JURI OLCUMU (calistir.py, bu kart): mAP@0.5 {s['metrik_degeri']:.3f} | "
                         f"{s['fps']:.1f} FPS | {s['gecikme_ort_ms']:.0f} ms | TIDL {'acik' if e.get('tidl_aktif') else 'kapali'}")

    def olay(self, metin):
        self.olaylar = (self.olaylar + [f"{time.strftime('%H:%M:%S')}  {metin}"])[-9:]

    def _donusum(self, w, h):
        """Hat haritasını (kuzey yukarı) w x h alana sığdıran dönüşüm."""
        if self._harita_donusumu is None:
            noktalar = list(self.takip.h.direkler) + [(0.0, 0.0)]
            kmin, kmax = min(p[0] for p in noktalar) - 40, max(p[0] for p in noktalar) + 40
            dmin, dmax = min(p[1] for p in noktalar) - 40, max(p[1] for p in noktalar) + 40
            olcek = min(w / (dmax - dmin), h / (kmax - kmin))
            ox = (w - (dmax - dmin) * olcek) / 2
            oy = (h - (kmax - kmin) * olcek) / 2
            self._harita_donusumu = (kmax, dmin, olcek, ox, oy)
        kmax, dmin, olcek, ox, oy = self._harita_donusumu
        return lambda k, d: (int(ox + (d - dmin) * olcek), int(oy + (kmax - k) * olcek))

    def _harita(self, w, h):
        img = np.full((h, w, 3), (34, 34, 34), np.uint8)
        _yaz(img, "HAT HARITASI", (14, 26), 0.6, SOLUK)
        if self.takip is None:
            _yaz(img, "hat takibi kapali", (14, 60), 0.6, SOLUK)
            return img
        px = self._donusum(w, h - 40)
        ofs = lambda p: (p[0], p[1] + 40)  # noqa: E731  başlık payı
        direkler = self.takip.h.direkler
        cv2.polylines(img, [np.array([ofs(px(*p)) for p in direkler], np.int32)], False, (200, 200, 200), 2,
                      cv2.LINE_AA)
        sonuc = {r[0]: r[1] for r in self.takip.d.sonuclar}
        for i, p in enumerate(direkler):
            renk = YESIL if sonuc.get(i + 1) == "dogrulandi" else SARI if sonuc.get(i + 1) == "supheli" else SOLUK
            x, y = ofs(px(*p))
            cv2.rectangle(img, (x - 6, y - 6), (x + 6, y + 6), renk, -1)
            _yaz(img, str(i + 1), (x - 26, y + 6), 0.55, renk)
        ex, ey = ofs(px(0.0, 0.0))
        cv2.circle(img, (ex, ey), 7, MAVI, 2)
        _yaz(img, "ev", (ex + 10, ey + 5), 0.5, MAVI)
        t = self.mav.telemetri if self.mav else None
        if t is not None and t.taze() and self.takip.ev is not None:
            k, d = enlem_boylamdan_ne(*self.takip.ev, t.enlem, t.boylam)
            if not self.iz or math.hypot(k - self.iz[-1][0], d - self.iz[-1][1]) > 1.0:
                self.iz = (self.iz + [(k, d)])[-2000:]
            if len(self.iz) > 1:
                cv2.polylines(img, [np.array([ofs(px(*p)) for p in self.iz], np.int32)], False, TURUNCU, 2,
                              cv2.LINE_AA)
            x, y = ofs(px(k, d))
            a = math.radians(t.yon)
            uc = [(x + 14 * math.sin(a), y - 14 * math.cos(a)),
                  (x + 8 * math.sin(a + 2.5), y - 8 * math.cos(a + 2.5)),
                  (x + 8 * math.sin(a - 2.5), y - 8 * math.cos(a - 2.5))]
            cv2.fillPoly(img, [np.array(uc, np.int32)], TURUNCU)
        if self.takip.d.son_hedef_nokta is not None:
            x, y = ofs(px(*self.takip.d.son_hedef_nokta))
            cv2.drawMarker(img, (x, y), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
        _yaz(img, "kare: direk (yesil: dogrulandi)  turuncu: arac ve izi  x: GUIDED hedef", (14, h - 14), 0.45, SOLUK)
        return img

    def ciz(self, kamera, durum, fps, ag_ms, tidl):
        pano = np.full((YUKSEKLIK, GENISLIK, 3), ZEMIN, np.uint8)
        # üst şerit: kart ve otopilot bilgisi
        t = self.mav.telemetri if self.mav else None
        oto = "otopilot: baglanti yok"
        if t is not None and t.taze():
            oto = (f"ArduPilot: {self.mod_adi.get(t.mod, t.mod)} {'ARM' if t.silahli else 'DISARM'} | "
                   f"irtifa {t.irtifa_goreli:.0f} m | hiz {t.hiz:.1f} m/s")
        _yaz(pano, "ATMOSFER HATTAT", (16, 38), 1.0, TURUNCU, 2)
        x = 16 + cv2.getTextSize("ATMOSFER HATTAT", cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0][0] + 24
        _yaz(pano, f"T3 Gemstone O1 {self.cihaz} | {'C7x/TIDL' if tidl else 'CPU'} | {fps:.1f} FPS | "
                   f"ag {ag_ms:.0f} ms | {oto}", (x, 36), 0.62, YAZI)
        pano[UST:UST + KAMERA_H, :KAMERA_W] = cv2.resize(kamera, (KAMERA_W, KAMERA_H))
        pano[UST:UST + KAMERA_H, KAMERA_W + 4:] = self._harita(GENISLIK - KAMERA_W - 4, KAMERA_H)
        # alt: durum ve olay akışı
        y0 = UST + KAMERA_H + 10
        _yaz(pano, f"DURUM: {durum}", (16, y0 + 24), 0.8, SARI, 2)
        if self.takip is not None:
            parcalar = self.takip.ozet().split(" | ")
            for i in range(0, len(parcalar), 2):
                _yaz(pano, " | ".join(parcalar[i:i + 2]), (16, y0 + 58 + (i // 2) * 30), 0.62, YAZI)
        if self.juri:
            _yaz(pano, self.juri, (16, YUKSEKLIK - 16), 0.55, YESIL)
        _yaz(pano, "OLAYLAR (karar katmani -> otopilot)", (KAMERA_W // 2 + 40, y0 + 24), 0.6, SOLUK)
        for i, satir in enumerate(self.olaylar[-7:]):  # en alt satır jüri ölçümüne ayrılır
            _yaz(pano, satir[:95], (KAMERA_W // 2 + 40, y0 + 54 + i * 30), 0.6, YAZI)
        return pano
