"""Canlı kamera. Üretim reçetesi kullanılır. Test reçetesi bağlanmaz.

Kamera açılmazsa kare ve başarı üretilmez.
"""

import json
import threading
import time
from pathlib import Path

from app import KararBaglanti
from recovery.recover import kurtar
from recovery.verify import dogrula_plani
from vision.adapter import uyarla
from vision.gozlem_talebi import TalepIz, talep
from vision.kamera_durum import kamera_durumu, sessiz_kamera
from vision.modul import GorselModul
from vision.fiziksel_kayit import baslat, bitir, gerceklesen_yaz, olay_kaydet


KOK = Path(__file__).resolve().parents[2]


class CanliKamera:
    def __init__(self):
        self.kilit = threading.Lock()
        self.cap = None
        self.yazici = None
        self.indeks = None
        self.hata = None
        self.modul = GorselModul()
        self.recete = json.loads((KOK / "configs" / "assembly_recipe.json").read_text(encoding="utf-8"))
        self.bag = KararBaglanti(self.recete)
        self.oturum = None
        self.klasor = None
        self.olay = "OBSERVE"
        self.kare_no = 0
        self.zaman = 0
        self.son_karar = None
        self.son_gozlem = None
        self.son_kurtarma = None
        self.son_dogrulama = None
        self.son_yol = None
        self.plan = None
        self.talep_iz = TalepIz()
        self.son_talep = None

    def liste(self):
        kameralar = []
        for indeks in range(4):
            bagli = kamera_durumu(indeks)["bagli"]
            kameralar.append({"indeks": indeks, "bagli": bagli})
        return kameralar

    def ac(self, indeks=0):
        import cv2 as cv

        sessiz_kamera()
        with self.kilit:
            self._kapat_cap()
            cap = cv.VideoCapture(int(indeks))
            if not cap.isOpened():
                cap.release()
                self.hata = "Kamera açılamadı. Başka bir program kullanıyor olabilir veya seçilen kamera yok."
                self.indeks = None
                return self.durum()
            self.cap = cap
            self.indeks = int(indeks)
            self.hata = None
            self.bag = KararBaglanti(self.recete)
            return self.durum()

    def kapat(self):
        with self.kilit:
            self._video_kapat()
            self._kapat_cap()
            self.indeks = None
            return self.durum()

    def oturum_baslat(self, ad=None):
        with self.kilit:
            if self.cap is None:
                self.hata = "Kamera açılamadı. Oturum başlatılmadı."
                return self.durum()
            if self.oturum is not None:
                self.hata = "Oturum zaten açık."
                return self.durum()
            kimlik = ad or "canli_{0}".format(int(time.time() * 1000))
            kok = KOK / "kayitlar" / "fiziksel"
            self.klasor = baslat(kok, kimlik)
            self.oturum = kimlik
            self.bag = KararBaglanti(self.recete)
            self.kare_no = 0
            self.zaman = 0
            self.olay = "OBSERVE"
            self.hata = None
            self.talep_iz = TalepIz()
            self.son_talep = None
            return self.durum()

    def oturum_bitir(self):
        with self.kilit:
            self._video_kapat()
            if self.klasor is not None:
                bitir(self.klasor)
            self.oturum = None
            return self.durum()

    def yeniden(self):
        with self.kilit:
            self.olay = "RECHECK"
            return self.durum()

    def video_baslat(self):
        with self.kilit:
            if self.cap is None or self.klasor is None:
                self.hata = "Video için önce kamerayı ve oturumu açın."
                return self.durum()
            import cv2 as cv

            genislik = int(self.cap.get(cv.CAP_PROP_FRAME_WIDTH) or 640)
            yukseklik = int(self.cap.get(cv.CAP_PROP_FRAME_HEIGHT) or 480)
            hedef = self.klasor / "oturum.avi"
            yazici = cv.VideoWriter(str(hedef), cv.VideoWriter_fourcc(*"MJPG"), 10.0, (genislik, yukseklik))
            if not yazici.isOpened():
                self.hata = "Video yazılamadı."
                return self.durum()
            self.yazici = yazici
            self.hata = None
            return self.durum()

    def video_bitir(self):
        with self.kilit:
            self._video_kapat()
            return self.durum()

    def kare(self):
        import cv2 as cv

        with self.kilit:
            if self.cap is None or not self.cap.isOpened():
                self.hata = "Kamera açılamadı."
                return None, self.durum()
            ok, goruntu = self.cap.read()
            if not ok or goruntu is None:
                self.hata = "Kameradan kare alınamadı."
                return None, self.durum()
            if self.hata in (
                None,
                "Kamera açılamadı.",
                "Kameradan kare alınamadı.",
                "Kare görüntüsü yazılamadı.",
            ) or str(self.hata).startswith("Kare işlenemedi"):
                self.hata = None
            self.kare_no += 1
            self.zaman += 100
            if self.yazici is not None:
                self.yazici.write(goruntu)
            yol = self._yaz_kare(goruntu)
            try:
                karar = self._karar(yol, goruntu)
            except Exception as hata:
                self.hata = "Kare işlenemedi: {0}".format(hata)
                return None, self.durum()
            ok_jpg, kod = cv.imencode(".jpg", goruntu)
            if not ok_jpg:
                self.hata = "Kare görüntüsü yazılamadı."
                return None, self.durum()
            self.son_yol = str(yol) if yol else None
            return kod.tobytes(), self._paket(karar)

    def durum(self):
        return self._paket(self.son_karar)

    def _karar(self, yol, goruntu):
        resim = {"width": int(goruntu.shape[1]), "height": int(goruntu.shape[0])}
        if yol is not None:
            resim["path"] = str(yol)
        cerceve = {
            "decision_point_id": "K{0:04d}".format(self.kare_no),
            "source": "camera",
            "image": resim,
            "session_id": self.oturum or "canli-onizleme",
            "event_type": self.olay,
            "timestamp_ms": self.zaman,
            "frame_id": "kare_{0:04d}".format(self.kare_no),
        }
        gozlem = uyarla(
            self.modul.gozlem(cerceve, goruntu),
            decision_point_id=cerceve["decision_point_id"],
            source=cerceve["source"],
            image=cerceve["image"],
            session_id=cerceve["session_id"],
            event_type=self.olay,
            timestamp_ms=self.zaman,
            frame_id=cerceve["frame_id"],
        )
        karar = self.bag.karar(gozlem)
        kurtarma = kurtar(self.recete, karar, ortam="production", plan_id="plan_canli")
        dogrulama = None
        if self.plan is not None and self.olay == "RECHECK":
            dogrulama = dogrula_plani(self.recete, self.plan, [gozlem], karar, ortam="production")
        if kurtarma.mesaj is not None:
            self.plan = kurtarma.mesaj
        self.son_gozlem = gozlem
        self.son_karar = karar
        self.son_talep = self.talep_iz.uygula(talep(gozlem, karar, goruntu), self.oturum)
        self.son_kurtarma = kurtarma
        self.son_dogrulama = dogrulama
        if self.klasor is not None:
            olay_kaydet(
                self.klasor,
                {
                    "decision_point_id": cerceve["decision_point_id"],
                    "timestamp_ms": self.zaman,
                    "event_type": self.olay,
                    "frame_id": cerceve["frame_id"],
                },
            )
            gerceklesen_yaz(self.klasor, karar)
        self.olay = "OBSERVE"
        return karar

    def _yaz_kare(self, goruntu):
        import cv2 as cv

        if self.klasor is None:
            return None
        yol = self.klasor / "frames" / "frame_{0:04d}.png".format(self.kare_no)
        cv.imwrite(str(yol), goruntu)
        if self.klasor is not None:
            manifest = json.loads((self.klasor / "manifest.json").read_text(encoding="utf-8"))
            manifest["frames"].append(
                {
                    "ad": yol.name,
                    "timestamp_ms": self.zaman,
                    "camera_index": self.indeks,
                    "frame_id": "kare_{0:04d}".format(self.kare_no),
                }
            )
            manifest["camera"] = True
            manifest["physical_data_collected"] = False
            (self.klasor / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return yol

    def _paket(self, karar):
        return {
            "bagli": self.cap is not None,
            "indeks": self.indeks,
            "hata": self.hata,
            "oturum": self.oturum,
            "video": self.yazici is not None,
            "olay": self.olay,
            "gozlem": self.son_gozlem,
            "karar": karar,
            "kurtarma": None
            if self.son_kurtarma is None
            else {
                "neden": self.son_kurtarma.neden,
                "mesaj": self.son_kurtarma.mesaj,
                "inceleme": list(getattr(self.son_kurtarma, "inceleme", ()) or ()),
            },
            "dogrulama": None
            if self.son_dogrulama is None
            else {"neden": self.son_dogrulama.neden, "mesaj": self.son_dogrulama.mesaj},
            "goruntu": self.son_yol,
            "yuvalar": getattr(self.modul, "son_yuva", None),
            "physical_data_collected": False,
            "resmi_sonuc": False,
            "model": self.modul.model_ozet(),
            "veri": "fiziksel_kamera",
            "gozlem_talebi": self.son_talep,
        }

    def _kapat_cap(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def _video_kapat(self):
        if self.yazici is not None:
            self.yazici.release()
            self.yazici = None


CANLI = CanliKamera()
