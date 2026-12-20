"""Klasör veya seçilen görüntü oynatıcısı. Fiziksel oturum değildir.

Geri sarma karar belleğini baştan kurar. Görüntü kopyalanarak ikinci kanıt yapılmaz.
"""

import base64
import json
import math
import statistics
import sys
import threading
import time
from pathlib import Path

from app import KararBaglanti
from evaluation.test_recetesi import test_recetesi
from recovery.recover import kurtar
from recovery.verify import dogrula_plani
from vision.adapter import uyarla
from vision.gozlem_talebi import TalepIz, talep
from vision.modul import GorselModul
from vision.olcum import bellek_bayt
from vision.profil_sec import on_profil as _on_profil_sec
from vision.profil_sec import sabit_profil as _sabit_profil_sec


KOK = Path(__file__).resolve().parents[2]
UZANTI = {".jpg", ".jpeg", ".png"}
KLASORLER = {
    "test-seti": KOK / "test-seti" / "goruntuler",
    "v19-test": KOK / "training" / "v19" / "veri" / "images" / "test",
    "sentetik": KOK / "sentetik-montaj",
    "bagimsiz-oturum": KOK / "gelistirme" / "v20" / "bagimsiz-oturum",
    "sabit-demo": KOK / "gelistirme" / "v20" / "sabit-demo" / "images",
    "on-gorunum": KOK / "gelistirme" / "v20" / "on-gorunum" / "gosterim",
    "on-bagimsiz": KOK / "gelistirme" / "v20" / "on-gorunum" / "bagimsiz" / "images",
    "v21-demo": KOK / "gelistirme" / "v21" / "demo",
    "v21-basari": KOK / "gelistirme" / "v21" / "demo-basari",
}


class GorselOynatici:
    def __init__(self):
        self.kilit = threading.Lock()
        self.modul = GorselModul()
        self.yollar = []
        self.indeks = -1
        self.recete_adi = "uretim"
        self.mod = "yok"
        self.yolo = True
        self.bagimsiz = True
        self.gecmis = []
        self.plan = None
        self.son = None
        self.hata = None
        self.nesil = 0
        self.izleme = []
        self.sureler = []
        self._bag = None
        self.yuva_profil = None
        self.kamera_profil = False
        self.on_profil = False
        self.talep_iz = TalepIz()

    def klasorler(self):
        kayitlar = [
            {"ad": ad, "var": yol.is_dir(), "tur": "temsil_senaryo" if ad == "sentetik" else ("sentetik_sahne" if ad in ("bagimsiz-oturum", "sabit-demo", "on-gorunum", "on-bagimsiz", "v21-demo", "v21-basari") else "gercek_gorsel")}
            for ad, yol in KLASORLER.items()
        ]
        kayitlar.append({"ad": "v19-gosterim", "var": (KOK / "test-seti" / "goruntuler").is_dir(), "tur": "v19_gosterim"})
        kayitlar.append({"ad": "sentetik-sahne", "var": (KOK / "gelistirme" / "sentetik-sahne").is_dir(), "tur": "sentetik_sahne"})
        return kayitlar

    def ac_klasor(self, ad):
        with self.kilit:
            self.kamera_profil = False
            self.on_profil = False
            if ad == "sentetik-sahne":
                self.yuva_profil = None
                kok = KOK / "gelistirme" / "sentetik-sahne"
                yollar = sorted(yol for yol in kok.glob("*.png") if yol.is_file())
                if not yollar:
                    self.hata = "Sentetik sahne yok."
                    return self.durum()
                self.yollar = yollar
                self.yolo = True
                self.mod = "sentetik_sahne"
                self.bagimsiz = True
                self.recete_adi = "uretim"
                self.uygunsuz = ["Parametrik sahne fiziksel montaj ve resmi test değildir."]
                self.indeks = -1
                self.son_oturum = None
                self.izleme = []
                self.sureler = []
                self._sifirla()
                self.hata = None
                return self.durum()
            if ad == "v19-gosterim":
                self.yuva_profil = None
                yollar = _v19_gosterim_yollari()
                if not yollar:
                    self.hata = "Gösterim görseli yok."
                    return self.durum()
                self.yollar = yollar
                self.yolo = True
                self.mod = "v19_gosterim"
                self.bagimsiz = True
                self.recete_adi = "uretim"
                self.uygunsuz = list(MONTAJ_SENARYOLARI)
                self.indeks = -1
                self.izleme = []
                self.sureler = []
                self._sifirla()
                self.hata = None
                return self.durum()
            self.uygunsuz = []
            kok = KLASORLER.get(ad)
            if kok is None or not kok.is_dir():
                self.hata = "Görsel klasörü yok."
                return self.durum()
            yollar = sorted(yol for yol in kok.rglob("*") if yol.is_file() and yol.suffix.lower() in UZANTI)
            if not yollar:
                self.hata = "Klasörde görüntü yok."
                return self.durum()
            if ad == "sentetik":
                self.yuva_profil = None
                kayitlar = _simulasyon_kayitlari(kok)
                if not kayitlar:
                    self.hata = "Simülasyon oturumu yok."
                    return self.durum()
                self.yollar = kayitlar
                self.yolo = False
                self.mod = "simulasyon"
                self.bagimsiz = False
                self.recete_adi = "test"
            else:
                self.yollar = yollar
                self.yolo = True
                self.kamera_profil = ad == "sabit-demo"
                self.on_profil = ad in ("on-gorunum", "on-bagimsiz", "v21-demo", "v21-basari")
                if ad in ("on-gorunum", "on-bagimsiz", "v21-demo", "v21-basari"):
                    self.recete_adi = "test"
                if self.kamera_profil or self.on_profil:
                    self.yuva_profil = {"profil": "sabit-kamera" if self.kamera_profil else "on-gorunum", "sentetik": True, "dogrulanmis": True}
                else:
                    self.on_profil = False
                    self.yuva_profil = _klasor_profili(kok)
                self.mod = "sentetik_sahne" if (self.yuva_profil or {}).get("sentetik") else "gercek_gorsel"
                self.bagimsiz = True
            self.indeks = -1
            self.izleme = []
            self.sureler = []
            self._sifirla()
            self.hata = None
            return self.durum()

    def dosya_ekle(self, ad, veri):
        with self.kilit:
            if not isinstance(ad, str) or Path(ad).suffix.lower() not in UZANTI:
                self.hata = "Görüntü dosyası değil."
                return self.durum()
            try:
                govde = base64.b64decode(veri, validate=True)
            except (ValueError, TypeError):
                self.hata = "Görüntü okunamadı."
                return self.durum()
            if not govde or len(govde) > 8_000_000:
                self.hata = "Görüntü boyutu uygun değil."
                return self.durum()
            kok = KOK / "kayitlar" / "gorsel-secim"
            kok.mkdir(parents=True, exist_ok=True)
            hedef = kok / Path(ad).name
            hedef.write_bytes(govde)
            self.yollar = [hedef]
            self.indeks = 0
            self.yolo = True
            self.mod = "gercek_gorsel"
            self.bagimsiz = True
            self.sureler = []
            self.izleme = []
            self._sifirla()
            self.hata = None
            return self._isle(hedef, 0)

    def video_ekle(self, ad, veri):
        with self.kilit:
            if not isinstance(ad, str) or Path(ad).suffix.lower() not in {".avi", ".mp4", ".mov", ".mkv"}:
                self.hata = "Video dosyası değil."
                return self.durum()
            try:
                govde = base64.b64decode(veri, validate=True)
            except (ValueError, TypeError):
                self.hata = "Video okunamadı."
                return self.durum()
            if not govde or len(govde) > 40_000_000:
                self.hata = "Video boyutu uygun değil."
                return self.durum()
            kok = KOK / "kayitlar" / "gorsel-video"
            if kok.is_dir():
                for eski in kok.glob("kare_*.png"):
                    eski.unlink()
            kok.mkdir(parents=True, exist_ok=True)
            kaynak = kok / Path(ad).name
            kaynak.write_bytes(govde)
            kareler = _video_kareleri(kaynak, kok)
            if not kareler:
                self.hata = "Videodan kare alınamadı."
                return self.durum()
            self.yollar = kareler
            self.indeks = -1
            self.yolo = True
            self.mod = "gercek_gorsel"
            self.bagimsiz = True
            self.izleme = []
            self.sureler = []
            self._sifirla()
            self.indeks = 0
            self.hata = None
            return self._adim(self.yollar[0], 0)

    def yukle_basla(self):
        with self.kilit:
            self.yollar = []
            self.indeks = -1
            self.yolo = True
            self.mod = "gercek_gorsel"
            self.bagimsiz = True
            self.izleme = []
            self.sureler = []
            self._sifirla()
            self.hata = None
            hedef = KOK / "kayitlar" / "gorsel-klasor"
            if hedef.is_dir():
                for eski in hedef.iterdir():
                    if eski.is_file():
                        eski.unlink()
            hedef.mkdir(parents=True, exist_ok=True)
            return self.durum()

    def yukle_dosya(self, ad, veri):
        with self.kilit:
            if len(self.yollar) >= 400:
                self.hata = "Klasör sınırı aşıldı."
                return self.durum()
            if not isinstance(ad, str) or Path(ad).suffix.lower() not in UZANTI:
                self.hata = "Görüntü dosyası değil."
                return self.durum()
            try:
                govde = base64.b64decode(veri, validate=True)
            except (ValueError, TypeError):
                self.hata = "Görüntü okunamadı."
                return self.durum()
            if not govde or len(govde) > 8_000_000:
                self.hata = "Görüntü boyutu uygun değil."
                return self.durum()
            kok = KOK / "kayitlar" / "gorsel-klasor"
            kok.mkdir(parents=True, exist_ok=True)
            hedef = kok / "{0:04d}_{1}".format(len(self.yollar) + 1, Path(ad).name)
            hedef.write_bytes(govde)
            self.yollar.append(hedef)
            self.indeks = len(self.yollar) - 1
            self.yolo = True
            self.mod = "gercek_gorsel"
            self.bagimsiz = True
            self.hata = None
            return self._isle(hedef, self.indeks)

    def oynat(self):
        with self.kilit:
            self.nesil += 1
            return {"nesil": self.nesil}

    def durdur(self):
        with self.kilit:
            self.nesil += 1
            return self.durum()

    def ileri(self, nesil=None):
        with self.kilit:
            if nesil is not None and nesil != self.nesil:
                paket = self.durum()
                paket["yoksay"] = True
                return paket
            if self.indeks + 1 >= len(self.yollar):
                self.hata = "Son görüntü."
                return self.durum()
            self.indeks += 1
            self.hata = None
            olay = "OBSERVE"
            if self.plan is not None and isinstance(self.yuva_profil, dict):
                sonraki = _oturum_adi(self.yollar[self.indeks])
                if sonraki == getattr(self, "son_oturum", None):
                    olay = "RECHECK"
            return self._adim(self.yollar[self.indeks], self.indeks, olay=olay)

    def yeniden(self):
        with self.kilit:
            if self.indeks < 0 or self.indeks >= len(self.yollar):
                self.hata = "Yeniden kontrol için görüntü yok."
                return self.durum()
            self.hata = None
            return self._adim(self.yollar[self.indeks], self.indeks, olay="RECHECK")

    def geri(self):
        with self.kilit:
            if self.indeks <= 0:
                self.hata = "İlk görüntü."
                return self.durum()
            hedef = self.indeks - 1
            self._sifirla()
            if self.bagimsiz:
                self.indeks = hedef
                self.hata = None
                return self._adim(self.yollar[hedef], hedef)
            sonuc = None
            for indeks in range(hedef + 1):
                sonuc = self._adim(self.yollar[indeks], indeks)
            self.indeks = hedef
            self.hata = None
            return sonuc

    def sifirla(self):
        with self.kilit:
            self.nesil += 1
            self.indeks = -1
            self.izleme = []
            self.sureler = []
            self._sifirla()
            self.hata = None
            return self.durum()

    def basa(self):
        with self.kilit:
            self.indeks = -1
            self._sifirla()
            self.hata = None
            return self.durum()

    def recete(self, ad):
        with self.kilit:
            if ad not in ("uretim", "test"):
                self.hata = "Reçete yok."
                return self.durum()
            self.recete_adi = ad
            self.basa_ic()
            return self.durum()

    def basa_ic(self):
        self.indeks = -1
        self._sifirla()
        self.hata = None

    def durum(self):
        paket = dict(self.son or _bos())
        paket.update(
            {
                "mod": self.mod,
                "yolo": self.yolo,
                "recete": self.recete_adi,
                "indeks": self.indeks,
                "adet": len(self.yollar),
                "hata": self.hata,
                "bagimsiz": self.bagimsiz,
                "uygunsuz_senaryolar": list(getattr(self, "uygunsuz", [])),
                "nesil": self.nesil,
                "izleme": list(self.izleme),
                "recete_kayit": self._recete(),
                "physical_data_collected": False,
                "resmi_sonuc": False,
                "o1_olcumu": False,
                "model": self.modul.model_ozet(),
                "esik_alti": list(getattr(self.modul, "son_esik_alti", []) or []),
                "segman_geometri": getattr(self.modul, "son_segman", None),
            }
        )
        if self.yolo:
            paket["temsil"] = False
        return paket

    def _sifirla(self):
        self._bag = KararBaglanti(self._recete())
        self.son_oturum = None
        self.gecmis = []
        self.plan = None
        self.son = None
        self.ek_zaman = 0
        self.oturum_gozlem = []
        self.talep_iz = TalepIz()

    def _recete(self):
        if self.recete_adi == "test":
            return test_recetesi()
        return json.loads((KOK / "configs" / "assembly_recipe.json").read_text(encoding="utf-8"))

    def _adim(self, yol, indeks, olay="OBSERVE"):
        if self.yolo:
            return self._isle(yol, indeks, olay)
        return self._simulasyon(yol, indeks, olay)

    def _simulasyon(self, yol, indeks, olay="OBSERVE"):
        kayit = json.loads(Path(yol).read_text(encoding="utf-8"))
        oturum = kayit.get("session_id")
        if self.gecmis and self.gecmis[-1].get("session_id") != oturum:
            self._bag = KararBaglanti(self._recete())
            self.gecmis = []
            self.plan = None
            self.oturum_gozlem = []
        if olay == "RECHECK":
            kayit = dict(kayit)
            kayit["event_type"] = "RECHECK"
            kayit["decision_point_id"] = "R-" + str(kayit.get("decision_point_id"))
        self.oturum_gozlem = getattr(self, "oturum_gozlem", [])
        self.oturum_gozlem.append(kayit)
        karar = self._bag.karar(kayit)
        ortam = "test" if self.recete_adi == "test" else "production"
        plan = kurtar(self._recete(), karar, ortam=ortam, plan_id="plan-simulasyon")
        dogrulama = None
        if kayit.get("event_type") == "RECHECK" and self.plan is not None:
            dogrulama = dogrula_plani(self._recete(), self.plan, list(self.oturum_gozlem), karar, ortam=ortam)
        elif kayit.get("event_type") == "RECHECK":
            dogrulama = type("Bos", (), {"neden": "plan_yok", "mesaj": None})()
        if plan.mesaj is not None and plan.mesaj.get("status") == "PLAN_FOUND":
            self.plan = plan.mesaj
        self.gecmis.append(
            {
                "session_id": oturum,
                "decision_point_id": karar["decision_point_id"],
                "timestamp_ms": karar["timestamp_ms"],
                "event_type": kayit.get("event_type"),
                "error_codes": list(karar["error_codes"]),
                "assembly_state": [
                    {"part_id": parca["part_id"], "assembly_state": parca["assembly_state"]}
                    for parca in karar["parts"]
                ],
            }
        )
        goster = dict(kayit)
        goster["image"] = dict(kayit.get("image") or {})
        if goster["image"].get("path"):
            goster["image"]["path"] = str((Path(yol).parents[1] / goster["image"]["path"]).resolve())
        self.son = {
            "gozlem": goster,
            "karar": karar,
            "kurtarma": {"neden": plan.neden, "mesaj": plan.mesaj, "inceleme": list(getattr(plan, "inceleme", ()) or ())},
            "dogrulama": None if dogrulama is None else {"neden": dogrulama.neden, "mesaj": dogrulama.mesaj},
            "gecmis": list(self.gecmis),
            "goruntu": goster["image"].get("path"),
            "temsil": True,
            "yolo": False,
            "sure": None,
            "gozlem_talebi": self.talep_iz.uygula(talep(kayit, karar), oturum),
        }
        self.izleme.append({"ad": Path(yol).name, "olay": kayit.get("event_type"), "indeks": indeks})
        self.izleme = self.izleme[-30:]
        if karar.get("frame_id") != kayit.get("frame_id"):
            self.hata = "Gözlem ve karar aynı kareye ait değil."
        return self.durum()

    def _isle(self, yol, indeks, olay="OBSERVE"):
        import cv2 as cv

        oku_bas = time.perf_counter()
        goruntu = cv.imread(str(yol))
        oku_bit = time.perf_counter()
        if goruntu is None:
            self.hata = "Görüntü okunamadı."
            return self.durum()
        yukseklik, genislik = goruntu.shape[:2]
        oturum = _oturum_adi(yol) if isinstance(self.yuva_profil, dict) else "gorsel-oynatici"
        if self.bagimsiz and olay == "OBSERVE" and oturum != getattr(self, "son_oturum", None):
            self._bag = KararBaglanti(self._recete())
            self.gecmis = []
            self.plan = None
            self.ek_zaman = 0
            self.oturum_gozlem = []
        self.son_oturum = oturum
        self.ek_zaman = getattr(self, "ek_zaman", 0) + (1 if olay == "RECHECK" else 0)
        zaman = (indeks + 1) * 1000 + self.ek_zaman
        nokta = "G{0:04d}".format(indeks + 1) if olay == "OBSERVE" else "R{0:04d}-{1}".format(indeks + 1, self.ek_zaman)
        cerceve = {
            "decision_point_id": nokta,
            "source": "representative",
            "image": {"width": genislik, "height": yukseklik, "path": str(yol.resolve())},
            "session_id": oturum,
            "event_type": olay,
            "timestamp_ms": zaman,
            "frame_id": yol.stem,
        }
        if getattr(self, "on_profil", False):
            profil = _on_profil(yol)
            if profil is not None:
                cerceve["yuva_profil"] = profil
        elif getattr(self, "kamera_profil", False):
            profil = _kamera_profili(yol)
            if profil is not None:
                cerceve["yuva_profil"] = profil
        elif isinstance(self.yuva_profil, dict):
            cerceve["yuva_profil"] = self.yuva_profil
        ham = self.modul.gozlem(cerceve, goruntu)
        gorsel_bitti = time.perf_counter()
        gozlem = uyarla(
            ham,
            decision_point_id=cerceve["decision_point_id"],
            source="representative",
            image=cerceve["image"],
            session_id=cerceve["session_id"],
            event_type=olay,
            timestamp_ms=zaman,
            frame_id=yol.stem,
        )
        karar_basi = time.perf_counter()
        karar = self._bag.karar(gozlem)
        self.oturum_gozlem = getattr(self, "oturum_gozlem", [])
        self.oturum_gozlem.append(gozlem)
        ortam = "test" if self.recete_adi == "test" else "production"
        plan = kurtar(self._recete(), karar, ortam=ortam, plan_id="plan-gorsel", hafiza=getattr(self._bag, "hafiza", None))
        dogrulama = None
        if olay == "RECHECK" and self.plan is not None:
            dogrulama = dogrula_plani(self._recete(), self.plan, list(self.oturum_gozlem), karar, ortam=ortam)
        elif olay == "RECHECK":
            dogrulama = type("Bos", (), {"neden": "plan_yok", "mesaj": None})()
        karar_bitti = time.perf_counter()
        if plan.mesaj is not None and plan.mesaj.get("status") == "PLAN_FOUND":
            self.plan = plan.mesaj
        self.gecmis.append(
            {
                "decision_point_id": karar["decision_point_id"],
                "timestamp_ms": zaman,
                "event_type": olay,
                "error_codes": list(karar["error_codes"]),
                "assembly_state": [
                    {"part_id": parca["part_id"], "assembly_state": parca["assembly_state"]}
                    for parca in karar["parts"]
                ],
            }
        )
        self.son = {
            "gozlem": gozlem,
            "karar": karar,
            "kurtarma": {"neden": plan.neden, "mesaj": plan.mesaj, "inceleme": list(getattr(plan, "inceleme", ()) or ())},
            "dogrulama": None if dogrulama is None else {"neden": dogrulama.neden, "mesaj": dogrulama.mesaj},
            "gecmis": list(self.gecmis),
            "goruntu": str(yol.resolve()),
            "temsil": True,
            "yuvalar": getattr(self.modul, "son_yuva", None),
            "sure": self._sure(oku_bas, oku_bit, karar_basi, karar_bitti),
            "gozlem_talebi": self.talep_iz.uygula(talep(gozlem, karar, goruntu), oturum),
        }
        self.izleme.append({"ad": yol.name, "olay": olay, "indeks": indeks})
        self.izleme = self.izleme[-30:]
        return self.durum()

    def _sure(self, oku_bas, oku_bit, karar_basi, karar_bitti):
        olcum = dict(getattr(self.modul, "son_olcum", {}) or {})
        okuma = (oku_bit - oku_bas) * 1000
        karar = (karar_bitti - karar_basi) * 1000
        toplam = (karar_bitti - oku_bas) * 1000
        self.sureler.append(toplam)
        self.sureler = self.sureler[-200:]
        sirali = sorted(self.sureler)
        p95 = sirali[max(0, math.ceil(0.95 * len(sirali)) - 1)]
        ortalama = statistics.fmean(self.sureler)
        return {
            "okuma_ms": round(okuma, 2),
            "model_ms": round(olcum.get("model_ms", 0.0), 2),
            "on_islem_ms": round(olcum.get("on_islem_ms", 0.0), 2),
            "yolo_ms": round(olcum.get("yolo_ms", 0.0), 2),
            "son_islem_ms": round(olcum.get("son_islem_ms", 0.0) + olcum.get("gozlem_ms", 0.0), 2),
            "karar_ms": round(karar, 2),
            "toplam_ms": round(toplam, 2),
            "cikarim_fps": round(1000 / toplam, 2) if toplam else None,
            "ortalama_fps": round(1000 / ortalama, 2) if ortalama else None,
            "p95_ms": round(p95, 2),
            "adet": len(self.sureler),
            "ram_bayt": bellek_bayt(),
            "oynatma_fps": None,
            "olcum_yeri": "gelistirme_bilgisayari",
            "o1_olcumu": False,
        }


MONTAJ_SENARYOLARI = (
    "Doğru montaj: uygun görüntü yok. Test görselleri ayrı parça kutularıdır, takılı düzeneğe ait değildir.",
    "Eksik pul: uygun görüntü yok. Pulun görünmemesi, montajda eksik pul kararı değildir.",
    "Eksik segman: uygun görüntü yok. Segman yuvası ve kapak aynı düzeneğe ait değildir.",
    "Yanlış montaj sırası: uygun görüntü yok.",
    "Erken kapatma: uygun görüntü yok.",
    "Düzeltme sonrası başarı: uygun görüntü yok.",
    "Düzeltme sonrası başarısızlık: uygun görüntü yok.",
    "Belirsiz görüntü: tek kare üretim reçetesinde montaj oturumu sayılmaz.",
)


def _on_profil(yol):
    """Kamera numarası geometri seçer. Senaryo adı ve etiket okunmaz."""
    return _on_profil_sec(yol=str(yol))


def _kamera_profili(yol):
    """Dosya adındaki kamera numarası geometri seçer. Etiket ve hata kodu okunmaz."""
    return _sabit_profil_sec(yol=str(yol))


def _oturum_adi(yol):
    ad = Path(yol).stem
    for ayir in ("_T", "_R"):
        if ayir in ad:
            return ad.rsplit(ayir, 1)[0]
    return ad


def _klasor_profili(kok):
    yol = Path(kok) / "yuva_profil.json"
    if not yol.is_file():
        return None
    try:
        kayit = json.loads(yol.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return kayit if isinstance(kayit, dict) else None


def _v19_gosterim_yollari():
    """Etiket yalnız farklı sınıf kümesi seçer. Karar ve kutu modelden gelir."""
    goruntu = KOK / "test-seti" / "goruntuler"
    etiket = KOK / "test-seti" / "etiketler"
    if not goruntu.is_dir():
        return []
    gruplar = {}
    for yol in sorted(goruntu.glob("*.jpg")):
        siniflar = []
        kayit = etiket / (yol.stem + ".txt")
        if kayit.is_file():
            for satir in kayit.read_text(encoding="utf-8").splitlines():
                parca = satir.split()
                if parca and parca[0].isdigit():
                    siniflar.append(parca[0])
        anahtar = tuple(sorted(set(siniflar)))
        gruplar.setdefault(anahtar, yol)
    return list(gruplar.values())[:6]


def _simulasyon_kayitlari(kok):
    manifest = kok / "manifest.json"
    if not manifest.is_file():
        return []
    oturumlar = list(json.loads(manifest.read_text(encoding="utf-8")).get("sessions") or [])
    for ad in ("session_erken_kapatma", "session_duzeltme_basarisiz"):
        if ad not in oturumlar and (kok / ad / "observations").is_dir():
            oturumlar.append(ad)
    kayitlar = []
    for ad in oturumlar:
        klasor = kok / ad / "observations"
        if klasor.is_dir():
            kayitlar.extend(sorted(klasor.glob("*.json")))
    return kayitlar


def _video_kareleri(kaynak, kok):
    import cv2 as cv

    cap = cv.VideoCapture(str(kaynak))
    if not cap.isOpened():
        return []
    yazilan = []
    try:
        while len(yazilan) < 24:
            ok, goruntu = cap.read()
            if not ok or goruntu is None:
                break
            hedef = kok / "kare_{0:04d}.png".format(len(yazilan) + 1)
            if cv.imwrite(str(hedef), goruntu):
                yazilan.append(hedef)
    finally:
        cap.release()
    return yazilan


def _bos():
    return {"gozlem": None, "karar": None, "kurtarma": None, "dogrulama": None, "gecmis": [], "goruntu": None, "temsil": True}


OYNATICI = GorselOynatici()
