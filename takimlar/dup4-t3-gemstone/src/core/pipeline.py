"""Mesaj akışı. Görüntü ve karar algoritması çağrı noktasında kalır."""

from pathlib import Path

from edge.healthcheck import denetle
from recovery.mcra import uretim_kapisi_acik
from recovery.recover import kurtar
from recovery.verify import dogrula_plani

from .contracts import mesaj_dogrula
from .init import UygulamaHatasi
from .session import Oturum
from .storage import yaz


class GorselBaglanti:
    """Tebarek görüntü modülünün yeri. Çıkarım bu sınıfta yoktur."""

    def __init__(self, modul=None):
        self.modul = modul

    def gozlem(self, cerceve):
        if self.modul is None or not hasattr(self.modul, "gozlem"):
            raise UygulamaHatasi("gorsel_modul_yok")
        from vision.adapter import model_kapisi, uyarla

        if not isinstance(cerceve, dict):
            raise UygulamaHatasi("cerceve_yok")
        if "model" in cerceve:
            model_kapisi(cerceve.get("model"))
        satirlar = self.modul.gozlem(cerceve)
        return uyarla(
            satirlar,
            decision_point_id=cerceve.get("decision_point_id"),
            source=cerceve.get("source"),
            image=cerceve.get("image"),
            session_id=cerceve.get("session_id"),
            event_type=cerceve.get("event_type"),
            timestamp_ms=cerceve.get("timestamp_ms"),
            frame_id=cerceve.get("frame_id"),
            kalibrasyon=cerceve.get("calibration"),
        )


class KararBaglanti:
    """Tek Observation alır. Reçete ve hafıza kurucudadır.

    decision_engine.py yoktur. Reçete verilmeden karar üretilmez.
    """

    def __init__(self, recete=None, hafiza=None):
        self.recete = recete
        self.hafiza = hafiza

    def hazir(self):
        """Reçete ve mevcut karar_uret varsa karar üretilebilir.

        Bu, doğrulanmış üretim reçetesi veya resmî Micro F1 değildir.
        decision_engine.py adında ayrı bir dosya yoktur.
        """
        if not isinstance(self.recete, dict):
            return False
        try:
            from decision.karar import karar_uret
        except ImportError:
            return False
        return callable(karar_uret)

    def karar(self, gozlem):
        if self.recete is None:
            raise UygulamaHatasi("karar_motoru_yok")
        from decision.karar import karar_uret

        if isinstance(self.hafiza, dict) and gozlem.get("session_id") != self.hafiza.get("session_id"):
            raise UygulamaHatasi("oturum_farkli")
        self.hafiza, karar = karar_uret(self.recete, gozlem, self.hafiza)
        return karar

    def yeni_oturum(self):
        """Önceki oturum belleği yeni oturuma taşınmaz."""
        self.hafiza = None


class Hatti:
    def __init__(self, mod, recete, kayit_koku, gorsel=None, karar_motoru=None):
        if mod not in ("representative", "production"):
            raise UygulamaHatasi("mod_gecersiz")
        self.mod = mod
        self.recete = recete
        self.kayit_koku = Path(kayit_koku)
        self.gorsel = gorsel
        self.karar_motoru = karar_motoru
        self.oturum = Oturum()
        self.son_plan = None
        self.son_hata_gozlem = None
        self.son_hata_karar = None

    def isle(self, gozlem, karar, yeni_gozlemler=None, yeni_karar=None, dugum_siniri=None):
        if self.mod == "production":
            return self._gercek_dur()
        if not isinstance(self.recete, dict) or self.recete.get("role") != "representative":
            return _dur(["recete_uygunsuz"])
        mesaj_dogrula("observation", gozlem)
        mesaj_dogrula("decision", karar)
        self.oturum.ekle(gozlem, "observation")
        self.oturum.ekle(karar, "decision")
        if gozlem["session_id"] != karar["session_id"]:
            raise UygulamaHatasi("oturum_farkli")
        if gozlem["decision_point_id"] != karar["decision_point_id"]:
            raise UygulamaHatasi("karar_noktasi_farkli")
        onceki_plan = self.son_plan
        onceki_gozlem = self.son_hata_gozlem
        onceki_karar = self.son_hata_karar
        sonuc = kurtar(
            self.recete,
            karar,
            ortam="test",
            dugum_siniri=dugum_siniri,
        )
        dogrulama_sonuc = sonuc
        dogrulama_gozlem = gozlem
        dogrulama_karar = karar
        if gozlem.get("event_type") == "RECHECK" and onceki_plan is not None:
            dogrulama_sonuc = onceki_plan
            dogrulama_gozlem = onceki_gozlem
            dogrulama_karar = onceki_karar
            if yeni_gozlemler is None:
                yeni_gozlemler = [gozlem]
            if yeni_karar is None:
                yeni_karar = karar
        if sonuc.mesaj is not None and sonuc.mesaj.get("status") == "PLAN_FOUND":
            self.son_plan = sonuc
            self.son_hata_gozlem = gozlem
            self.son_hata_karar = karar
        dogrulama = _dogrulama(
            self.recete,
            dogrulama_sonuc,
            dogrulama_gozlem,
            dogrulama_karar,
            yeni_gozlemler,
            yeni_karar,
            self.oturum,
        )
        kayit = _paket(gozlem, karar, sonuc, dogrulama, temsil=True)
        self._sakla(kayit)
        return kayit

    def _gercek_dur(self):
        nedenler = []
        if not uretim_kapisi_acik(self.recete):
            nedenler.append("recete_dogrulanmadi")
        saglik = denetle()
        model = (saglik.get("model") or {}).get("durum")
        if model != "OKUNDU":
            nedenler.append("model_yok")
        kamera = saglik.get("kamera") or {}
        if kamera.get("gstreamer_acildi") is not True:
            nedenler.append("kamera_yok")
        if self.gorsel is None:
            nedenler.append("gorsel_modul_yok")
        if self.karar_motoru is None:
            nedenler.append("karar_motoru_yok")
        return {
            "durdu": True,
            "nedenler": nedenler,
            "gozlem": None,
            "karar": None,
            "kurtarma": None,
            "dogrulama": None,
            "o1": saglik,
            "temsil": False,
            "cikarim_yapildi": False,
        }

    def _sakla(self, kayit):
        oturum = kayit["gozlem"]["session_id"]
        nokta = kayit["gozlem"]["decision_point_id"]
        yaz(self.kayit_koku, oturum, nokta, "observation.json", kayit["gozlem"])
        yaz(self.kayit_koku, oturum, nokta, "decision.json", kayit["karar"])
        yaz(self.kayit_koku, oturum, nokta, "recovery_durum.json", kayit["kurtarma"])
        yaz(self.kayit_koku, oturum, nokta, "verification_durum.json", kayit["dogrulama"])
        yaz(self.kayit_koku, oturum, nokta, "kayit_turu.json", {"temsil": True, "uretim": False})


def _dogrulama(recete, sonuc, gozlem, karar, yeni_gozlemler, yeni_karar, oturum):
    if sonuc.mesaj is None:
        return {"mesaj": None, "neden": sonuc.neden, "uygulandi": False}
    if sonuc.mesaj.get("status") != "PLAN_FOUND":
        return {"mesaj": None, "neden": sonuc.neden, "uygulandi": False}
    if not yeni_gozlemler or yeni_karar is None:
        return {"mesaj": None, "neden": "kanit_bekleniyor", "uygulandi": False}
    for kayit in yeni_gozlemler:
        mesaj_dogrula("observation", kayit)
        if kayit["timestamp_ms"] <= karar["timestamp_ms"]:
            raise UygulamaHatasi("kronoloji")
        try:
            oturum.ekle(kayit, "observation")
        except UygulamaHatasi as exc:
            if exc.kod != "olay_tekrarli":
                raise
    mesaj_dogrula("decision", yeni_karar)
    if yeni_karar["timestamp_ms"] <= karar["timestamp_ms"]:
        raise UygulamaHatasi("kronoloji")
    try:
        oturum.ekle(yeni_karar, "decision")
    except UygulamaHatasi as exc:
        if exc.kod != "olay_tekrarli":
            raise
    dogrulama = dogrula_plani(recete, sonuc.mesaj, [gozlem, *yeni_gozlemler], yeni_karar, ortam="test")
    return {
        "mesaj": dogrulama.mesaj,
        "neden": dogrulama.neden,
        "uygulandi": False,
        "gercek_basari": dogrulama.gercek_basari,
    }


def _paket(gozlem, karar, sonuc, dogrulama, temsil):
    return {
        "durdu": False,
        "nedenler": [],
        "gozlem": gozlem,
        "karar": karar,
        "kurtarma": {
            "mesaj": sonuc.mesaj,
            "neden": sonuc.neden,
            "arama_durumu": sonuc.arama_durumu,
            "cozum_yok": sonuc.cozum_yok,
            "uygulandi": False,
        },
        "dogrulama": dogrulama,
        "temsil": temsil,
        "cikarim_yapildi": False,
    }


def _dur(nedenler):
    return {
        "durdu": True,
        "nedenler": nedenler,
        "gozlem": None,
        "karar": None,
        "kurtarma": None,
        "dogrulama": None,
        "temsil": True,
        "cikarim_yapildi": False,
    }
