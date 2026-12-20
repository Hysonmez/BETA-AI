"""V19 tespitini mevcut Observation satırına bağlar. Karar üretmez."""

import json
import os
from pathlib import Path

import cv2 as cv

from vision.model_secim import aktif as model_aktif
from vision.profil_sec import sec as profil_sec
from vision.runtime import detect, observe, oturum_al, tespit
from vision.segman_geometri import gozleme_uygula
from vision.yuva import degerlendir, profil_yukle, uygula


KOK = Path(__file__).resolve().parents[2]
VARSAYILAN_MODEL = KOK / "model" / "v19_best.onnx"
VARSAYILAN_AYAR = KOK / "configs" / "vision.json"
GELISTIRME_SECIMI = KOK / "configs" / "gelistirme_model.json"


class GorselModul:
    """Tek oturum. Aynı karede model yeniden yüklenmez."""

    def __init__(self, model=None, ayar=None, yuva=None):
        secim = model_aktif() if model is None else None
        if model is None and not secim["hazir"]:
            self.model = ""
            self.model_surum = secim["surum"]
            self.model_hazir = False
            self.model_neden = secim["neden"]
        else:
            self.model = str(model or secim["yol_mutlak"])
            self.model_surum = secim["surum"] if model is None else Path(self.model).stem
            self.model_hazir = Path(self.model).is_file()
            self.model_neden = None if self.model_hazir else "dosya_yok"
        self.ayar_yolu = Path(ayar) if ayar else VARSAYILAN_AYAR
        self.yuva_yolu = yuva or os.environ.get("DUP4_YUVA_PROFIL")
        self._oturum = None
        self._ayar = None
        self._yuva = None
        self.son_yuva = None
        self.son_esik_alti = []
        self.son_kutular = []
        self.son_segman = None

    def oturum(self):
        if not self.model_hazir:
            raise RuntimeError(self.model_neden or "model_yok")
        if self._oturum is None:
            self._oturum = oturum_al(self.model, "cpu")
        return self._oturum

    def model_ozet(self):
        return {
            "surum": self.model_surum,
            "yol": self.model,
            "hazir": self.model_hazir,
            "neden": self.model_neden,
            "cikarim": self.model_hazir,
        }

    def ayar(self):
        if self._ayar is None:
            self._ayar = json.loads(self.ayar_yolu.read_text(encoding="utf-8"))
        return self._ayar

    def yuva_profil(self):
        if self._yuva is None:
            self._yuva = profil_yukle(self.yuva_yolu)
        return self._yuva

    def gozlem(self, cerceve, goruntu=None):
        if not isinstance(cerceve, dict):
            raise ValueError("cerceve")
        cfg = dict(self.ayar())
        cfg["session_id"] = cerceve.get("session_id") or cfg.get("session_id") or "oturum"
        cfg["min_conf"] = float(cfg.get("min_conf", 0.5))
        if cerceve.get("calibration") is not None:
            cfg["calibration"] = cerceve.get("calibration")
        indeks = cerceve.get("frame_id") or 1
        zaman = cerceve.get("timestamp_ms")
        if type(zaman) is not int:
            zaman = 0
        olay = cerceve.get("event_type") or "OBSERVE"
        if goruntu is None:
            goruntu = _oku((cerceve.get("image") or {}).get("path"))
        else:
            goruntu = _kabul(goruntu)
        if goruntu is None or not self.model_hazir:
            self.son_olcum = {"model_ms": 0.0, "on_islem_ms": 0.0, "yolo_ms": 0.0, "son_islem_ms": 0.0, "gozlem_ms": 0.0}
            self.son_yuva = None
            self.son_esik_alti = []
            self.son_kutular = []
            self.son_segman = None
            return _bos_satirlar(cfg, indeks, zaman, olay)
        import time

        from vision.runtime import son_sure

        model_bas = time.perf_counter()
        oturum = self.oturum()
        model_ms = (time.perf_counter() - model_bas) * 1000
        bas = time.perf_counter()
        kutular = tespit(oturum, goruntu, cfg["min_conf"])
        self.son_kutular = list(kutular)
        self.son_esik_alti = _esik_alti(oturum, goruntu, kutular, cfg["min_conf"])
        orta = time.perf_counter()
        satir = observe(
            goruntu,
            kutular,
            cfg,
            indeks,
            zaman,
            olay,
            cerceve.get("visible"),
        )
        if isinstance(cerceve.get("yuva_profil"), dict):
            profil = cerceve.get("yuva_profil")
        elif cerceve.get("yuva_profil"):
            profil = profil_yukle(cerceve.get("yuva_profil"))
        else:
            yol = None
            if isinstance(cerceve.get("image"), dict):
                yol = cerceve["image"].get("path")
            profil = profil_sec(cerceve.get("frame_id"), yol, cerceve.get("kamera"))
            if profil is None:
                profil = self.yuva_profil()
        self.son_yuva = degerlendir(goruntu, kutular, profil)
        satir = uygula(satir, self.son_yuva)
        satir, self.son_segman = gozleme_uygula(satir, goruntu, kutular, self.son_yuva)
        if isinstance(self.son_yuva, dict):
            self.son_yuva["segman_geometri"] = self.son_segman
        bitis = time.perf_counter()
        olcum = son_sure()
        olcum["model_ms"] = model_ms
        olcum["gozlem_ms"] = (bitis - orta) * 1000
        olcum["cikarim_ms"] = (orta - bas) * 1000
        self.son_olcum = olcum
        return satir


def _esik_alti(oturum, goruntu, kutular, esik):
    """Eşik altı skor yalnız tanı içindir. Karar ve yuva bu listeyi okumaz."""
    if kutular:
        return []
    zayif = detect(oturum, goruntu, 0.25)
    en_yuksek = {}
    for aday in zayif:
        ad = aday.get("name")
        guven = float(aday.get("confidence") or 0)
        if guven >= float(esik):
            continue
        if ad not in en_yuksek or guven > en_yuksek[ad]:
            en_yuksek[ad] = guven
    return [
        {"sinif": ad, "guven": round(guven, 3), "karar_girdisi": False}
        for ad, guven in en_yuksek.items()
    ]


def _gelistirme_modeli():
    """Geliştirme seçimi. Dosya yoksa ürün V19 kalır. O1 paketini değiştirmez."""
    if not GELISTIRME_SECIMI.is_file():
        return {"yol": VARSAYILAN_MODEL, "surum": "v19"}
    try:
        kayit = json.loads(GELISTIRME_SECIMI.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"yol": VARSAYILAN_MODEL, "surum": "v19"}
    aktif = kayit.get("aktif") if isinstance(kayit, dict) else None
    adaylar = kayit.get("modeller") if isinstance(kayit, dict) else None
    if not isinstance(aktif, str) or not isinstance(adaylar, dict):
        return {"yol": VARSAYILAN_MODEL, "surum": "v19"}
    goreli = adaylar.get(aktif)
    if not isinstance(goreli, str) or not goreli:
        return {"yol": VARSAYILAN_MODEL, "surum": "v19"}
    yol = (KOK / goreli).resolve()
    try:
        kok = KOK.resolve()
        yol.relative_to(kok)
    except (OSError, ValueError):
        return {"yol": VARSAYILAN_MODEL, "surum": "v19"}
    if not yol.is_file():
        return {"yol": VARSAYILAN_MODEL, "surum": "v19"}
    return {"yol": yol, "surum": aktif}


def _oku(yol):
    if not isinstance(yol, str) or not yol:
        return None
    try:
        goruntu = cv.imread(yol)
    except cv.error:
        return None
    return _kabul(goruntu)


def _kabul(goruntu):
    if goruntu is None or getattr(goruntu, "size", 0) == 0:
        return None
    yukseklik, genislik = goruntu.shape[:2]
    if min(genislik, yukseklik) < 32:
        return None
    gri = cv.cvtColor(goruntu, cv.COLOR_BGR2GRAY)
    if float(gri.std()) < 2.0:
        return None
    return goruntu


def _bos_satirlar(cfg, indeks, zaman, olay):
    satirlar = []
    for yuva in cfg["slots"]:
        satirlar.append(
            {
                "session_id": cfg["session_id"],
                "frame_id": indeks,
                "timestamp_ms": zaman,
                "part_id": yuva,
                "bbox": None,
                "confidence": 0.0,
                "visibility": "UNKNOWN",
                "gap_mm": None,
                "evidence_id": "{0}-{1}-{2}".format(cfg["session_id"], indeks, yuva),
                "event_type": olay,
            }
        )
    return satirlar
