"""Puanlama girişi. Kart metriği ve resmî sonuç yazmaz."""

import json
from pathlib import Path


HATA_KODLARI = ("E01", "E02", "E03", "E04")
DENEYLER = {
    "A": {"producer": "yolo", "izinli": frozenset({"E01"})},
    "B": {"producer": "yolo_opencv", "izinli": frozenset({"E01", "E02"})},
    "C": {"producer": "decision_engine", "izinli": frozenset(HATA_KODLARI)},
    "D": {"producer": "decision_engine", "izinli": frozenset(HATA_KODLARI)},
}


class DegerlendirmeHatasi(Exception):
    """Geçersiz puanlamayı durdurur. Kısmi skor döndürmez."""

    def __init__(self, kod):
        self.kod = kod
        super().__init__(kod)


def takim_koku():
    return Path(__file__).resolve().parents[2]


def resmi_kosullar(test_koku=None, model_koku=None):
    """Bağımsız sıralı oturum ve V1.3 ONNX yoksa resmî sonuç kapalıdır."""
    kok = takim_koku()
    test_koku = Path(test_koku) if test_koku is not None else kok / "test-seti"
    model_koku = Path(model_koku) if model_koku is not None else kok / "model"
    bagimsiz = False
    neden = "bagimsiz_test_yok"
    manifest = test_koku / "manifest.json"
    if manifest.is_file():
        try:
            kayit = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DegerlendirmeHatasi("manifest_okunamadi") from exc
        oturumlar = kayit.get("sessions")
        bagimsiz = (
            kayit.get("role") == "independent_evaluation"
            and kayit.get("physical_data_collected") is True
            and isinstance(oturumlar, list)
            and bool(oturumlar)
        )
        if not bagimsiz:
            neden = "bagimsiz_test_yok"
    # goruntuler klasörü kutu tespit setidir. Eski kare/daire denemesi de bu adla kapanır.
    # Sıralı montaj oturumu bu klasörde resmî Micro F1 açmaz.
    if (test_koku / "goruntuler").is_dir():
        bagimsiz = False
        neden = "kare_daire_seti"
    calisan = model_koku.is_dir() and any(model_koku.glob("*.onnx"))
    if bagimsiz and not calisan:
        neden = "model_yok"
    elif bagimsiz and calisan:
        neden = None
    return {
        "bagimsiz_test": bagimsiz,
        "calisan_model": calisan,
        "neden": neden,
    }


def degerlendirme_hazirla(beklenen, tahminler, planlar=None, referanslar=None, dogrulamalar=None, recete=None):
    """Bellekteki kayıtları puanlar. sonuc.json yazmaz."""
    from .experiment_runner import deneyleri_karsilastir
    from .recovery_metrics import duzeltme_metrikleri
    from .report import raporla
    from .verification_metrics import dogrulama_metrikleri

    deneyler = deneyleri_karsilastir(beklenen, tahminler)
    anahtarlar = _anahtarlar(beklenen)
    duzeltme = None
    if planlar is not None:
        duzeltme = duzeltme_metrikleri(planlar, referanslar or [], recete)
        _ayni_anahtar(planlar, anahtarlar)
    dogrulama = None
    if dogrulamalar is not None:
        dogrulama = dogrulama_metrikleri(dogrulamalar, anahtarlar)
    rapor = raporla(deneyler, duzeltme, dogrulama)
    rapor["resmi_kosul"] = resmi_kosullar()
    rapor["resmi_sonuc"] = False
    return rapor


def _anahtarlar(beklenen):
    anahtarlar = []
    for oturum in beklenen:
        for nokta in oturum["decision_points"]:
            anahtarlar.append((oturum["session_id"], nokta["decision_point_id"]))
    return anahtarlar


def _ayni_anahtar(kayitlar, beklenen):
    gelen = {(kayit["session_id"], kayit["decision_point_id"]) for kayit in kayitlar}
    if set(beklenen) != gelen:
        if set(beklenen) - gelen:
            raise DegerlendirmeHatasi("karar_noktasi_eksik")
        raise DegerlendirmeHatasi("karar_noktasi_eslesmedi")
