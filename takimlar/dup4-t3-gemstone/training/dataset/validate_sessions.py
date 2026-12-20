"""Bağımsız test oturumları. expected.json yalnız değerlendirme katmanındadır."""

import json
from pathlib import Path


HATA_KODLARI = ("E01", "E02", "E03", "E04")


def kronolojik_hatalar(noktalar):
    """Karar noktaları timestamp_ms sırasında artmalıdır."""
    hatalar = []
    onceki = None
    kimlikler = set()
    for sira, nokta in enumerate(noktalar):
        kimlik = nokta.get("decision_point_id")
        zaman = nokta.get("timestamp_ms")
        if not kimlik:
            hatalar.append("karar noktası kimliği yok")
        elif kimlik in kimlikler:
            hatalar.append("karar noktası tekrarlı: {0}".format(kimlik))
        else:
            kimlikler.add(kimlik)
        if type(zaman) is not int:
            hatalar.append("zaman damgası yok: {0}".format(kimlik or sira))
            continue
        if onceki is not None and zaman <= onceki:
            hatalar.append("kronolojik değil: {0}".format(kimlik or sira))
        onceki = zaman
    return hatalar


def beklenen_hatalar(kayit):
    """Puanlama kaydı. Çıkarım girdisi değildir."""
    hatalar = []
    if not isinstance(kayit, dict):
        return ["expected.json nesne değil"]
    if kayit.get("role") != "evaluation_only":
        hatalar.append("rol evaluation_only olmalıdır")
    if not kayit.get("session_id"):
        hatalar.append("oturum kimliği yok")
    noktalar = kayit.get("decision_points")
    if not isinstance(noktalar, list):
        hatalar.append("karar noktası listesi yok")
        return hatalar
    for nokta in noktalar:
        kodlar = nokta.get("error_codes")
        if not isinstance(kodlar, list) or any(kod not in HATA_KODLARI for kod in kodlar):
            hatalar.append("hata kodu E01-E04 dışında")
        if not nokta.get("frame_id"):
            hatalar.append("kare kimliği yok")
    hatalar.extend(kronolojik_hatalar(noktalar))
    return hatalar


def manifest_hatalar(kayit):
    hatalar = []
    if not isinstance(kayit, dict):
        return ["manifest nesne değil"]
    if kayit.get("role") != "independent_evaluation":
        hatalar.append("rol independent_evaluation olmalıdır")
    if kayit.get("physical_data_collected") is not False and kayit.get("physical_data_collected") is not True:
        hatalar.append("fiziksel veri durumu yok")
    oturumlar = kayit.get("sessions")
    if not isinstance(oturumlar, list):
        hatalar.append("oturum listesi yok")
    elif kayit.get("physical_data_collected") is False and oturumlar:
        hatalar.append("toplanmamış sette oturum yazılamaz")
    return hatalar


def bagimsiz_test_dogrula(kok):
    """Fiziksel set yoksa skor üretmez. Eski kare/daire klasörünü oturum saymaz."""
    kok = Path(kok)
    manifest_yolu = kok / "manifest.json"
    if not manifest_yolu.is_file():
        return {"hazir": False, "uyarilar": ["manifest yok"], "hatalar": []}
    manifest = json.loads(manifest_yolu.read_text(encoding="utf-8"))
    hatalar = manifest_hatalar(manifest)
    uyarilar = []
    if manifest.get("physical_data_collected") is False:
        uyarilar.append("fiziksel bağımsız test seti henüz yok")
    if (kok / "goruntuler").is_dir():
        uyarilar.append("kare/daire görüntüleri bağımsız montaj seti değildir")
    for oturum in manifest.get("sessions") or []:
        klasor = kok / oturum
        if not (klasor / "frames").is_dir():
            hatalar.append("{0} frames yok".format(oturum))
        beklenen = klasor / "expected.json"
        if not beklenen.is_file():
            hatalar.append("{0} expected.json yok".format(oturum))
            continue
        kayit = json.loads(beklenen.read_text(encoding="utf-8"))
        if kayit.get("session_id") != oturum:
            hatalar.append("{0} oturum kimliği uyuşmuyor".format(oturum))
        hatalar.extend(beklenen_hatalar(kayit))
        _kare_varligi(klasor / "frames", kayit, hatalar)
    return {
        "hazir": manifest.get("physical_data_collected") is True and not hatalar,
        "uyarilar": uyarilar,
        "hatalar": hatalar,
    }


def _kare_varligi(frames, kayit, hatalar):
    for nokta in kayit.get("decision_points") or []:
        kare = nokta.get("frame_id")
        if not kare:
            continue
        adaylar = list(frames.glob(kare + ".*")) if frames.is_dir() else []
        if not adaylar:
            hatalar.append("kare dosyası yok: {0}".format(kare))
