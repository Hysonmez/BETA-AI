"""Karar noktası Micro F1. Beklenen küme yalnız bu katmanda okunur."""

import json
from pathlib import Path

from .init import DENEYLER, HATA_KODLARI, DegerlendirmeHatasi


YASAK_ANAHTARLAR = frozenset({
    "expected",
    "expected_error_codes",
    "ground_truth",
    "reference_operation_count",
    "reference_plan_valid",
})


def beklenen_oku(yol):
    """Puanlama dosyası. Çıkarım girdisi değildir."""
    try:
        kayit = json.loads(Path(yol).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DegerlendirmeHatasi("beklenen_okunamadi") from exc
    if not isinstance(kayit, dict) or kayit.get("role") != "evaluation_only":
        raise DegerlendirmeHatasi("beklenen_rol")
    return kayit


def sizinti_denetle(kayit):
    if _sizinti(kayit):
        raise DegerlendirmeHatasi("gercek_cevap_sizintisi")


def hesapla(beklenen_oturumlar, tahmin_oturumlar, deney):
    kural = DENEYLER.get(deney)
    if kural is None:
        raise DegerlendirmeHatasi("deney_gecersiz")
    beklenen = _oturum_haritasi(beklenen_oturumlar, True)
    tahmin = _oturum_haritasi(tahmin_oturumlar, False)
    if set(beklenen) != set(tahmin):
        if set(beklenen) - set(tahmin):
            raise DegerlendirmeHatasi("oturum_eksik")
        raise DegerlendirmeHatasi("oturum_eslesmedi")
    tp, fp, fn, kodlar, nokta_sayisi = _say(beklenen, tahmin, kural)
    return _ozet(tp, fp, fn, kodlar, nokta_sayisi, deney)


def _say(beklenen, tahmin, kural):
    tp = fp = fn = 0
    kodlar = {kod: {"tp": 0, "fp": 0, "fn": 0} for kod in HATA_KODLARI}
    nokta_sayisi = 0
    for oturum in beklenen:
        gercekler = beklenen[oturum]
        tahminler = tahmin[oturum]
        if set(gercekler) != set(tahminler):
            if set(gercekler) - set(tahminler):
                raise DegerlendirmeHatasi("karar_noktasi_eksik")
            raise DegerlendirmeHatasi("karar_noktasi_eslesmedi")
        for kimlik in gercekler:
            gercek = gercekler[kimlik]
            dedi = tahminler[kimlik]
            if not dedi <= kural["izinli"]:
                raise DegerlendirmeHatasi("deney_gecersiz")
            nokta_sayisi += 1
            for kod in HATA_KODLARI:
                var = kod in gercek
                var_dedi = kod in dedi
                if var and var_dedi:
                    tp += 1
                    kodlar[kod]["tp"] += 1
                elif var_dedi:
                    fp += 1
                    kodlar[kod]["fp"] += 1
                elif var:
                    fn += 1
                    kodlar[kod]["fn"] += 1
    return tp, fp, fn, kodlar, nokta_sayisi


def _ozet(tp, fp, fn, kodlar, nokta_sayisi, deney):
    for ozet in kodlar.values():
        ozet["precision"] = _oran(ozet["tp"], ozet["tp"] + ozet["fp"])
        ozet["recall"] = _oran(ozet["tp"], ozet["tp"] + ozet["fn"])
        ozet["f1"] = _f1(ozet["tp"], ozet["fp"], ozet["fn"])
    return {
        "deney": deney,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": _oran(tp, tp + fp),
        "recall": _oran(tp, tp + fn),
        "micro_f1": _f1(tp, fp, fn),
        "kodlar": kodlar,
        "karar_noktasi_sayisi": nokta_sayisi,
        "hata_evreni": list(HATA_KODLARI),
    }


def _f1(tp, fp, fn):
    return _oran(2 * tp, 2 * tp + fp + fn)


def _oran(pay, payda):
    if payda == 0:
        return None
    return pay / payda


def _oturum_haritasi(oturumlar, beklenen_mi):
    if not isinstance(oturumlar, list) or not oturumlar:
        raise DegerlendirmeHatasi("oturum_yok")
    harita = {}
    for oturum in oturumlar:
        if not isinstance(oturum, dict):
            raise DegerlendirmeHatasi("oturum_yok")
        kimlik = oturum.get("session_id")
        if not isinstance(kimlik, str) or not kimlik:
            raise DegerlendirmeHatasi("oturum_yok")
        if kimlik in harita:
            raise DegerlendirmeHatasi("oturum_tekrarli")
        if beklenen_mi:
            if oturum.get("role") != "evaluation_only":
                raise DegerlendirmeHatasi("beklenen_rol")
        else:
            sizinti_denetle(oturum)
            _uretici(oturum)
        harita[kimlik] = _noktalar(oturum, beklenen_mi)
    return harita


def _uretici(oturum):
    deney = oturum.get("experiment")
    kural = DENEYLER.get(deney)
    if kural is None or oturum.get("producer") != kural["producer"]:
        raise DegerlendirmeHatasi("deney_gecersiz")


def _noktalar(oturum, beklenen_mi):
    noktalar = oturum.get("decision_points")
    if not isinstance(noktalar, list) or not noktalar:
        raise DegerlendirmeHatasi("karar_noktasi_yok")
    harita = {}
    for nokta in noktalar:
        if not isinstance(nokta, dict):
            raise DegerlendirmeHatasi("karar_noktasi_yok")
        kimlik = nokta.get("decision_point_id")
        if not isinstance(kimlik, str) or not kimlik:
            raise DegerlendirmeHatasi("karar_noktasi_yok")
        if kimlik in harita:
            raise DegerlendirmeHatasi("karar_noktasi_tekrarli")
        if beklenen_mi and (not isinstance(nokta.get("frame_id"), str) or not nokta.get("frame_id")):
            raise DegerlendirmeHatasi("kare_yok")
        harita[kimlik] = _kodlar(nokta.get("error_codes"))
    return harita


def _kodlar(kodlar):
    if not isinstance(kodlar, list):
        raise DegerlendirmeHatasi("hata_kumesi_gecersiz")
    if len(kodlar) != len(set(kodlar)):
        raise DegerlendirmeHatasi("hata_kodu_tekrarli")
    if any(kod not in HATA_KODLARI for kod in kodlar):
        raise DegerlendirmeHatasi("hata_kodu_gecersiz")
    return set(kodlar)


def _sizinti(kayit):
    if isinstance(kayit, dict):
        if kayit.get("role") == "evaluation_only":
            return True
        for anahtar, deger in kayit.items():
            if anahtar in YASAK_ANAHTARLAR:
                return True
            if isinstance(deger, str) and deger.endswith("expected.json"):
                return True
            if _sizinti(deger):
                return True
        return False
    if isinstance(kayit, list):
        return any(_sizinti(oge) for oge in kayit)
    return False
