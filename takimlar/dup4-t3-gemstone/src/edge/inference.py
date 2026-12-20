"""Model kapısı ve çevrimdışı çıkarım reddi. Oturum çalıştırılmaz."""

from .init import ErisimHatasi, guvenli_yol


BEKLENEN = (320, 320)
NOT_TESTED = "NOT_TESTED"


def giris_beyani(ayar):
    girdi = ayar["input"]
    genislik = girdi.get("width")
    yukseklik = girdi.get("height")
    if _tam_sayi_degil(genislik) or _tam_sayi_degil(yukseklik):
        raise ErisimHatasi("giris_beyani_gecersiz")
    return {
        "genislik": genislik,
        "yukseklik": yukseklik,
        "beyan_320": (genislik, yukseklik) == BEKLENEN,
    }


def model_denetimi(ayar, oku=None):
    yol = ayar["model"].get("path")
    bos = {
        "durum": "MODEL_YOK",
        "girdiler": None,
        "ciktilar": None,
        "giris_320": None,
        "cikarim_yapildi": False,
        "neden": "model_yok",
    }
    if yol is None:
        return bos
    try:
        dosya = guvenli_yol(yol)
        var = dosya.is_file()
    except OSError as exc:
        raise ErisimHatasi("model_erisilemedi") from exc
    if not var:
        return bos
    if oku is None:
        oku = _meta_oku
    bilgi = oku(dosya)
    bilgi["cikarim_yapildi"] = False
    return bilgi


def cikarim_iste(model_yolu, kart_uzerinde):
    """Model dosyası yoksa hata verir. Varsa da çıkarım başlatmaz."""
    if model_yolu is None:
        raise ErisimHatasi("model_yok")
    try:
        var = guvenli_yol(model_yolu).is_file()
    except OSError as exc:
        raise ErisimHatasi("model_erisilemedi") from exc
    if not var:
        raise ErisimHatasi("model_yok")
    neden = "kart_yok" if not kart_uzerinde else "oturum_calistirilmadi"
    return {
        "durum": NOT_TESTED,
        "cikarim_yapildi": False,
        "cikti": None,
        "neden": neden,
    }


def _meta_oku(yol):
    try:
        import onnxruntime as ort
    except ImportError:
        return {
            "durum": NOT_TESTED,
            "girdiler": None,
            "ciktilar": None,
            "giris_320": None,
            "neden": "onnxruntime_yok",
        }
    try:
        oturum = ort.InferenceSession(str(yol), providers=["CPUExecutionProvider"])
        girdiler = [_uc(uc) for uc in oturum.get_inputs()]
        ciktilar = [_uc(uc) for uc in oturum.get_outputs()]
    except _model_hatalari():
        return {
            "durum": "ERISIM",
            "girdiler": None,
            "ciktilar": None,
            "giris_320": None,
            "neden": "model_acilmadi",
        }
    return {
        "durum": "OKUNDU",
        "girdiler": girdiler,
        "ciktilar": ciktilar,
        "giris_320": _giris_320(girdiler),
        "neden": None,
    }


def _model_hatalari():
    turler = [OSError, ValueError, RuntimeError]
    try:
        import onnxruntime.capi.onnxruntime_pybind11_state as durum
    except ImportError:
        return tuple(turler)
    for ad in (
        "Fail",
        "InvalidArgument",
        "InvalidGraph",
        "InvalidProtobuf",
        "NoModel",
        "NoSuchFile",
        "RuntimeException",
        "EPFail",
        "EngineError",
    ):
        sinif = getattr(durum, ad, None)
        if isinstance(sinif, type) and issubclass(sinif, Exception):
            turler.append(sinif)
    return tuple(turler)


def _uc(uc):
    return {"ad": uc.name, "sekil": list(uc.shape)}


def _giris_320(girdiler):
    if len(girdiler) != 1:
        return False
    sekil = girdiler[0]["sekil"]
    sayilar = [boyut for boyut in sekil if isinstance(boyut, int) and not isinstance(boyut, bool)]
    return 320 in sayilar and sayilar.count(320) >= 2


def _tam_sayi_degil(deger):
    return isinstance(deger, bool) or not isinstance(deger, int)
