"""ONNX Runtime varlığı ve sağlayıcı adı. Liste, hızlandırma kanıtı değildir."""

from .init import ErisimHatasi


SAGLAYICI = "TIDLExecutionProvider"
NOT_TESTED = "NOT_TESTED"


def ortam_durumu(saglayici_oku=None):
    if saglayici_oku is None:
        saglayici_oku = _oku
    try:
        paket = saglayici_oku()
    except ErisimHatasi as exc:
        if exc.kod == "onnxruntime_yok":
            return _bos()
        raise
    saglayicilar = paket.get("saglayicilar")
    if not isinstance(saglayicilar, list):
        raise ErisimHatasi("saglayici_okunamadi")
    return {
        "onnxruntime": "VAR",
        "surum": paket.get("surum"),
        "saglayicilar": saglayicilar,
        "tidl_listelendi": SAGLAYICI in saglayicilar,
        "hizlandirma": NOT_TESTED,
    }


def _bos():
    return {
        "onnxruntime": "YOK",
        "surum": None,
        "saglayicilar": None,
        "tidl_listelendi": False,
        "hizlandirma": NOT_TESTED,
    }


def _oku():
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ErisimHatasi("onnxruntime_yok") from exc
    try:
        saglayicilar = list(ort.get_available_providers())
    except (OSError, RuntimeError, TypeError, AttributeError) as exc:
        raise ErisimHatasi("saglayici_okunamadi") from exc
    return {"surum": getattr(ort, "__version__", None), "saglayicilar": saglayicilar}
