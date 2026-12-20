"""Çalışan makineyi ve V20 CPU modelini adlandırır. O1 başarısı yazmaz."""

import platform
import socket
from pathlib import Path

KOK = Path(__file__).resolve().parents[2]
MODEL_ADAY = (
    KOK / "gelistirme" / "v20" / "v20_cpu" / "v20_best.onnx",
    KOK / "model" / "v20_best.onnx",
)


def model_yolu():
    for yol in MODEL_ADAY:
        if yol.is_file():
            return yol
    return MODEL_ADAY[0]


def _kart_adi():
    yol = Path("/proc/device-tree/model")
    if not yol.is_file():
        return ""
    return yol.read_text(encoding="utf-8", errors="ignore").replace("\x00", "").strip()


def kimlik():
    sistem = platform.system()
    makine = platform.machine()
    islemci = platform.processor() or makine
    kart = _kart_adi()
    ortam_izi = sistem == "Linux" and makine in ("aarch64", "arm64") and Path("/opt/t3-edgeai-env").is_file()
    prova = not ortam_izi
    parca = ["Model: V20 CPU ONNX.", "Donanım: {0} {1}.".format(sistem, makine)]
    if kart:
        parca.append("Kart: {0}.".format(kart))
    if ortam_izi:
        parca.append("O1 ortam izi var. Sentetik senaryo fiziksel kamera testi değildir.")
    else:
        parca.append("Prova kaydı. O1 üzerinde çalıştırılmadı.")
    model = model_yolu()
    return {
        "model": "V20 CPU ONNX",
        "model_dosya": str(model.relative_to(KOK)).replace("\\", "/") if model.is_file() else "gelistirme/v20/v20_cpu/v20_best.onnx",
        "model_var": model.is_file(),
        "sistem": sistem,
        "makine": makine,
        "islemci": islemci,
        "hostname": socket.gethostname(),
        "kart": kart,
        "o1_ortam_izi": ortam_izi,
        "o1_basari": False,
        "prova": prova,
        "sentetik": True,
        "fiziksel_kamera_testi": False,
        "ekran": " ".join(parca),
    }
