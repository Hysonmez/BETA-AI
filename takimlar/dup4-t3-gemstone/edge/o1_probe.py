"""O1 ortam izi. Kart yokken donanım başarısı yazmaz. Metrik üretmez."""

import platform
from pathlib import Path


OVERLAY = "k3-am67a-t3-gem-o1-edgeai-apps.dtbo"
ENV_YOLU = "opt/t3-edgeai-env"
UENV_YOLU = "boot/uEnv.txt"
SDK_IZI = "11_00_00"
BEKLENEN_MAKINE = "aarch64"


def incele(kok=None):
    """kok verilirse bu bir dosya denetidir, kart doğrulaması değildir."""
    canli = kok is None and platform.system() == "Linux"
    kok = Path("/") if kok is None else Path(kok)
    env = kok / ENV_YOLU
    uenv = kok / UENV_YOLU
    surum = _ubuntu_22(kok)
    overlay = _overlay_var(uenv)
    sdk = _sdk_izi(env)
    makine = platform.machine() if canli else "denetim"
    izler = {
        "env_dosyasi": env.is_file(),
        "edgeai_overlay": overlay,
        "ubuntu_22_04": surum,
        "sdk_11_izi": sdk,
        "makine_aarch64": canli and makine.lower() == BEKLENEN_MAKINE,
    }
    eksikler = [ad for ad, var in izler.items() if not var]
    if not _onnx_var():
        eksikler.append("v13_onnx_yok")
    eksikler.append("tidl_saglayici_calistirilmadi")
    eksikler.append("kamera_kaydi_yok")
    o1 = canli and not any(ad in eksikler for ad in (
        "env_dosyasi",
        "edgeai_overlay",
        "ubuntu_22_04",
        "makine_aarch64",
    ))
    return {
        "o1_uzerinde": o1,
        "tidl_dogrulandi": False,
        "metrik": None,
        "izler": izler,
        "eksikler": eksikler,
        "canli_kok": canli,
    }


def _ubuntu_22(kok):
    dosya = kok / "etc" / "os-release"
    if not dosya.is_file():
        return False
    metin = dosya.read_text(encoding="utf-8", errors="replace")
    return "22.04" in metin and "ubuntu" in metin.lower()


def _overlay_var(uenv):
    if not uenv.is_file():
        return False
    for satir in uenv.read_text(encoding="utf-8", errors="replace").splitlines():
        parca = satir.strip()
        if parca.startswith("overlays=") and OVERLAY in parca:
            return True
    return False


def _sdk_izi(env):
    if not env.is_file():
        return False
    return SDK_IZI in env.read_text(encoding="utf-8", errors="replace")


def _onnx_var():
    kok = Path(__file__).resolve().parents[1]
    model = kok / "model"
    if not model.is_dir():
        return False
    return any(model.glob("*.onnx"))
