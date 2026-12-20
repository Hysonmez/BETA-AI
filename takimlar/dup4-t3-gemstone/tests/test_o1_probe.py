"""O1 iz denetimi. Kart yokken başarı yazılmaz.

    py -3 tests/test_o1_probe.py
"""

import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "edge"))

from o1_probe import incele


def _tam_kok(klasor):
    klasor = Path(klasor)
    (klasor / "opt").mkdir()
    (klasor / "opt" / "t3-edgeai-env").write_text("SDK: 11_00_00\n", encoding="utf-8")
    (klasor / "boot").mkdir()
    (klasor / "boot" / "uEnv.txt").write_text(
        "overlays=k3-am67a-t3-gem-o1-edgeai-apps.dtbo\n",
        encoding="utf-8",
    )
    (klasor / "etc").mkdir()
    (klasor / "etc" / "os-release").write_text(
        'NAME="Ubuntu"\nVERSION_ID="22.04"\n',
        encoding="utf-8",
    )


def test_bu_makine_kart_degildir():
    sonuc = incele()
    assert sonuc["o1_uzerinde"] is False
    assert sonuc["tidl_dogrulandi"] is False
    assert sonuc["metrik"] is None
    assert "tidl_saglayici_calistirilmadi" in sonuc["eksikler"]
    assert "v13_onnx_yok" not in sonuc["eksikler"]
    assert "fps" not in sonuc


def test_dosya_izi_kart_sayilmaz():
    import tempfile

    with tempfile.TemporaryDirectory() as klasor:
        _tam_kok(klasor)
        sonuc = incele(klasor)
    assert sonuc["canli_kok"] is False
    assert sonuc["o1_uzerinde"] is False
    assert sonuc["tidl_dogrulandi"] is False
    assert sonuc["metrik"] is None
    assert sonuc["izler"]["env_dosyasi"] is True
    assert sonuc["izler"]["edgeai_overlay"] is True
    assert sonuc["izler"]["ubuntu_22_04"] is True
    assert sonuc["izler"]["sdk_11_izi"] is True
    assert sonuc["izler"]["makine_aarch64"] is False


def test_eksik_overlay_gorunur():
    import tempfile

    with tempfile.TemporaryDirectory() as klasor:
        _tam_kok(klasor)
        (Path(klasor) / "boot" / "uEnv.txt").write_text("overlays=\n", encoding="utf-8")
        sonuc = incele(klasor)
    assert sonuc["izler"]["edgeai_overlay"] is False
    assert "edgeai_overlay" in sonuc["eksikler"]
    assert sonuc["o1_uzerinde"] is False


def main():
    test_bu_makine_kart_degildir()
    test_dosya_izi_kart_sayilmaz()
    test_eksik_overlay_gorunur()
    print("o1 denetim testleri gecti")


if __name__ == "__main__":
    main()
