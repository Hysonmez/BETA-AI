"""Derinlik tahmini, metrikleri ve değerlendirmesi. Model testte üretilir (ağırlıksız)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from src.degerlendir import main
from src.derinlik import DerinlikTahmini, derinlik_metrikleri, kirpma_dilimi


@pytest.fixture()
def kirmizi_model(tmp_path: Path) -> Path:
    """Derinlik = 4 x kırmızı kanal (0-1); kanal sırasını ve ölçeği sınamaya yarar."""
    agirlik = helper.make_tensor("w", TensorProto.FLOAT, [1, 3, 1, 1], [4.0, 0.0, 0.0])
    g = helper.make_graph(
        [helper.make_node("Conv", ["x", "w"], ["y"])], "test",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 224, 224])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 224, 224])], [agirlik])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 11)])
    m.ir_version = 7
    yol = tmp_path / "m.onnx"
    onnx.save(m, str(yol))
    return yol


def test_metrikler_elle_hesap() -> None:
    gercek = np.array([[2.0, 4.0, 0.0, 20.0]])  # son ikisi geçersiz
    tahmin = np.array([[3.0, 4.0, 9.0, 9.0]])
    m = derinlik_metrikleri(tahmin, gercek)
    assert m is not None
    assert m["rmse_m"] == pytest.approx(np.sqrt(0.5))
    assert m["mae_m"] == pytest.approx(0.5)
    assert m["abs_rel"] == pytest.approx(0.25)
    assert m["delta1"] == pytest.approx(0.5)  # 3/2 = 1.5 > 1.25
    assert m["delta2"] == pytest.approx(1.0)  # 1.5 < 1.5625
    assert derinlik_metrikleri(tahmin, np.zeros_like(gercek)) is None


def test_tahmin_kanal_sirasi_ve_boyut(kirmizi_model: Path) -> None:
    bgr = np.zeros((480, 640, 3), np.uint8)
    bgr[..., 2] = 255  # kırmızı
    d = DerinlikTahmini(kirmizi_model, cpu_zorla=True).tahmin(bgr)
    assert d.shape == (480, 640) and d.dtype == np.float32
    assert np.allclose(d, 4.0, atol=1e-4)


def test_genis_goruntu_ortadan_kirpilir(kirmizi_model: Path) -> None:
    assert kirpma_dilimi(480, 640) == (slice(0, 480), slice(0, 640))
    assert kirpma_dilimi(480, 848) == (slice(0, 480), slice(104, 744))
    d = DerinlikTahmini(kirmizi_model, cpu_zorla=True).tahmin(np.full((480, 848, 3), 255, np.uint8))
    assert (d[:, :104] == 0).all() and np.allclose(d[:, 104:744], 4.0, atol=1e-4)


def test_teslim_modeli_yuklenir() -> None:
    """Repodaki model: 224x224 giriş, pozitif ve makul metre çıkışı."""
    m = DerinlikTahmini(cpu_zorla=True)
    assert m.boyut == (224, 224)
    d = m.tahmin(np.full((480, 640, 3), 128, np.uint8))
    assert np.isfinite(d).all() and 0.1 < float(np.median(d)) < 15.0


def test_uctan_uca(kirmizi_model: Path, tmp_path: Path) -> None:
    for k in ("girdi", "hedef"):
        (tmp_path / "set" / k).mkdir(parents=True)
    bgr = np.zeros((120, 160, 3), np.uint8)
    bgr[..., 2] = 255
    hedef = np.full((120, 160), 3500, np.uint16)
    hedef[:20] = 0
    cv2.imwrite(str(tmp_path / "set/girdi/a.png"), bgr)
    cv2.imwrite(str(tmp_path / "set/hedef/a.png"), hedef)
    assert main(["--model", str(kirmizi_model), "--test-seti", str(tmp_path / "set"),
                 "--cikti", str(tmp_path / "c"), "--cpu"]) == 0
    s = json.loads((tmp_path / "c/sonuc.json").read_text(encoding="utf-8"))
    assert s["metrik_degeri"] == pytest.approx(0.5 / 3.5, abs=1e-3)
    assert s["ek_metrikler"]["delta1"] == 1.0
    assert (tmp_path / "c/ornekler/a.jpg").is_file()


def test_tidl_acilamazsa_cpuya_duser(kirmizi_model: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import onnxruntime as ort

    from src import derinlik

    gercek = ort.InferenceSession

    def sahte_oturum(*a, providers=None, **k):
        if providers and providers[0] == derinlik.TIDL:
            raise RuntimeError("TIDL yok")
        return gercek(*a, providers=providers, **k)

    (tmp_path / "art").mkdir()
    (tmp_path / "art" / "x.bin").write_bytes(b"0")
    monkeypatch.setattr(derinlik.ort, "get_available_providers", lambda: [derinlik.TIDL, derinlik.CPU])
    monkeypatch.setattr(derinlik.ort, "InferenceSession", sahte_oturum)
    m = DerinlikTahmini(kirmizi_model, tmp_path / "art")
    assert m.saglayici == derinlik.CPU
