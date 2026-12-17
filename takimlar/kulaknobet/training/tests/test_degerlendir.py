"""End-to-end tests of src/degerlendir.py without the board.

* fallback path: no onnxruntime / no model -> still a schema-valid sonuc.json
* full path with a fake inference object (onnxruntime not needed)
* full path with a real ONNX model on CPU (only where onnx + onnxruntime + torch exist, i.e. WSL)
Schema is validated with the jury's own olcum/calistir.py:sonucu_dogrula when available.
"""
import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

import sentetik_veri

TAKIM = Path(__file__).resolve().parents[2]


def _upstream_dogrulayici():
    for kok in (TAKIM.parents[1], TAKIM.parents[1] / "_upstream_ref"):
        yol = kok / "olcum" / "calistir.py"
        if yol.is_file():
            spec = importlib.util.spec_from_file_location("calistir_ref", yol)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.sonucu_dogrula
    return None


def _dogrula(cikti: Path) -> dict:
    veri = json.loads((cikti / "sonuc.json").read_text(encoding="utf-8"))
    assert isinstance(veri["metrik_adi"], str) and veri["metrik_adi"].strip()
    assert isinstance(veri["metrik_degeri"], (int, float)) and math.isfinite(veri["metrik_degeri"])
    for k, v in veri.get("ek_metrikler", {}).items():
        assert isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v), k
    dogrula = _upstream_dogrulayici()
    if dogrula:
        dogrula(cikti / "sonuc.json")   # raises TakimHatasi if invalid
    return veri


def _calistir(monkeypatch, argv):
    import degerlendir
    importlib.reload(degerlendir)
    monkeypatch.setattr(sys, "argv", ["degerlendir.py", *argv])
    assert degerlendir.main() == 0
    return degerlendir


@pytest.fixture()
def ortam(tmp_path):
    test_seti = tmp_path / "test-seti"
    sentetik_veri.test_seti_yaz(test_seti, n_pencere=8, n_surekli=1)
    takim = tmp_path / "takim"
    (takim / "model").mkdir(parents=True)
    return test_seti, takim, tmp_path / "cikti"


def test_model_yokken_gecerli_sonuc(monkeypatch, ortam):
    test_seti, takim, cikti = ortam
    _calistir(monkeypatch, ["--test-seti", str(test_seti), "--cikti", str(cikti), "--takim", str(takim)])
    veri = _dogrula(cikti)
    assert veri["metrik_degeri"] == 0.0 and veri["metrik_adi"] == "f1_drone_0p96s_pencere"


def test_bos_test_seti_gecerli_sonuc(monkeypatch, tmp_path):
    cikti = tmp_path / "c"
    _calistir(monkeypatch, ["--test-seti", str(tmp_path / "yok"), "--cikti", str(cikti), "--takim", str(tmp_path)])
    _dogrula(cikti)


class SahteCikarici:
    """Energy-in-harmonic-band 'model': stands in for an ONNX session."""
    tidl_aktif = 0
    saglayici = "CPUExecutionProvider"

    meta = {"model_kimligi": "kn-test-1"}

    def __init__(self, *a, **k):
        class _S:
            def get_providers(self):
                return ["CPUExecutionProvider"]
        self.sess = _S()

    def __call__(self, g):
        g = np.asarray(g).reshape(96, 64)
        tonal = float(np.mean(np.max(g, axis=0) - np.median(g, axis=0)))
        return np.array([0.0, 4.0 * (tonal - 6.0)], dtype=np.float32)

    def kapat(self):
        pass


def test_tam_akis_sahte_model(monkeypatch, ortam):
    test_seti, takim, cikti = ortam
    (takim / "model" / "model.onnx").write_bytes(b"sahte")
    import cikarim
    monkeypatch.setattr(cikarim, "Cikarici", SahteCikarici)
    _calistir(monkeypatch, ["--test-seti", str(test_seti), "--cikti", str(cikti), "--takim", str(takim)])
    veri = _dogrula(cikti)
    assert veri["ornek_sayisi"] == 16
    assert veri["gecikme_ort_ms"] > 0 and veri["fps"] > 0
    assert (cikti / "tahminler.csv").is_file() and (cikti / "karisiklik.json").is_file()
    assert veri["ek_metrikler"]["tidl_aktif"] == 0
    assert veri["ek_metrikler"]["yapilandirma_uyumu"] == 0      # src/ still holds the GECICI placeholders


def test_kimlik_uyumu(monkeypatch, ortam):
    test_seti, takim, cikti = ortam
    (takim / "model" / "model.onnx").write_bytes(b"sahte")
    import cikarim
    monkeypatch.setattr(cikarim, "Cikarici", SahteCikarici)
    norm, esik = takim / "n.json", takim / "e.json"
    norm.write_text(json.dumps({"model_kimligi": "kn-test-1", "ortalama": [0.0] * 64, "std": [1.0] * 64}))
    esik.write_text(json.dumps({"model_kimligi": "kn-test-1", "esik": 0.5, "t_on": 0.5, "t_off": 0.3}))
    argv = ["--test-seti", str(test_seti), "--takim", str(takim), "--norm", str(norm), "--esik", str(esik)]
    _calistir(monkeypatch, argv + ["--cikti", str(cikti / "a")])
    assert _dogrula(cikti / "a")["ek_metrikler"]["yapilandirma_uyumu"] == 1
    esik.write_text(json.dumps({"model_kimligi": "kn-BASKA", "esik": 0.5, "t_on": 0.5, "t_off": 0.3}))
    _calistir(monkeypatch, argv + ["--cikti", str(cikti / "b")])
    assert _dogrula(cikti / "b")["ek_metrikler"]["yapilandirma_uyumu"] == 0


def test_deterministik_iki_calisma(monkeypatch, ortam):
    test_seti, takim, cikti = ortam
    (takim / "model" / "model.onnx").write_bytes(b"sahte")
    import cikarim
    monkeypatch.setattr(cikarim, "Cikarici", SahteCikarici)
    sonuclar = []
    for i in range(2):
        c = cikti.parent / f"c{i}"
        _calistir(monkeypatch, ["--test-seti", str(test_seti), "--cikti", str(c), "--takim", str(takim)])
        sonuclar.append((c / "tahminler.csv").read_text())
    assert sonuclar[0] == sonuclar[1]


def test_gercek_onnx_cpu(monkeypatch, ortam):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    torch = pytest.importorskip("torch")
    from model import KulakNobetCNN, onnx_aktar
    test_seti, takim, cikti = ortam
    torch.manual_seed(0)
    onnx_aktar(KulakNobetCNN().eval(), takim / "model" / "model.onnx", sadelestir=False)
    _calistir(monkeypatch, ["--test-seti", str(test_seti), "--cikti", str(cikti), "--takim", str(takim)])
    veri = _dogrula(cikti)
    assert veri["ornek_sayisi"] == 16 and veri["ek_metrikler"]["model_gecikme_ort_ms"] > 0


def test_kaynak_metrikleri(monkeypatch, ortam):
    """kaynaklar.csv -> per-source numeric ek_metrikler; schema stays valid; headline = pooled."""
    test_seti, takim, cikti = ortam
    (takim / "model" / "model.onnx").write_bytes(b"sahte")
    dosyalar = sorted(p.relative_to(test_seti).as_posix() for p in (test_seti / "ornekler").rglob("*.wav"))
    satir = ["dosya,sinif,kaynak,lisans,grup,kaynak_dosya,baslangic_ornek"]
    for i, d in enumerate(dosyalar):
        satir.append(f"{d},{d.split('/')[1]},{'itu_aris' if i % 2 else 'dji_flip'},CC BY 4.0,g,x.wav,0")
    (test_seti / "kaynaklar.csv").write_text("\n".join(satir) + "\n")
    import cikarim
    monkeypatch.setattr(cikarim, "Cikarici", SahteCikarici)
    _calistir(monkeypatch, ["--test-seti", str(test_seti), "--cikti", str(cikti), "--takim", str(takim)])
    ek = _dogrula(cikti)["ek_metrikler"]
    assert ek["pencere_itu_aris"] + ek["pencere_dji_flip"] == 16
    for k in ("itu_aris", "dji_flip"):
        assert 0.0 <= ek[f"f1_{k}"] <= 1.0 and 0.0 <= ek[f"yanlis_pozitif_orani_{k}"] <= 1.0
