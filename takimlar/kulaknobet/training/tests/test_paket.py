"""Artifacts extraction and the combined upload gate (compile + host emulation, same ONNX)."""
import json
import sys
import tarfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cikarim import artifacts_ac  # noqa: E402
from derle import kapi_dogrula, sha256  # noqa: E402


def _tar(yol: Path, dosyalar: dict) -> Path:
    kaynak = yol.parent / (yol.stem + "_src") / "tidl_artifacts"
    kaynak.mkdir(parents=True)
    for ad, icerik in dosyalar.items():
        (kaynak / ad).write_text(icerik)
    with tarfile.open(yol, "w:gz") as t:
        t.add(kaynak, arcname="tidl_artifacts")
    return yol


def test_artifacts_yeniden_acilir(tmp_path):
    a = _tar(tmp_path / "a.tar.gz", {"eski_tidl_net.bin": "1", "ortak.txt": "a"})
    b = _tar(tmp_path / "b.tar.gz", {"yeni_tidl_net.bin": "2", "ortak.txt": "b"})
    hedef = tmp_path / "model" / "_tidl_artifacts"
    kok = artifacts_ac(a, hedef)
    assert (kok / "eski_tidl_net.bin").exists()
    kok = artifacts_ac(b, hedef)
    assert not (kok / "eski_tidl_net.bin").exists(), "stale file from the previous tarball survived"
    assert (kok / "ortak.txt").read_text() == "b"


def test_artifacts_yabanci_klasore_acmaz(tmp_path):
    a = _tar(tmp_path / "a.tar.gz", {"x_tidl_net.bin": "1"})
    hedef = tmp_path / "baska"
    hedef.mkdir()
    (hedef / "kullanici_dosyasi.txt").write_text("silme")
    with pytest.raises(ValueError):
        artifacts_ac(a, hedef)
    assert (hedef / "kullanici_dosyasi.txt").exists()


@pytest.fixture
def kapi(tmp_path):
    onnx = tmp_path / "m_model.onnx"
    onnx.write_bytes(b"graph")
    ozet = tmp_path / "m_derleme_ozet.json"
    ozet.write_text(json.dumps({"onnx": str(onnx), "onnx_sha256": sha256(onnx), "kapi_gecti": True}))
    kars = tmp_path / "karsilastirma.json"

    def yaz(gecti=True, sha=None):
        kars.write_text(json.dumps({"onnx_sha256": sha or sha256(onnx), "kapi": {"gecti": gecti},
                                    "f1_bosluk_puan": 0.5, "logit_kosinus": 0.999}))
        return kars
    return ozet, yaz


def test_kapi_gecer(kapi):
    ozet, yaz = kapi
    assert kapi_dogrula(ozet, yaz())["kapi_gecti"]


@pytest.mark.parametrize("durum", ["karsilastirma_yok", "emulasyon_kaldi", "baska_onnx", "derleme_kaldi"])
def test_kapi_reddeder(kapi, durum):
    ozet, yaz = kapi
    k = yaz()
    if durum == "karsilastirma_yok":
        k = None
    elif durum == "emulasyon_kaldi":
        yaz(gecti=False)
    elif durum == "baska_onnx":
        yaz(sha="0" * 64)
    else:
        d = json.loads(ozet.read_text())
        d["kapi_gecti"] = False
        ozet.write_text(json.dumps(d))
    with pytest.raises(SystemExit):
        kapi_dogrula(ozet, k)


def _kurulum_ortami(tmp_path, kimlik_esik="kn-1"):
    from derle import sha256 as s256
    art = tmp_path / "art"
    (art / "tempDir").mkdir(parents=True)
    (art / "subgraph_0_tidl_net.bin").write_bytes(b"net")
    (art / "subgraph_0_tidl_io_1.bin").write_bytes(b"io")
    (art / "allowedNode.txt").write_text("1\n")
    (art / "tempDir" / "debug.bin").write_bytes(b"x" * 100)
    onnx = tmp_path / "c_model.onnx"
    onnx.write_bytes(b"graph")
    ozet = tmp_path / "c_derleme_ozet.json"
    ozet.write_text(json.dumps({"onnx": str(onnx), "onnx_sha256": s256(onnx), "kapi_gecti": True,
                                "model_kimligi": "kn-1", "artifacts": str(art), "alt_grafik": 1,
                                "aktarilan_dugum": 23, "toplam_dugum": 23}))
    kars = tmp_path / "k.json"
    kars.write_text(json.dumps({"onnx_sha256": s256(onnx), "kapi": {"gecti": True}, "split": "test", "pencere": 501,
                                "f1_fp32": 0.95, "f1_int8": 0.945, "f1_bosluk_puan": 0.5, "logit_kosinus": 0.999}))
    egitim = tmp_path / "run"
    egitim.mkdir()
    (egitim / "normalizasyon.json").write_text(json.dumps({"model_kimligi": "kn-1", "ortalama": [0] * 64, "std": [1] * 64}))
    (egitim / "esik.json").write_text(json.dumps({"model_kimligi": kimlik_esik, "esik": 0.5}))
    takim = tmp_path / "takim"
    (takim / "src").mkdir(parents=True)
    return egitim, ozet, kars, takim


def test_model_kur(tmp_path):
    from model_kur import kur
    egitim, ozet, kars, takim = _kurulum_ortami(tmp_path)
    assert kur(egitim, ozet, kars, takim) == "kn-1"
    m = takim / "model"
    assert (m / "model.onnx").read_bytes() == b"graph"
    assert (m / "tidl_artifacts" / "subgraph_0_tidl_net.bin").exists()
    assert not (m / "tidl_artifacts" / "tempDir").exists()
    assert "tidl_artifacts/subgraph_0_tidl_net.bin" in (m / "SHA256SUMS").read_text()
    assert json.loads((takim / "src" / "esik.json").read_text())["model_kimligi"] == "kn-1"


def test_model_kur_kimlik_uyusmazligi(tmp_path):
    from model_kur import kur
    egitim, ozet, kars, takim = _kurulum_ortami(tmp_path, kimlik_esik="kn-BASKA")
    with pytest.raises(SystemExit):
        kur(egitim, ozet, kars, takim)
    assert not (takim / "model" / "model.onnx").exists()
