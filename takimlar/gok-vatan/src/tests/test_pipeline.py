import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from plakaoku import PlatePipeline
from plakaoku.dataset import loadSamples, pixelBoxes
from plakaoku.metrics import evaluate
from plakaoku.ocr import PlateReader, cropPlate, decodePlateProbs, ocrBlob, plateRect, softmax
from plakaoku.runtime import compiled, modelInfo, openSession

root = Path(__file__).resolve().parents[2]
models, testSet = root / "model", root / "test-seti"


@pytest.fixture(scope="module")
def pipeline():
    found = PlatePipeline(models, "cpu")
    yield found
    found.close()


def testModelFoldersCarryCompiledArtifactsAndMetadata():
    for name in ("tespit", "okuma"):
        assert compiled(models / name)
        assert modelInfo(models / name)["uint8"] is True
    assert modelInfo(models / "tespit")["size"] == [288, 512]
    assert modelInfo(models / "okuma")["size"] == [64, 128] and modelInfo(models / "okuma")["output"] == "logits"


def testSessionFallsBackToCpuWhenTidlIsMissing():
    retries = []
    session, backend = openSession(models / "okuma", "auto", sleep=retries.append)
    assert backend == "cpu" and retries == []
    with pytest.raises(RuntimeError):
        openSession(models / "okuma", "tidl", attempts=2, sleep=retries.append)
    assert retries == [3.0]


def testSessionThatSilentlyLostTheAcceleratorIsNotReportedAsAccelerated(monkeypatch):
    import onnxruntime as ort
    real, opened = ort.InferenceSession, []

    class Quiet:
        def __init__(self, path, *args, providers=None, **kw):
            opened.append(list(providers))
            self.inner = real(path, providers=["CPUExecutionProvider"])

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def __getattr__(self, name):
            return getattr(self.inner, name)

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["TIDLExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(ort, "InferenceSession", Quiet)
    waits = []
    session, backend = openSession(models / "okuma", "auto", attempts=3, sleep=waits.append)
    assert backend == "cpu" and waits == [3.0, 3.0]
    assert opened[:3] == [["TIDLExecutionProvider", "CPUExecutionProvider"]] * 3 and opened[3] == ["CPUExecutionProvider"]
    with pytest.raises(RuntimeError, match="açılamadı"):
        openSession(models / "okuma", "tidl", attempts=1, sleep=waits.append)


def testOcrHelpers():
    blob = ocrBlob(np.zeros((30, 120, 3), np.uint8), 64, 128)
    assert blob.shape == (1, 3, 64, 128) and blob.dtype == np.uint8
    probs = softmax(np.array([[[0.0, 5.0, 0.0], [5.0, 0.0, 0.0], [0.0, 0.0, 5.0]]], np.float32))
    assert decodePlateProbs(probs, "AB_", "_")[0] == "BA"
    assert plateRect([100, 100, 200, 120], 0.10, 1280, 720) == (90, 98, 210, 122)
    assert plateRect([100, 100, 103, 120], 0.10, 1280, 720) is None
    assert cropPlate(np.zeros((720, 1280, 3), np.uint8), [100, 100, 200, 120], 0.10).shape == (24, 120, 3)


def testReaderReadsARenderedPlate():
    from plaka import renderPlate
    reader = PlateReader(models / "okuma", "cpu")
    raw, plate, conf = reader.read(renderPlate("34ABC123", 1.0))
    assert (raw, plate) == ("34ABC123", "34ABC123") and conf > 0.9


def testTestSetIsWellFormed():
    samples = loadSamples(testSet)
    assert 100 <= len(samples) <= 500
    assert (testSet / "siniflar.txt").read_text(encoding="utf-8").split() == ["plaka"]
    assert sum(len(s["texts"]) for s in samples) > len(samples) / 2
    assert any(not s["texts"] for s in samples)
    for sample in samples:
        assert all(0.0 <= v <= 1.0 for row in sample["norm"] for v in row)
        assert all(text.isalnum() and text.isupper() for text in sample["texts"])


def testPipelineFindsAndReadsPlatesOnTheTestSet(pipeline):
    samples = loadSamples(testSet, 40)
    predictions = []
    for sample in samples:
        frame = cv2.imread(str(sample["path"]))
        sample["boxes"] = pixelBoxes(sample["norm"], frame.shape[1], frame.shape[0])
        predictions.append(pipeline.process(frame)[0])
    report, _ = evaluate(samples, predictions)
    assert report["tespit_geri_cagirma"] > 0.8 and report["uctan_uca_f1"] > 0.6


def testPrescaledFramesAreSplitIntoPlanesWithoutChangingThePixels(pipeline):
    frame = cv2.imread(str(testSet / "goruntuler" / "sentetik_002.jpg"))
    rgb = cv2.cvtColor(cv2.resize(frame, (512, 288)), cv2.COLOR_BGR2RGB)
    boxes = pipeline.detector.inferPrescaled(rgb, frame.shape[1], frame.shape[0])
    assert np.array_equal(pipeline.detector.planes[0], rgb.transpose(2, 0, 1))
    assert boxes and all(0 <= b[0] < b[2] <= frame.shape[1] and 0 <= b[1] < b[3] <= frame.shape[0] for b in boxes)
    square = pipeline.detector.inferPrescaled(cv2.resize(rgb, (288, 288)), 720, 720)
    assert isinstance(square, list)


def testEvaluationScriptWritesAValidResultFile(tmp_path):
    done = subprocess.run([sys.executable, str(root / "src" / "degerlendir.py"), "--test-seti", str(testSet), "--cikti", str(tmp_path), "--motor", "cpu", "--sinir", "12"],
                          capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    result = json.loads((tmp_path / "sonuc.json").read_text(encoding="utf-8"))
    assert isinstance(result["metrik_adi"], str) and 0.0 <= result["metrik_degeri"] <= 1.0
    assert result["ornek_sayisi"] == 12 and result["fps"] > 0 and result["gecikme_p95_ms"] >= result["gecikme_ort_ms"] * 0.5
    assert all(isinstance(v, (int, float)) for v in result["ek_metrikler"].values())
    assert result["ek_metrikler"]["hizlandirici_c7x"] == 0.0
    assert (tmp_path / "tahminler.json").exists() and (tmp_path / "hatalar.json").exists()
