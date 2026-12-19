import hashlib
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

root = Path(__file__).resolve().parents[2]
repo = root.parents[1]
textSuffixes = {".py", ".sh", ".md", ".txt", ".json", ".csv", ".yaml", ".yml", ".c"}


def trackedFiles():
    return [p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def testTextFilesUseUnixLineEndings():
    broken = [str(p.relative_to(root)) for p in trackedFiles() if (p.suffix in textSuffixes or p.name in ("LICENSE", "SHA256SUMS", ".gitattributes")) and b"\r\n" in p.read_bytes()]
    assert broken == []


def testModelChecksumsMatch():
    lines = (root / "model" / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    assert len(lines) >= 12
    for line in lines:
        value, name = line.split("  ", 1)
        assert hashlib.sha256((root / "model" / name).read_bytes()).hexdigest() == value, name


def testRequirementsArePinned():
    pinned = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*==[^\s;=]+$")
    lines = [l for l in (root / "requirements.txt").read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    assert lines and all(pinned.match(l) for l in lines)


def testNoFileIsTooLargeForGitHub():
    assert [p.name for p in trackedFiles() if p.stat().st_size > 50 * 1024 * 1024] == []


def testNoLocalPathsMailAddressesOrSecretsInTheTeamFolder():
    banned = re.compile(r"gh[pousr]_[A-Za-z0-9]{36}|hf_[A-Za-z0-9]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|[A-Z]:[\\/]+Users|/mnt/[a-z]/Users|/home/[a-z0-9]+/|[\w.+-]+@(gmail|hotmail|outlook|yahoo)\.", re.I)
    hits = [str(p.relative_to(root)) for p in trackedFiles() if p.suffix in textSuffixes and banned.search(p.read_text(encoding="utf-8", errors="replace"))]
    assert hits == []


def testBinaryFilesCarryNoLocalPaths():
    banned = re.compile(rb"[A-Za-z]:[\\/]+Users[\\/]|/mnt/[a-z]/Users/|/home/[a-z0-9]+/|/root/")
    hits = [str(p.relative_to(root)) for p in trackedFiles() if p.suffix in {".onnx", ".bin", ".jpg", ".png", ".gif", ".mp4", ".ttf"} and banned.search(p.read_bytes())]
    assert hits == []


def testShellScriptsParse():
    for name in ("degerlendir.sh", "kurulum.sh", "baslat.sh"):
        assert subprocess.run(["bash", "-n", str(root / name)], capture_output=True).returncode == 0


@pytest.mark.skipif(not (repo / "olcum" / "kontrol.py").exists(), reason="referans depo yok")
def testTemplateCheckPassesWithoutErrorsOrWarnings():
    sys.path.insert(0, str(repo / "olcum"))
    kontrol = load("kontrol", repo / "olcum" / "kontrol.py")
    found = kontrol.takimi_denetle(root)
    assert [(b.seviye, b.dosya, b.mesaj) for b in found.bulgular] == []


@pytest.mark.skipif(not (repo / "olcum" / "calistir.py").exists(), reason="referans depo yok")
def testResultFileSatisfiesTheJuryValidator(tmp_path):
    sys.path.insert(0, str(repo / "olcum"))
    calistir = load("calistir", repo / "olcum" / "calistir.py")
    done = subprocess.run([sys.executable, str(root / "src" / "degerlendir.py"), "--cikti", str(tmp_path), "--motor", "cpu", "--sinir", "6"], capture_output=True)
    assert done.returncode == 0
    checked = calistir.sonucu_dogrula(tmp_path / "sonuc.json")
    assert set(checked) >= {"metrik_adi", "metrik_degeri", "fps", "gecikme_ort_ms", "gecikme_p95_ms", "ornek_sayisi", "ek_metrikler"}


def testTestSetGeneratorIsDeterministic():
    import cv2
    import numpy as np
    import uret
    rng = np.random.default_rng(20261220)
    plates, signs, bare = uret.plan(rng, 240, 32)[0]
    scene, rows, effects = uret.composeScene(rng, plates, signs, bare)
    encoded = cv2.imencode(".jpg", scene, [cv2.IMWRITE_JPEG_QUALITY, effects["jpeg_kalite"]])[1].tobytes()
    assert encoded == (root / "test-seti" / "goruntuler" / "sentetik_001.jpg").read_bytes()
    assert [r["plaka"] for r in rows] == (root / "test-seti" / "metinler" / "sentetik_001.txt").read_text(encoding="utf-8").split()
