"""Son yerel commit'i temiz dizinde, kart ve ham CSV olmadan yeniden dene."""

import csv
from hashlib import sha256
from io import BytesIO
import json
from math import isclose
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile


def tekrar():
    kok = Path(__file__).resolve().parents[2]
    takim = Path("takimlar/team1010")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=kok, text=True).strip()
    arsiv = subprocess.check_output(
        ["git", "archive", "--format=zip", commit, "--", takim.as_posix(),
         "olcum/kontrol.py", "olcum/calistir.py", "sablon/README.md", "sablon/LICENSE"], cwd=kok)
    gecici = Path(tempfile.gettempdir()) / "opencode" / "team1010-kayip-pencere"
    gecici.mkdir(parents=True, exist_ok=True)
    alan = Path(tempfile.mkdtemp(dir=gecici, prefix="temiz-"))
    temiz = alan / "repo"
    with ZipFile(BytesIO(arsiv)) as z:
        z.extractall(temiz)
    proje = temiz / takim
    cikti = alan / "cikti"
    print("Yerel paket:", commit, alan, flush=True)

    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
               PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_INDEX="1",
               TAKIM_DIZINI=proje.as_posix(), TEST_SETI=(proje / "test-seti").as_posix(),
               CIKTI_DIZINI=cikti.as_posix())
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)

    def calistir(*komut):
        subprocess.run(komut, check=True, cwd=temiz, env=env)

    sanal = alan / "ortam"
    calistir(sys.executable, "-I", "-m", "venv", sanal)
    binler = sanal / ("Scripts" if os.name == "nt" else "bin")
    python = binler / ("python.exe" if os.name == "nt" else "python3")
    if os.name == "nt":
        # Windows venv python3 adı üretmeyebilir. Sadece yeni, geçici ortama ekle.
        if not (binler / "python3.exe").exists():
            shutil.copyfile(python, binler / "python3.exe")
        git_bin = Path(shutil.which("git")).resolve().parents[1] / "bin"
        env["PATH"] = str(git_bin) + os.pathsep + env["PATH"]
    env["PATH"] = str(binler) + os.pathsep + env["PATH"]
    calistir(python, "-m", "pip", "install", "--no-index", "--no-deps", "-r", proje / "requirements.txt")
    calistir(python, "olcum/kontrol.py", "--takim", "team1010")

    # Karttaki ağ ad alanını taklit ettiğimizi iddia etmiyoruz. Burada Python
    # süreçlerinde ağ soketi oluşturmayı engelle ve iki sürecin kaydını doğrula.
    (alan / "sitecustomize.py").write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "def denetle(olay, arg):\n"
        "    if olay in ('socket.__new__','socket.connect','socket.getaddrinfo'):\n"
        "        raise RuntimeError('Ag erisimi kapali')\n"
        "sys.addaudithook(denetle)\n"
        "with Path(__file__).with_name('denetim.txt').open('a', encoding='utf8') as f:\n"
        "    print(sys.prefix, file=f)\n", encoding="utf-8")
    env["PYTHONPATH"] = str(alan)
    bash = shutil.which("bash", path=env["PATH"])
    if not bash:
        raise RuntimeError("Bash bulunamadı. Windows için Git Bash gereklidir.")
    calistir(bash, (takim / "degerlendir.sh").as_posix())
    surecler = (alan / "denetim.txt").read_text(encoding="utf-8").splitlines()
    if len(surecler) != 2 or any(Path(ad).resolve() != sanal.resolve() for ad in surecler):
        raise RuntimeError("İki jüri sürecinin de temiz ortamda çalıştığı doğrulanamadı.")
    calistir(python, "-m", "unittest", "discover", "-s", takim, "-p", "test_kart.py")
    calistir(python, "-m", "unittest", "discover", "-s", takim, "-p", "test_demo.py")

    sys.path.insert(0, str(temiz / "olcum"))
    from calistir import sonucu_dogrula
    sonuc = sonucu_dogrula(cikti / "sonuc.json")
    rapor = json.loads((proje / "docs/test.json").read_bytes())
    referans = rapor["juri"]
    with (cikti / "tahminler.csv").open(encoding="utf-8", newline="") as f:
        satirlar = list(csv.DictReader(f))
    if not (len(satirlar) == sonuc["ornek_sayisi"] == referans["n"] == 480
            and isclose(sonuc["metrik_degeri"], referans["agac"]["mae"], rel_tol=0, abs_tol=1e-10)
            and sha256((proje / "model/nem.json").read_bytes()).hexdigest() == rapor["model_sha256"]):
        raise RuntimeError("Paket sonucu, örnek sayısı veya model özeti farklı.")
    print("TEMİZ YEREL TEKRAR GEÇTİ | 480 örnek | MAE", sonuc["metrik_degeri"])


if __name__ == "__main__":
    tekrar()
