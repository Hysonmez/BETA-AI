"""O1 oturum paketi. V19, V20 V1 ve V20 V2 ZIP dosyalarına yazmaz.

    py -3 src/o1_oturum_paket.py
"""

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
HEDEF = KOK / "o1-aktarim-oturum"
ZIP_YOLU = KOK / "DUP4_O1_V20_OTURUM.zip"
KORUNAN = {
    "DUP4_CALISAN_PUL_V1.zip": "ed0a8e92f85088bbd3ac448be6baa422f36a9f43b0d444d9cad4e622f37a0951",
    "DUP4_O1_V19_FINAL.zip": "d847380cd166b0f56bae8dc56e16d957579c69039166a6f5c64f5ea925d8582c",
    "DUP4_O1_V20_ROI_ADAY.zip": "bc3907118d8179f6e7acd4ee7ec370b43798867f4c39fcd8a1dd807ebaaaa95c",
    "DUP4_O1_V20_ROI_ADAY_V2.zip": "642b995408a80b454e05bd230ecd34fd446a66b8b8182707d0794c6c03aa0281",
}
KAYNAK = (
    "src",
    "schemas",
    "ui",
    "configs/vision.json",
    "configs/assembly_recipe.json",
    "configs/sabit_roi_k03.json",
    "tests/fixtures/assembly_recipe_test.json",
    "gelistirme/v20/v20_cpu/v20_best.onnx",
    "gelistirme/v21/sabit-roi/kalibrasyon",
    "gelistirme/v21/sabit-roi/kayma",
    "gelistirme/v21/sabit-roi/pul-dogrulama",
    "gelistirme/v21/sabit-roi/pul-uzun",
)


def _sha(yol):
    ozet = hashlib.sha256()
    with yol.open("rb") as dosya:
        for parca in iter(lambda: dosya.read(1 << 20), b""):
            ozet.update(parca)
    return ozet.hexdigest()


def _korunan_kontrol():
    for ad, beklenen in KORUNAN.items():
        yol = KOK / ad
        if not yol.is_file() or _sha(yol) != beklenen:
            raise RuntimeError("korunan_zip:" + ad)


def _kopyala(kaynak, hedef):
    if kaynak.is_file():
        hedef.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(kaynak, hedef)
        return
    for yol in kaynak.rglob("*"):
        if not yol.is_file() or yol.suffix == ".pyc" or "__pycache__" in yol.parts:
            continue
        yer = hedef / yol.relative_to(kaynak)
        yer.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(yol, yer)


def _lf(yol, metin):
    yol.write_bytes(metin.replace("\r\n", "\n").encode("utf-8"))


def _betikler():
    return {
        "kontrol.sh": """#!/usr/bin/env bash
set -euo pipefail
KOK="$(cd "$(dirname "$0")" && pwd)"
cd "$KOK"
echo "DUP4 O1 oturum kontrolu. Kart basarisi yazilmaz."
python3 - <<'PY'
import json, platform, sys
from pathlib import Path
kok = Path('.').resolve()
print('Makine:', platform.machine(), platform.system())
print('Python:', sys.version.split()[0])
model = kok / 'model' / 'v20_best.onnx'
print('Model:', 'var' if model.is_file() else 'yok')
for ad in ('cv2', 'numpy', 'onnxruntime'):
    try:
        __import__('cv2' if ad == 'cv2' else ad)
        print(ad, 'var')
    except Exception as exc:
        print(ad, 'yok', type(exc).__name__)
print('min_conf', json.loads((kok / 'configs' / 'vision.json').read_text())['min_conf'])
print('donanim', (kok / 'src' / 'vision' / 'donanim.py').is_file())
PY
""",
        "kurulum.sh": """#!/usr/bin/env bash
set -euo pipefail
KOK="$(cd "$(dirname "$0")" && pwd)"
cd "$KOK"
echo "Kurulum denetimi. Kart ortamina paket kurulmaz."
bash ./kontrol.sh
mkdir -p cikti kayitlar
""",
        "baslat.sh": """#!/usr/bin/env bash
set -euo pipefail
KOK="$(cd "$(dirname "$0")" && pwd)"
cd "$KOK"
mkdir -p kayitlar
if [ -f /opt/t3-edgeai-env ]; then
  # shellcheck disable=SC1091
  . /opt/t3-edgeai-env
fi
python3 src/ui_server.py --kayit kayitlar/ui-canli --port 8791 > kayitlar/ui.log 2>&1 &
echo "Arayuz: http://127.0.0.1:8791/ui/demo.html"
echo "Sentetik demonstrasyon. Fiziksel kamera testi degildir."
""",
        "durdur.sh": """#!/usr/bin/env bash
set -euo pipefail
pkill -f "src/ui_server.py --kayit kayitlar/ui-canli --port 8791" || true
echo "Oturum arayuzu durduruldu."
""",
        "test.sh": """#!/usr/bin/env bash
set -euo pipefail
KOK="$(cd "$(dirname "$0")" && pwd)"
cd "$KOK"
python3 -m pytest tests/test_sabit_roi.py tests/test_pul_oturum.py -q --tb=line
""",
        "performans.sh": """#!/usr/bin/env bash
set -euo pipefail
KOK="$(cd "$(dirname "$0")" && pwd)"
cd "$KOK"
python3 src/vision/pul_performans.py uc
echo "Sentetik olcum. Fiziksel kamera testi degildir."
""",
        "sonuclari_paketle.sh": """#!/usr/bin/env bash
set -euo pipefail
KOK="$(cd "$(dirname "$0")" && pwd)"
cd "$KOK"
python3 src/o1_sonuc_paketle.py
tar -czf cikti/sonuclar.tgz cikti kayitlar || true
echo "Sonuclar cikti/DUP4_OTURUM_SONUC.zip ve cikti/sonuclar.tgz. O1 basarisi degildir."
""",
    }


def paketle():
    if ZIP_YOLU.name in KORUNAN:
        raise RuntimeError("korunan_zip")
    _korunan_kontrol()
    if ZIP_YOLU.exists():
        raise FileExistsError("Oturum ZIP zaten var. Uzerine yazilmaz.")
    if HEDEF.exists():
        shutil.rmtree(HEDEF)
    HEDEF.mkdir()
    for ad in KAYNAK:
        _kopyala(KOK / ad, HEDEF / ad)
    (HEDEF / "model").mkdir(exist_ok=True)
    shutil.copy2(KOK / "gelistirme" / "v20" / "v20_cpu" / "v20_best.onnx", HEDEF / "model" / "v20_best.onnx")
    shutil.copy2(KOK / "tests" / "test_sabit_roi.py", HEDEF / "tests" / "test_sabit_roi.py")
    shutil.copy2(KOK / "tests" / "test_pul_oturum.py", HEDEF / "tests" / "test_pul_oturum.py")
    for ad, metin in _betikler().items():
        _lf(HEDEF / ad, metin)
    _lf(
        HEDEF / "OKU.txt",
        "\n".join(
            [
                "DUP4 O1 V20 oturum paketi.",
                "V19 ve onceki V20 ZIP dosyalari korunur.",
                "Model model/v20_best.onnx. SHA256 9027b27b68c531c20fd871dc2c35c9cae3e50bd9b227b87354a3f3fee33939af.",
                "min_conf 0.5. Uretim recetesi UNVERIFIED.",
                "Uc sentetik demonstrasyon: basarili, basarisiz, belirsiz.",
                "Sentetik senaryo fiziksel kamera testi degildir.",
                "Kartta calistirilmadan O1 basarisi yazilmaz.",
                "",
            ]
        ),
    )
    manifest = []
    for yol in sorted(HEDEF.rglob("*")):
        if yol.is_file():
            manifest.append("{0}  {1}".format(_sha(yol), yol.relative_to(HEDEF).as_posix()))
    (HEDEF / "MANIFEST.sha256").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    with zipfile.ZipFile(ZIP_YOLU, "w", compression=zipfile.ZIP_DEFLATED) as arsiv:
        for yol in sorted(HEDEF.rglob("*")):
            if yol.is_file():
                arsiv.write(yol, Path("dup4-o1-oturum") / yol.relative_to(HEDEF))
    _korunan_kontrol()
    ozet = {
        "zip": str(ZIP_YOLU),
        "bayt": ZIP_YOLU.stat().st_size,
        "sha256": _sha(ZIP_YOLU),
        "dosya": len(manifest),
        "o1_basari": False,
        "fiziksel_kamera_testi": False,
    }
    (KOK / (ZIP_YOLU.name + ".sha256")).write_text(ozet["sha256"] + "  " + ZIP_YOLU.name + "\n", encoding="utf-8")
    print(json.dumps(ozet, ensure_ascii=False))
    return ozet


if __name__ == "__main__":
    paketle()
