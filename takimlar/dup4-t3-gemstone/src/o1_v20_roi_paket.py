"""Bağımsız O1 V20 ROI aday paketi. V19 ZIP dosyasına dokunmaz.

    py -3 src/o1_v20_roi_paket.py
"""

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
HEDEF = KOK / "o1-aktarim-v20-roi"
ZIP_YOLU = KOK / "DUP4_O1_V20_ROI_ADAY.zip"
HEDEF_V2 = KOK / "o1-aktarim-v20-roi-v2"
ZIP_V2 = KOK / "DUP4_O1_V20_ROI_ADAY_V2.zip"
V19 = KOK / "DUP4_O1_V19_FINAL.zip"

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
echo "DUP4 O1 V20 ROI aday kontrolu. Kart basarisi yazilmaz."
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
        print(ad, 'yok', exc)
print('min_conf', json.loads((kok / 'configs' / 'vision.json').read_text())['min_conf'])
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
python3 src/ui_server.py --kayit kayitlar/ui-canli --port 8791 > kayitlar/ui.log 2>&1 &
echo "Arayuz: http://127.0.0.1:8791/ui/demo.html"
echo "Sentetik demonstrasyon. Kartta calistirilmadiysa O1 basarisi yazilmaz."
""",
        "durdur.sh": """#!/usr/bin/env bash
set -euo pipefail
pkill -f "src/ui_server.py" || true
echo "Arayuz durduruldu."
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
python3 src/vision/pul_performans.py
echo "Bu sure yerel veya kart kosusudur. Paket O1 basarisi yazmaz."
""",
        "sonuclari_paketle.sh": """#!/usr/bin/env bash
set -euo pipefail
KOK="$(cd "$(dirname "$0")" && pwd)"
cd "$KOK"
tar -czf cikti/sonuclar.tgz cikti kayitlar || true
echo "Sonuclar cikti/sonuclar.tgz. O1 basarisi degildir."
""",
    }


def paketle_v2():
    """Eksik ölçümden sonra yeni aday. İlk ZIP dosyasına yazmaz."""
    global HEDEF, ZIP_YOLU
    if not V19.is_file() or not ZIP_YOLU.is_file():
        raise FileNotFoundError("Korunan zip yok.")
    v19_hash = hashlib.sha256(V19.read_bytes()).hexdigest()
    aday_hash = hashlib.sha256(ZIP_YOLU.read_bytes()).hexdigest()
    if HEDEF_V2.exists():
        shutil.rmtree(HEDEF_V2)
    eski_hedef, eski_zip = HEDEF, ZIP_YOLU
    HEDEF, ZIP_YOLU = HEDEF_V2, ZIP_V2
    try:
        ozet = paketle()
    finally:
        HEDEF, ZIP_YOLU = eski_hedef, eski_zip
    if hashlib.sha256(V19.read_bytes()).hexdigest() != v19_hash:
        raise RuntimeError("V19 zip degisti")
    if hashlib.sha256(eski_zip.read_bytes()).hexdigest() != aday_hash:
        raise RuntimeError("Ilk aday zip degisti")
    ozet["onceki_aday_korundu"] = aday_hash
    print(json.dumps(ozet, ensure_ascii=False))
    return ozet


def paketle():
    if not V19.is_file():
        raise FileNotFoundError("V19 zip yok. Aday paket V19 dosyasini silmez.")
    v19_hash = hashlib.sha256(V19.read_bytes()).hexdigest()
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
                "DUP4 O1 V20 ROI aday paketi.",
                "V19 O1 ZIP korunur. Bu paket onun yerine gecmez.",
                "Model model/v20_best.onnx. min_conf 0.5. Uretim recetesi UNVERIFIED.",
                "Sabit kamera ROI configs/sabit_roi_k03.json.",
                "Uc sentetik demonstrasyon: basarili, basarisiz, belirsiz.",
                "Kartta calistirilmadan O1 basarisi yazilmaz.",
                "Yerel FPS kart olcumu degildir.",
                "",
            ]
        ),
    )
    manifest = []
    for yol in sorted(HEDEF.rglob("*")):
        if yol.is_file():
            manifest.append("{0}  {1}".format(hashlib.sha256(yol.read_bytes()).hexdigest(), yol.relative_to(HEDEF).as_posix()))
    (HEDEF / "MANIFEST.sha256").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    if ZIP_YOLU.exists():
        ZIP_YOLU.unlink()
    with zipfile.ZipFile(ZIP_YOLU, "w", compression=zipfile.ZIP_DEFLATED) as arsiv:
        for yol in sorted(HEDEF.rglob("*")):
            if yol.is_file():
                arsiv.write(yol, Path("o1-aktarim-v20-roi") / yol.relative_to(HEDEF))
    if hashlib.sha256(V19.read_bytes()).hexdigest() != v19_hash:
        raise RuntimeError("V19 zip degisti")
    ozet = {
        "zip": str(ZIP_YOLU),
        "bayt": ZIP_YOLU.stat().st_size,
        "sha256": hashlib.sha256(ZIP_YOLU.read_bytes()).hexdigest(),
        "dosya": len(manifest),
        "v19_korundu": v19_hash,
        "o1_basari": False,
    }
    (KOK / (ZIP_YOLU.name + ".sha256")).write_text(ozet["sha256"] + "  " + ZIP_YOLU.name + "\n", encoding="utf-8")
    print(json.dumps(ozet, ensure_ascii=False))
    return ozet


if __name__ == "__main__":
    paketle_v2()
