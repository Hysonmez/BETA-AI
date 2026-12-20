"""Bağımsız O1 V19 teslim paketi. Mevcut o1-aktarim klasörüne yazmaz.

    py -3 src/o1_final_paket.py
"""

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
HEDEF = KOK / "o1-aktarim-v19-final"
ZIP_YOLU = KOK / "DUP4_O1_V19_FINAL.zip"
ORNEK = (
    "p00_s16_0.jpg",
    "p00_s16_1.jpg",
    "s59_v4_kare_0013.jpg",
    "s59_v8_kare_0055.jpg",
    "v1_kare_0003.jpg",
    "v1_kare_0004.jpg",
)


def _kopyala_agac(kaynak, hedef):
    for yol in kaynak.rglob("*"):
        if not yol.is_file():
            continue
        if yol.suffix == ".pyc" or "__pycache__" in yol.parts or yol.name.endswith(".tmp"):
            continue
        yer = hedef / yol.relative_to(kaynak)
        yer.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(yol, yer)


def _lf(yol, metin):
    yol.write_bytes(metin.replace("\r\n", "\n").encode("utf-8"))


def _betikler():
    return {
        "kontrol.sh": """#!/usr/bin/env bash
# Paket, model, bağımlılık, kamera, TIDL ve kaynak kontrolü. Sistem paketi kurmaz.
set -euo pipefail
KOK="$(cd "$(dirname "$0")" && pwd)"
cd "$KOK"
echo "DUP4 O1 V19 kontrolü başlıyor."
echo "Bu betik kart sistemini değiştirmez."
python3 - <<'PY'
import json, platform, shutil, sys
from pathlib import Path
kok = Path('.').resolve()
print('Makine:', platform.machine(), platform.system())
print('Python:', sys.version.split()[0])
model = kok / 'model' / 'v19_best.onnx'
print('Model:', 'var' if model.is_file() else 'yok')
for ad in ('cv2', 'numpy', 'onnxruntime'):
    try:
        __import__(ad if ad != 'cv2' else 'cv2')
        print(ad, 'var')
    except Exception as exc:
        print(ad, 'yok', exc)
sys.path.insert(0, str(kok / 'src'))
from edge.tidl_durum import tidl_durumu
tidl = tidl_durumu()
print('TIDL listelendi:', tidl['tidl_listelendi'])
print('TIDL aktif:', tidl['tidl_aktif'])
print('CPU yolu:', tidl['cpu_yolu'])
print('TIDL neden:', tidl['neden'])
print('Kamera aracı:', 'var' if shutil.which('v4l2-ctl') else 'v4l2-ctl yok')
PY
echo "Kontrol bitti. TIDL yoksa CPU yolu kullanılır. Kart başarısı yazılmaz."
""",
        "kurulum.sh": """#!/usr/bin/env bash
# Kurulum denetimi. apt veya pip ile kart ortamı değiştirilmez.
set -euo pipefail
KOK="$(cd "$(dirname "$0")" && pwd)"
cd "$KOK"
echo "Kurulum denetimi. Mevcut O1 ortamına paket kurulmaz."
echo "requirements.txt ek paket istemez. TI ONNX Runtime üzerine pip kurulmaz."
bash ./kontrol.sh
mkdir -p cikti kayitlar
echo "Çalışma klasörleri hazır: cikti, kayitlar."
echo "Kurulum denetimi bitti."
""",
        "baslat.sh": """#!/usr/bin/env bash
# Operatör ekranını yerel olarak başlatır. Port 8791.
set -euo pipefail
KOK="$(cd "$(dirname "$0")" && pwd)"
cd "$KOK"
mkdir -p kayitlar cikti
if [ -f kayitlar/ui.pid ] && kill -0 "$(cat kayitlar/ui.pid)" 2>/dev/null; then
  echo "Arayüz zaten çalışıyor. PID $(cat kayitlar/ui.pid)"
  exit 0
fi
python3 src/ui_server.py --kayit kayitlar/ui-canli --port 8791 > kayitlar/ui.log 2>&1 &
echo $! > kayitlar/ui.pid
echo "Arayüz başlatıldı: http://127.0.0.1:8791/ui/"
echo "Bu yerel ölçümdür. O1 kart sonucu ayrıca yazılır."
""",
        "test.sh": """#!/usr/bin/env bash
# Paket içi yazılım denetimi. Kartta çalışmadıysa kart başarısı yazılmaz.
set -euo pipefail
KOK="$(cd "$(dirname "$0")" && pwd)"
cd "$KOK"
echo "Yazılım testleri başlıyor."
python3 -m py_compile src/ui_server.py src/vision/runtime.py src/vision/modul.py src/evaluation/gorsel_demo.py
python3 src/edge/tidl_durum.py
python3 src/evaluation/gorsel_demo.py --girdi ornek-veri --adet 6 --cikti cikti/gorsel-demo.json
echo "Görsel demonstrasyon bitti. Senaryolar fiziksel kanıt yoksa yetersiz kalır."
echo "28 geliştirme testi bu pakette çalıştırılmaz. Kartta çalışmayan test başarılı sayılmaz."
echo "Test betiği bitti. Bu koşu O1 kart sonucu değildir."
""",
        "performans.sh": """#!/usr/bin/env bash
# CPU süre ölçümü. Sonuç bu makinenindir. O1 ölçümü diye yazılmaz.
set -euo pipefail
KOK="$(cd "$(dirname "$0")" && pwd)"
cd "$KOK"
echo "Performans ölçümü başlıyor. Oynatma hızı çıkarım FPS değildir."
python3 - <<'PY'
import json, sys, time
from pathlib import Path
sys.path.insert(0, 'src')
import cv2 as cv
from vision.runtime import oturum_al, tespit
from vision.olcum import bellek_bayt
kok = Path('.').resolve()
oturum = oturum_al(str(kok / 'model' / 'v19_best.onnx'), 'cpu')
sureler = []
for yol in sorted((kok / 'ornek-veri').glob('*')):
    if yol.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
        continue
    img = cv.imread(str(yol))
    bas = time.perf_counter()
    tespit(oturum, img, 0.5)
    sureler.append((time.perf_counter() - bas) * 1000)
sirali = sorted(sureler)
p95 = sirali[max(0, int(round(0.95 * len(sirali) + 0.499)) - 1)] if sirali else None
ortalama = sum(sureler) / len(sureler) if sureler else None
rapor = {
    'o1_olcumu': False,
    'ornek': len(sureler),
    'ortalama_ms': None if ortalama is None else round(ortalama, 2),
    'p95_ms': None if p95 is None else round(p95, 2),
    'cikarim_fps': None if not ortalama else round(1000 / ortalama, 2),
    'ram_bayt': bellek_bayt(),
    'not': 'Bu ölçüm çalıştığı makineye aittir. Kart sonucu değildir.',
}
Path('cikti').mkdir(exist_ok=True)
Path('cikti/performans.json').write_text(json.dumps(rapor, ensure_ascii=False, indent=2) + '\\n', encoding='utf-8')
print(json.dumps(rapor, ensure_ascii=False))
PY
echo "Performans ölçümü bitti."
""",
        "durdur.sh": """#!/usr/bin/env bash
# Yerel arayüz sürecini durdurur. Başka servise dokunmaz.
set -euo pipefail
KOK="$(cd "$(dirname "$0")" && pwd)"
cd "$KOK"
if [ ! -f kayitlar/ui.pid ]; then
  echo "Kayıtlı arayüz süreci yok."
  exit 0
fi
pid="$(cat kayitlar/ui.pid)"
if kill -0 "$pid" 2>/dev/null; then
  kill "$pid"
  echo "Arayüz durduruldu. PID $pid"
else
  echo "Süreç zaten yok. PID $pid"
fi
rm -f kayitlar/ui.pid
""",
        "sonuclari_paketle.sh": """#!/usr/bin/env bash
# cikti klasörünü ayrı bir arşive alır. Eski O1 sonuçlarına dokunmaz.
set -euo pipefail
KOK="$(cd "$(dirname "$0")" && pwd)"
cd "$KOK"
mkdir -p cikti
arsiv="cikti/DUP4_O1_V19_SONUC.tar.gz"
tar -czf "$arsiv" cikti --exclude='cikti/DUP4_O1_V19_SONUC.tar.gz' || tar -czf "$arsiv" cikti
echo "Sonuç arşivi: $arsiv"
echo "Bu arşiv kart başarısı iddiası taşımaz."
""",
    }


def paketle():
    if HEDEF.exists():
        raise SystemExit("çıktı klasörü zaten var: {0}".format(HEDEF))
    HEDEF.mkdir(parents=True)
    for ad in ("degerlendir.sh", "requirements.txt", "apt.txt", "model/v19_best.onnx", "model/README.md"):
        kaynak = KOK / ad
        yer = HEDEF / ad
        yer.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(kaynak, yer)
    for ad in ("src", "ui", "schemas", "edge", "configs", "examples"):
        _kopyala_agac(KOK / ad, HEDEF / ad)
    (HEDEF / "tests" / "fixtures").mkdir(parents=True, exist_ok=True)
    shutil.copy2(KOK / "tests" / "fixtures" / "assembly_recipe_test.json", HEDEF / "tests" / "fixtures" / "assembly_recipe_test.json")
    shutil.copy2(KOK / "tests" / "fixtures" / "assembly_recipe_mock.json", HEDEF / "tests" / "fixtures" / "assembly_recipe_mock.json")
    ornek = HEDEF / "ornek-veri"
    ornek.mkdir()
    for ad in ORNEK:
        kaynak = KOK / "test-seti" / "goruntuler" / ad
        if kaynak.is_file():
            shutil.copy2(kaynak, ornek / ad)
    (HEDEF / "cikti").mkdir(exist_ok=True)
    demo = KOK / "cikti" / "gorsel-demo.json"
    if demo.is_file():
        shutil.copy2(demo, HEDEF / "ui" / "gorsel-demo.json")
        shutil.copy2(demo, HEDEF / "cikti" / "gorsel-demo.json")
    for ad in ("rulman-uzlastirma.json", "sizinti-denetimi.json"):
        kaynak = KOK / "cikti" / ad
        if kaynak.is_file():
            (HEDEF / "cikti").mkdir(exist_ok=True)
            shutil.copy2(kaynak, HEDEF / "cikti" / ad)
    for ad, metin in _betikler().items():
        _lf(HEDEF / ad, metin)
    _lf(
        HEDEF / "OKU.txt",
        "\n".join(
            [
                "DUP4 T3 GEMSTONE O1 V19 final aktarımı.",
                "Bu klasör o1-aktarim paketinin yerine geçmez. Eski paket korunur.",
                "Model model/v19_best.onnx. min_conf 0.5. Üretim reçetesi UNVERIFIED.",
                "CPU yolu onnxruntime CPUExecutionProvider kullanır.",
                "TIDL kullanıcı alanı bu ortamda yoksa kontrol.sh bunu yazar. TIDL başarısı yazılmaz.",
                "Görsel demonstrasyon: python3 src/evaluation/gorsel_demo.py --girdi ornek-veri",
                "Temsilî test reçetesi tests/fixtures/assembly_recipe_test.json içindedir.",
                "Gri 64x64 JSON senaryoları bu pakette YOLO demonstrasyonu değildir.",
                "Yerel FPS, P95 ve RAM kart ölçümü değildir.",
                "Kartta çalıştırılmayan test kart başarısı sayılmaz.",
                "Komutlar: bash kontrol.sh, bash kurulum.sh, bash baslat.sh, bash test.sh, bash performans.sh, bash durdur.sh, bash sonuclari_paketle.sh",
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
                arsiv.write(yol, Path("o1-aktarim-v19-final") / yol.relative_to(HEDEF))
    ozet = {
        "klasor": str(HEDEF),
        "zip": str(ZIP_YOLU),
        "zip_bayt": ZIP_YOLU.stat().st_size,
        "zip_sha256": hashlib.sha256(ZIP_YOLU.read_bytes()).hexdigest(),
        "dosya": len(manifest),
    }
    (KOK / "DUP4_O1_V19_FINAL.zip.sha256").write_text(ozet["zip_sha256"] + "  DUP4_O1_V19_FINAL.zip\n", encoding="utf-8")
    print(json.dumps(ozet, ensure_ascii=False))
    return ozet


def main():
    paketle()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
