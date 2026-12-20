"""O1 aktarım klasörü. Eğitim görselleri ve ölçülmemiş kart sonucu konmaz.

    py -3 src/o1_paket.py --cikti o1-aktarim
"""

import argparse
import hashlib
import shutil
from pathlib import Path


KOK = Path(__file__).resolve().parents[1]
DOSYALAR = (
    "degerlendir.sh",
    "requirements.txt",
    "apt.txt",
    "model/v19_best.onnx",
    "model/README.md",
    "configs/edge_config.json",
    "configs/vision.json",
    "configs/class_mapping.json",
    "configs/assembly_recipe.json",
)
KLASORLER = ("src", "ui", "schemas", "edge")


def paketle(cikti):
    hedef = Path(cikti)
    if hedef.exists():
        raise SystemExit("çıktı klasörü zaten var: {0}".format(hedef))
    hedef.mkdir(parents=True)
    for ad in DOSYALAR:
        kaynak = KOK / ad
        if not kaynak.is_file():
            raise SystemExit("eksik: {0}".format(ad))
        yer = hedef / ad
        yer.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(kaynak, yer)
    for ad in KLASORLER:
        _kopyala(KOK / ad, hedef / ad)
    manifest = []
    for yol in sorted(hedef.rglob("*")):
        if yol.is_file():
            manifest.append("{0}  {1}".format(hashlib.sha256(yol.read_bytes()).hexdigest(), yol.relative_to(hedef).as_posix()))
    (hedef / "MANIFEST.sha256").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    (hedef / "OKU.txt").write_text(
        "\n".join(
            [
                "DUP4 T3 GEMSTONE O1 aktarımı.",
                "Ürün modeli model/v19_best.onnx. Giriş 320x320. Beş sınıf.",
                "TIDL derlemesi bu pakette yoktur. CPU yolu onnxruntime CPUExecutionProvider kullanır.",
                "Yerel FPS, gecikme ve RAM kart ölçümü değildir.",
                "requirements.txt kurulacak satır içermez. TI ONNX Runtime üzerine pip kurulmaz.",
                "Jüri: degerlendir.sh. TEST_SETI, TAKIM_DIZINI ve CIKTI_DIZINI dışarıdan verilir.",
                "Karar noktası Micro F1 için sıralı oturum ve doğrulanmış reçete ayrıca gerekir.",
                "Sentetik montaj oturumu bu pakete konmaz ve kart başarısı sayılmaz.",
                "Kamera bağlı değilse kayıt üretilmez.",
                "Bu paket kartta test edilmedi. TIDL derlemesi yoktur.",
                "Test reçetesi, eğitim görselleri ve sentetik oturumlar pakette yoktur.",
                "Yerel 301 görüntü CPU ölçümü bu paketin kart sonucu değildir.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return hedef


def _kopyala(kaynak, hedef):
    if not kaynak.is_dir():
        raise SystemExit("eksik klasör: {0}".format(kaynak))
    for yol in kaynak.rglob("*"):
        if not yol.is_file():
            continue
        if yol.suffix == ".pyc" or "__pycache__" in yol.parts or yol.name.endswith(".tmp"):
            continue
        yer = hedef / yol.relative_to(kaynak)
        yer.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(yol, yer)


def karsilastir(cikti):
    farklar = []
    eksik = []
    for ad in DOSYALAR:
        kaynak = KOK / ad
        hedef = Path(cikti) / ad
        if not hedef.is_file():
            eksik.append(ad)
            continue
        if hashlib.sha256(kaynak.read_bytes()).hexdigest() != hashlib.sha256(hedef.read_bytes()).hexdigest():
            farklar.append(ad)
    for klasor in KLASORLER:
        for yol in (KOK / klasor).rglob("*"):
            if not yol.is_file() or yol.suffix == ".pyc" or "__pycache__" in yol.parts:
                continue
            if yol.name.endswith(".tmp"):
                continue
            goreli = yol.relative_to(KOK).as_posix()
            hedef = Path(cikti) / goreli
            if not hedef.is_file():
                eksik.append(goreli)
                continue
            if hashlib.sha256(yol.read_bytes()).hexdigest() != hashlib.sha256(hedef.read_bytes()).hexdigest():
                farklar.append(goreli)
    rapor = Path(cikti) / "KARSILASTIRMA.txt"
    satirlar = [
        "kaynak_ile_paket_fark: {0}".format(len(farklar)),
        "eksik: {0}".format(len(eksik)),
    ]
    satirlar.extend("fark " + ad for ad in farklar)
    satirlar.extend("eksik " + ad for ad in eksik)
    rapor.write_text("\n".join(satirlar) + "\n", encoding="utf-8")
    if farklar or eksik:
        raise SystemExit("paket kaynakla aynı değil")
    return rapor


def main():
    ayristirici = argparse.ArgumentParser()
    ayristirici.add_argument("--cikti", type=Path, default=KOK / "o1-aktarim")
    argumanlar = ayristirici.parse_args()
    hedef = paketle(argumanlar.cikti)
    print(karsilastir(hedef))
    print(hedef)


if __name__ == "__main__":
    main()
