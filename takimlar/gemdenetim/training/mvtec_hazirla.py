"""MVTec AD "carpet" kategorisini GemDenetim düzenine çevirir (isteğe bağlı olarak indirir).

Kaynak: MVTec AD (Bergmann vd., CVPR 2019), https://www.mvtec.com/company/research/datasets/mvtec-ad
Lisans: CC BY-NC-SA 4.0 (ticari olmayan kullanım, atıf, aynı lisansla paylaşım).

MVTec düzeni:                         GemDenetim düzeni:
    carpet/train/good/*.png    →  veri/egitim/egitim_0001.jpg …          (sağlam, ~250)
                               →  veri/dogrulama/dogrulama_0001.jpg …    (sağlam, --dogrulama-sayisi)
    carpet/test/good/*.png     →  test-seti/goruntuler/saglam/hali_0001.jpg …
    carpet/test/<kusur>/*.png  →  test-seti/goruntuler/kusurlu/hali_0029.jpg …
                                  test-seti/siniflar.txt, veri/bolme.csv (yeni ad ↔ özgün ad, kusur türü)
                                  veri/demo/demo_0001.jpg …  (test görüntülerinden karışık sıra; demo.py için)

Ayrım: eğitim/doğrulama yalnızca MVTec'in resmî eğitim kısmından (sağlam), test seti resmî test kısmının
tamamı. Resmî test görüntüleri eğitimde hiç kullanılmaz. Tüm görüntüler aynı yoldan geçer
(1024 PNG → --boyut JPG), böylece eğitim ve test arasında ön işleme farkı olmaz.

Kullanım (Colab):
    python training/mvtec_hazirla.py --indir --onbellek /content/mvtec --temizle
Elde arşiv/klasör varsa:
    python training/mvtec_hazirla.py --kaynak /yol/carpet  (veya carpet.tar.xz)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
import shutil
import sys
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "src"))

from model import Image, goruntu_oku, hazirla  # noqa: E402

URL_SABLONU = "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/{kategori}.tar.xz"
KUSUR_ADLARI = {  # MVTec carpet kusur klasörü → Türkçe ad
    "color": "renk", "cut": "kesik", "hole": "delik", "metal_contamination": "metal_kirlenme", "thread": "iplik",
}


def indir(url: str, hedef: Path) -> Path:
    hedef.parent.mkdir(parents=True, exist_ok=True)
    if hedef.exists() and hedef.stat().st_size > 0:
        print(f"Arşiv zaten var: {hedef}")
        return hedef
    print(f"İndiriliyor: {url}")
    gecici = hedef.with_suffix(hedef.suffix + ".kismi")
    # mvtec-datasets.com, Python'un varsayılan "Python-urllib" kimliğini reddeder (403); anomalib de kendi
    # kimliğini gönderir. Burada da programın kendi adı gönderilir.
    istek = urllib.request.Request(url, headers={"User-Agent": "gemdenetim-veri-hazirlama/1.0"})
    with urllib.request.urlopen(istek, timeout=120) as yanit, open(gecici, "wb") as dosya:
        toplam = int(yanit.headers.get("Content-Length", 0))
        okunan, son_yuzde = 0, -10
        while blok := yanit.read(1 << 20):
            dosya.write(blok)
            okunan += len(blok)
            if toplam and (yuzde := okunan * 100 // toplam) >= son_yuzde + 10:
                print(f"  %{yuzde} ({okunan / 1e6:.0f}/{toplam / 1e6:.0f} MB)")
                son_yuzde = yuzde
    gecici.rename(hedef)
    return hedef


def sha256(yol: Path) -> str:
    h = hashlib.sha256()
    with open(yol, "rb") as dosya:
        while blok := dosya.read(1 << 20):
            h.update(blok)
    return h.hexdigest()


def ac(arsiv: Path, hedef: Path, kategori: str) -> Path:
    klasor = hedef / kategori
    if (klasor / "train" / "good").is_dir():
        return klasor
    print(f"Açılıyor: {arsiv.name}")
    with tarfile.open(arsiv, "r:*") as tar:
        try:
            tar.extractall(hedef, filter="data")
        except TypeError:  # Python < 3.12
            tar.extractall(hedef)
    return klasor


def kaydet(rgb, yol: Path, kalite: int) -> None:
    yol.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(yol, quality=kalite, subsampling=0)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kaynak", type=Path, help="carpet klasörü ya da carpet.tar.xz")
    p.add_argument("--indir", action="store_true", help="arşivi MVTec'in sunucusundan indir")
    p.add_argument("--onbellek", type=Path, default=TAKIM_DIZINI / "training" / "onbellek" / "mvtec")
    p.add_argument("--kategori", default="carpet")
    p.add_argument("--hedef", type=Path, default=TAKIM_DIZINI, help="takım klasörü")
    p.add_argument("--dogrulama-sayisi", type=int, default=30, help="eğitim kısmından doğrulamaya ayrılan sağlam görüntü")
    p.add_argument("--boyut", type=int, default=512, help="kaydedilen kare görüntünün kenarı (model 256'ya indirir)")
    p.add_argument("--kalite", type=int, default=92)
    p.add_argument("--demo-sayisi", type=int, default=24, help="veri/demo için seçilecek test görüntüsü (0 = yok)")
    p.add_argument("--tohum", type=int, default=42)
    p.add_argument("--temizle", action="store_true", help="önceki çıktıları sil")
    a = p.parse_args()

    if a.kaynak is None and not a.indir:
        raise SystemExit("--kaynak ya da --indir verin")
    kaynak = a.kaynak
    if a.indir:
        arsiv = indir(URL_SABLONU.format(kategori=a.kategori), a.onbellek / f"{a.kategori}.tar.xz")
        print(f"SHA-256: {sha256(arsiv)}")
        kaynak = arsiv
    if kaynak.is_file():
        kaynak = ac(kaynak, a.onbellek, a.kategori)
    egitim_klasoru, test_klasoru = kaynak / "train" / "good", kaynak / "test"
    if not egitim_klasoru.is_dir() or not test_klasoru.is_dir():
        raise SystemExit(f"MVTec düzeni bulunamadı: {kaynak} (train/good ve test/ olmalı)")

    veri, test_seti = a.hedef / "veri", a.hedef / "test-seti"
    if a.temizle:
        for klasor in (veri / "egitim", veri / "dogrulama", veri / "demo", test_seti / "goruntuler"):
            shutil.rmtree(klasor, ignore_errors=True)

    # --- eğitim / doğrulama: resmî eğitim kısmı (yalnızca sağlam), sabit tohumla karıştırılır
    egitim_yollari = sorted(egitim_klasoru.glob("*.png"))
    rastgele = random.Random(a.tohum)
    karisik = egitim_yollari[:]
    rastgele.shuffle(karisik)
    dogrulama_kumesi = set(karisik[: a.dogrulama_sayisi])

    bolme, sayaclar = [], Counter()

    def ekle(kaynak_yol: Path, set_adi: str, sinif: str, kusur: str, yeni: Path) -> None:
        kaydet(hazirla(goruntu_oku(kaynak_yol), a.boyut), yeni, a.kalite)
        sayaclar[f"{set_adi}/{sinif}"] += 1
        bolme.append({"dosya": yeni.relative_to(a.hedef).as_posix(), "set": set_adi, "sinif": sinif,
                      "kusur_turu": kusur, "kaynak": kaynak_yol.relative_to(kaynak.parent).as_posix()})

    for yol in egitim_yollari:
        set_adi = "dogrulama" if yol in dogrulama_kumesi else "egitim"
        sayaclar[set_adi] += 1
        ekle(yol, set_adi, "saglam", "yok", veri / set_adi / f"{set_adi}_{sayaclar[set_adi]:04d}.jpg")

    # --- test: resmî test kısmının tamamı
    test_listesi = []
    for tur_klasoru in sorted(d for d in test_klasoru.iterdir() if d.is_dir()):
        tur = tur_klasoru.name
        sinif = "saglam" if tur == "good" else "kusurlu"
        kusur = "yok" if tur == "good" else KUSUR_ADLARI.get(tur, tur)
        for yol in sorted(tur_klasoru.glob("*.png")):
            test_listesi.append((yol, sinif, kusur))
    test_listesi.sort(key=lambda t: (t[1] != "saglam", t[2], t[0].name))  # önce sağlam, sonra türe göre
    test_kayitlari = []
    for yol, sinif, kusur in test_listesi:
        sayaclar["test"] += 1
        yeni = test_seti / "goruntuler" / sinif / f"hali_{sayaclar['test']:04d}.jpg"
        ekle(yol, "test", sinif, kusur, yeni)
        test_kayitlari.append((yeni, sinif))

    (test_seti / "siniflar.txt").write_text("saglam\nkusurlu\n", encoding="utf-8")

    # --- demo sırası: sağlam ve kusurlu dönüşümlü (yalnızca test görüntüleri; eğitimde görülmemiş)
    if a.demo_sayisi > 0:
        saglamlar = [y for y, s in test_kayitlari if s == "saglam"]
        kusurlular = [y for y, s in test_kayitlari if s == "kusurlu"]
        rastgele.shuffle(saglamlar)
        rastgele.shuffle(kusurlular)
        sira = []
        for i in range(a.demo_sayisi):
            kume = saglamlar if i % 2 == 0 else kusurlular
            if kume:
                sira.append(kume.pop())
        (veri / "demo").mkdir(parents=True, exist_ok=True)
        for i, yol in enumerate(sira, 1):
            shutil.copyfile(yol, veri / "demo" / f"demo_{i:04d}.jpg")

    veri.mkdir(parents=True, exist_ok=True)
    with open(veri / "bolme.csv", "w", newline="", encoding="utf-8") as dosya:
        yazici = csv.DictWriter(dosya, fieldnames=list(bolme[0]))
        yazici.writeheader()
        yazici.writerows(bolme)

    print("Görüntü sayıları:", {k: v for k, v in sorted(sayaclar.items()) if "/" in k})
    print("Kusur türleri (test):", dict(Counter(b["kusur_turu"] for b in bolme if b["sinif"] == "kusurlu")))
    egitim_kaynaklari = {b["kaynak"] for b in bolme if b["set"] in ("egitim", "dogrulama")}
    test_kaynaklari = {b["kaynak"] for b in bolme if b["set"] == "test"}
    assert not egitim_kaynaklari & test_kaynaklari, "SIZINTI: aynı görüntü hem eğitimde hem testte"
    print("Sızıntı denetimi: eğitim/doğrulama ile test kesişimi boş (OK)")
    if sayaclar["test"] > 500:
        print("UYARI: test seti 500 görüntüden büyük (kontrol.py uyarır)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
