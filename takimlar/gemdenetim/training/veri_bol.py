"""Ham çekimleri meta.csv'ye göre eğitim / doğrulama / test setlerine böler (parça bazlı, sızıntısız).

meta.csv sütunları (UTF-8, virgülle ayrılmış):
    dosya        ham görüntünün adı (--ham klasörüne göre)
    parca_no     fiziksel kumaş parçası, ör. P07
    set          egitim | dogrulama | test | demo | haric
    gun          çekim günü, ör. 2026-12-14
    isik         ışık düzeni notu
    kusur_turu   boş / "yok" = sağlam; aksi halde leke, delik, kesik, iplik_cekme, yag, kat_izi …

Çıktılar (takım klasörüne göre):
    veri/egitim/egitim_0001.jpg …        yalnızca sağlam
    veri/dogrulama/dogrulama_0001.jpg …  yalnızca sağlam
    test-seti/siniflar.txt + test-seti/goruntuler/{saglam,kusurlu}/kumas_0001.jpg …
    veri/bolme.csv                       yeni ad ↔ parça, set, sınıf, kusur türü, gün (ham ad yazılmaz)

Tüm görüntüler kartla aynı ön işlemden (ortadan kare kırpma + 256×256) geçirilip yeniden kodlanır;
EXIF/konum bilgisi bu sırada silinir. Demo parçaları (set=demo) hiçbir çıktıya yazılmaz.
Sızıntı denetimi: bir parça birden fazla sette (eğitim/doğrulama ↔ test ↔ demo) görünürse durur.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "src"))

from model import GIRIS_BOYUTU, Image, goruntu_oku, hazirla  # noqa: E402

GECERLI_SETLER = {"egitim", "dogrulama", "test", "demo", "haric"}
SAGLAM_DEGERLERI = {"", "yok", "-", "saglam"}


def kaydet(rgb, yol: Path, kalite: int) -> None:
    yol.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(yol, quality=kalite, subsampling=0)  # yeni dosya: EXIF yok


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ham", type=Path, required=True, help="ham fotoğrafların klasörü")
    p.add_argument("--meta", type=Path, required=True)
    p.add_argument("--hedef", type=Path, default=TAKIM_DIZINI, help="takım klasörü")
    p.add_argument("--boyut", type=int, default=GIRIS_BOYUTU)
    p.add_argument("--kalite", type=int, default=95)
    p.add_argument("--temizle", action="store_true", help="önceki çıktıları sil")
    a = p.parse_args()

    with open(a.meta, newline="", encoding="utf-8-sig") as dosya:
        satirlar = list(csv.DictReader(dosya))
    gerekli = {"dosya", "parca_no", "set", "kusur_turu"}
    if not satirlar or not gerekli <= set(satirlar[0]):
        raise SystemExit(f"meta.csv şu sütunları içermeli: {sorted(gerekli)}")

    # --- sızıntı denetimi: parça → setler
    parca_setleri: dict[str, set[str]] = defaultdict(set)
    for s in satirlar:
        if s["set"] not in GECERLI_SETLER:
            raise SystemExit(f"geçersiz set '{s['set']}' ({s['dosya']})")
        if s["set"] != "haric":
            parca_setleri[s["parca_no"].strip()].add("egitim+dogrulama" if s["set"] in ("egitim", "dogrulama") else s["set"])
    sizintilar = {parca: kume for parca, kume in parca_setleri.items() if len(kume) > 1}
    if sizintilar:
        raise SystemExit(f"SIZINTI: aynı parça birden çok sette: {sizintilar}")
    for s in satirlar:
        if s["set"] in ("egitim", "dogrulama") and s["kusur_turu"].strip().lower() not in SAGLAM_DEGERLERI:
            raise SystemExit(f"eğitim/doğrulama yalnızca sağlam olmalı: {s['dosya']} ({s['kusur_turu']})")

    veri, test_seti = a.hedef / "veri", a.hedef / "test-seti"
    if a.temizle:
        for klasor in (veri / "egitim", veri / "dogrulama", test_seti / "goruntuler"):
            shutil.rmtree(klasor, ignore_errors=True)

    sayaclar: Counter = Counter()
    bolme = []
    for s in sorted(satirlar, key=lambda r: (r["set"], r["parca_no"], r["dosya"])):
        set_adi = s["set"]
        if set_adi in ("demo", "haric"):
            continue
        rgb = hazirla(goruntu_oku(a.ham / s["dosya"]), a.boyut)
        sinif = "saglam" if s["kusur_turu"].strip().lower() in SAGLAM_DEGERLERI else "kusurlu"
        if set_adi == "test":
            sayaclar["test"] += 1
            yeni = test_seti / "goruntuler" / sinif / f"kumas_{sayaclar['test']:04d}.jpg"
        else:
            sayaclar[set_adi] += 1
            yeni = veri / set_adi / f"{set_adi}_{sayaclar[set_adi]:04d}.jpg"
        kaydet(rgb, yeni, a.kalite)
        sayaclar[f"{set_adi}/{sinif}"] += 1
        bolme.append({"dosya": yeni.relative_to(a.hedef).as_posix(), "parca_no": s["parca_no"], "set": set_adi,
                      "sinif": sinif, "kusur_turu": s["kusur_turu"] or "yok", "gun": s.get("gun", "")})

    (test_seti / "siniflar.txt").write_text("saglam\nkusurlu\n", encoding="utf-8")
    with open(veri / "bolme.csv", "w", newline="", encoding="utf-8") as dosya:
        yazici = csv.DictWriter(dosya, fieldnames=list(bolme[0]))
        yazici.writeheader()
        yazici.writerows(bolme)

    print("Görüntü sayıları:", dict(sorted(sayaclar.items())))
    print("Kusur türleri (test):", dict(Counter(b["kusur_turu"] for b in bolme if b["sinif"] == "kusurlu")))
    demo_parcalari = sorted({s["parca_no"] for s in satirlar if s["set"] == "demo"})
    print(f"Demo parçaları (hiçbir sette yok): {demo_parcalari}")
    if sayaclar["test"] > 500:
        print("UYARI: test seti 500 görüntüden büyük (kontrol.py uyarır)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
