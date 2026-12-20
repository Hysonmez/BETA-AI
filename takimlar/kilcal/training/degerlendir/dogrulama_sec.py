"""Canlı mod eşikleri için TEST SETİNDEN BAĞIMSIZ normal kareler: EfficientAD doğrulama ayrımı.

egit.py (temel_pcbN, tohum 0) her PCB için VisA split=train, label=normal satırlarını
egitim_dogrulama_ayir(oran 0,1, tohum 0) ile ikiye böler: %90 eğitim (gradyan), %10 doğrulama.
Doğrulama karelerinde ağ hiç eğitilmez; yalnız harita kantil normalizasyonu (q_st/q_ae) bunlardan hesaplanır
(EfficientAD makalesindeki rol). Bu betik aynı ayrımı yeniden kurar, eğitim günlüğündeki sayılarla
(sonuc.json 'sayilar') karşılaştırır, kesişimleri dosya adı + SHA256 ile denetler ve doğrulama karelerini
test-seti/ ile AYNI ön işlemle (uzun kenar 512, JPEG q=92) <cikti>/pcbN_vNNN.jpg olarak yazar.

    python dogrulama_sec.py --veri <visa> --test-kaynak ../teslim/efficientad-pcb/test-seti/kaynak.json \
        --cikti /tmp/dogrulama --kanit kesisim.json [--gunluk-kok agirliklar/pc-temel] [--kalib-csv a.csv ...]
Görüntüler depoya / takım klasörüne girmez (VisA eğitim bölümü); yalnız kanıt JSON'u saklanır.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

from PIL import Image

PCB = ("pcb1", "pcb2", "pcb3", "pcb4")


def egitim_dogrulama_ayir(normal, oran=0.1, tohum=0):  # egitim/veri.py ile birebir
    r = list(normal)
    random.Random(tohum).shuffle(r)
    n = max(1, int(len(r) * oran))
    return r[n:], r[:n]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--veri", type=Path, required=True)
    a.add_argument("--test-kaynak", type=Path, required=True)
    a.add_argument("--cikti", type=Path, required=True)
    a.add_argument("--kanit", type=Path, required=True)
    a.add_argument("--gunluk-kok", type=Path, help="temel_pcbN/sonuc.json (eğitim günlüğü) kökü")
    a.add_argument("--kalib-csv", type=Path, nargs="*", default=[], help="TIDL kalibrasyon kaynak listeleri (bilgi)")
    a.add_argument("--tohum", type=int, default=0)
    a.add_argument("--uzun-kenar", type=int, default=512)
    a.add_argument("--kalite", type=int, default=92)
    o = a.parse_args()

    with open(o.veri / "split_csv" / "1cls.csv", newline="") as f:
        tum = list(csv.DictReader(f))
    test_kaynak = {r["kaynak"] for r in json.loads(o.test_kaynak.read_text())["ornekler"]}
    kalib = set()
    for c in o.kalib_csv:
        kalib |= {s.split(",", 1)[1].strip() for s in c.read_text().splitlines() if "," in s}
    o.cikti.mkdir(parents=True, exist_ok=True)

    hash_cache: dict[str, str] = {}

    def h(yol: str) -> str:
        if yol not in hash_cache:
            hash_cache[yol] = sha(o.veri / yol)
        return hash_cache[yol]

    kanit = {"yontem": "VisA split_csv/1cls.csv; split=train,label=normal -> egitim_dogrulama_ayir(0.1, tohum "
                       f"{o.tohum}) (egit.py@37117c2 + veri.py); ön işlem test-seti ile aynı "
                       f"(uzun kenar {o.uzun_kenar}, JPEG q={o.kalite})", "kategoriler": {}}
    for k in PCB:
        normal = [r for r in tum if r["object"] == k and r["split"] == "train" and r["label"] == "normal"]
        egitim, dogr = egitim_dogrulama_ayir(normal, 0.1, o.tohum)
        test_k = [r for r in tum if r["object"] == k and r["split"] == "test"]
        e_ad, d_ad = {r["image"] for r in egitim}, {r["image"] for r in dogr}
        t_ad = {r["image"] for r in test_k}
        e_h, d_h = {h(x) for x in e_ad}, {h(x) for x in d_ad}
        t_h = {h(x) for x in t_ad}
        ts_ad = {x for x in test_kaynak if x.startswith(k + "/")}
        ts_h = {h(x) for x in ts_ad}
        kayit = {
            "egitim_n": len(egitim), "dogrulama_n": len(dogr), "visa_test_n": len(test_k),
            "kesisim_dogrulama_egitim_ad": len(d_ad & e_ad), "kesisim_dogrulama_egitim_sha256": len(d_h & e_h),
            "kesisim_dogrulama_testseti_ad": len(d_ad & ts_ad), "kesisim_dogrulama_testseti_sha256": len(d_h & ts_h),
            "kesisim_dogrulama_visatest_ad": len(d_ad & t_ad), "kesisim_dogrulama_visatest_sha256": len(d_h & t_h),
            "kesisim_dogrulama_tidl_kalib_ad_bilgi": len(d_ad & kalib),
            "testseti_n": len(ts_ad),
        }
        if o.gunluk_kok:
            g = json.loads((o.gunluk_kok / f"temel_{k}" / "sonuc.json").read_text())
            kayit["gunluk_sayilar"] = g["sayilar"]
            kayit["gunluk_tohum"] = g["ayarlar"].get("tohum")
            kayit["gunluk_uyumlu"] = (g["sayilar"]["egitim"] == len(egitim) and
                                      g["sayilar"]["dogrulama"] == len(dogr) and
                                      g["sayilar"]["test"] == len(test_k) and str(g["ayarlar"].get("tohum")) == str(o.tohum))
        dosyalar = []
        for i, r in enumerate(sorted(dogr, key=lambda r: r["image"])):
            ad = f"{k}_v{i:03d}"
            img = Image.open(o.veri / r["image"]).convert("RGB")
            olcek = o.uzun_kenar / max(img.size)
            img.resize((round(img.width * olcek), round(img.height * olcek)), Image.BILINEAR).save(
                o.cikti / f"{ad}.jpg", quality=o.kalite)
            dosyalar.append({"ad": ad, "kaynak": r["image"], "sha256": h(r["image"])})
        kayit["dogrulama"] = dosyalar
        kanit["kategoriler"][k] = kayit
        print(k, {x: v for x, v in kayit.items() if x != "dogrulama"}, flush=True)
    kanit["kesisim_hepsi_sifir"] = all(
        v[x] == 0 for v in kanit["kategoriler"].values() for x in v
        if x.startswith("kesisim_") and not x.endswith("_bilgi"))
    o.kanit.parent.mkdir(parents=True, exist_ok=True)
    o.kanit.write_text(json.dumps(kanit, indent=1, ensure_ascii=False))
    print("kesişim hepsi sıfır:", kanit["kesisim_hepsi_sifir"])


if __name__ == "__main__":
    main()
