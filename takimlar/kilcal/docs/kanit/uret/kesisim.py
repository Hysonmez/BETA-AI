"""Eğitim / doğrulama / test-seti kesişim denetimi (dosya adı + SHA256), makinece okunur çıktı.

Kümeler (VisA PCB1-PCB4, resmî split_csv/1cls.csv):
  egitim_tum  : split=train satırlarının hepsi (ağın eğitildiği %90 + doğrulama %10; hepsi kusursuz)
  dogrulama   : egitim_tum içinden EfficientAD doğrulama ayrımı (oran 0,1, tohum 0; training/egitim/veri.py ile aynı)
  test_seti   : test-seti/kaynak.json'daki 240 kaynak (yalnız split=test satırlarından seçildi)
Denetimler: VisA göreli yol (ad) kesişimi ve ham dosya SHA256 kesişimi; ayrıca test-seti/goruntuler/*.jpg
(512 px işlenmiş) SHA256'larının eğitim kümesinin aynı ön işlemle (uzun kenar 512, JPEG q92) üretilmiş
SHA256'larıyla kesişimi. Hepsi 0 değilse çıkış kodu 1.

Yeniden üretme (takım klasöründen, VisA indirildikten sonra; training/egitim/visa_indir.sh):
    python3 docs/kanit/uret/kesisim.py --veri <VisA kökü> --test-seti test-seti --cikti docs/kanit/kesisim.json
"""
from __future__ import annotations

import argparse, csv, hashlib, io, json, random, sys
from pathlib import Path

from PIL import Image

PCB = ("pcb1", "pcb2", "pcb3", "pcb4")


def sha_bayt(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def isle_sha(p: Path, uzun=512, kalite=92) -> str:  # test_seti_sec.py ile aynı ön işlem
    im = Image.open(p).convert("RGB")
    s = uzun / max(im.size)
    im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.BILINEAR)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=kalite)
    return sha_bayt(b.getvalue())


def egitim_dogrulama_ayir(normal, oran=0.1, tohum=0):  # training/egitim/veri.py ile birebir
    r = list(normal)
    random.Random(tohum).shuffle(r)
    n = max(1, int(len(r) * oran))
    return r[n:], r[:n]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--veri", type=Path, required=True)
    a.add_argument("--test-seti", type=Path, required=True)
    a.add_argument("--cikti", type=Path, required=True)
    a.add_argument("--islenmis", action="store_true", help="512 px işlenmiş SHA kesişimini de hesapla (yavaş)")
    o = a.parse_args()

    satir = [r for r in csv.DictReader(open(o.veri / "split_csv" / "1cls.csv")) if r["object"] in PCB]
    kay = json.load(open(o.test_seti / "kaynak.json"))["ornekler"]
    test_yol = {k["kaynak"] for k in kay}
    test_ham = {sha_bayt((o.veri / y).read_bytes()) for y in test_yol}
    test_jpg = {sha_bayt(p.read_bytes()) for p in (o.test_seti / "goruntuler").glob("*.jpg")}
    visa_test_yol = {r["image"] for r in satir if r["split"] == "test"}

    sonuc = {"yontem": __doc__.strip().splitlines()[0], "kategoriler": {}, "toplam": {}}
    T = {"egitim_tum": 0, "dogrulama": 0, "test_seti": len(test_yol),
         "kesisim_egitim_testseti_ad": 0, "kesisim_egitim_testseti_sha256": 0,
         "kesisim_dogrulama_testseti_ad": 0, "kesisim_dogrulama_testseti_sha256": 0,
         "testseti_visa_test_bolumunden": int(test_yol <= visa_test_yol)}
    if o.islenmis:
        T["kesisim_egitim_testseti_islenmis_sha256"] = 0
    for k in PCB:
        egit = [r for r in satir if r["object"] == k and r["split"] == "train"]
        normal = [r for r in egit if r["label"] == "normal"]
        _, dog = egitim_dogrulama_ayir(normal)
        e_yol = {r["image"] for r in egit}
        d_yol = {r["image"] for r in dog}
        e_sha = {sha_bayt((o.veri / y).read_bytes()) for y in e_yol}
        d_sha = {sha_bayt((o.veri / y).read_bytes()) for y in d_yol}
        t_yol = {y for y in test_yol if y.startswith(k + "/")}
        c = {"egitim_tum": len(e_yol), "egitim_normal": len(normal), "dogrulama": len(d_yol),
             "test_seti": len(t_yol),
             "kesisim_egitim_testseti_ad": len(e_yol & test_yol),
             "kesisim_egitim_testseti_sha256": len(e_sha & test_ham),
             "kesisim_dogrulama_testseti_ad": len(d_yol & test_yol),
             "kesisim_dogrulama_testseti_sha256": len(d_sha & test_ham)}
        if o.islenmis:
            c["kesisim_egitim_testseti_islenmis_sha256"] = len({isle_sha(o.veri / y) for y in e_yol} & test_jpg)
        sonuc["kategoriler"][k] = c
        for a_ in c:
            if a_ in T and a_ != "test_seti":
                T[a_] += c[a_]
    sonuc["toplam"] = T
    sifir = all(v == 0 for a_, v in T.items() if a_.startswith("kesisim"))
    sonuc["kesisim_hepsi_sifir"] = sifir
    o.cikti.write_text(json.dumps(sonuc, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(T, ensure_ascii=False))
    sys.exit(0 if sifir and T["testseti_visa_test_bolumunden"] else 1)


if __name__ == "__main__":
    main()
