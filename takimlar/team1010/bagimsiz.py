"""Donmuş modelle paket provası veya bir kez bağımsız test. Eğitimden ayrıdır."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np

from src.izleme import MODEL, paket_oku
from src.kaynak import BASLIK
from src.tahmin import basitler
from training.deney import matris, ozet, yukle
from training.ufuklar import degerlendir, kestirimler
from training.veri import SON, TEST, dogrula, dosya_bul, gun_oku, pencereler

OZET = "e6e486ebb505c964892fec1f125994599f7e7ddf9833b360fa43a7f5d98800c6"


def test_kayitlari(yol, sayac):
    for gun, ilk, dizi in gun_oku(yol, TEST, SON):
        if ilk != 0 or len(dizi) != 86400:
            raise ValueError("İki tam gün gerekli.")
        sayac["aday"] += 960
        sayac["eksik_saniye"] += dizi.count(None)
        for i, g, y in pencereler(dizi, 90):
            sayac["kullanilan"] += 1
            yield gun.isoformat(), i, g, y


def alt_kume(d, dizin):
    """Gün başına 960 adaydan 0, 4, 8, ... ; 2. doğrulama gününde 959 aday."""
    if d.sayac["kullanilan"] != d.sayac["aday"] or len(d.gecmis) not in (1919, 1920):
        raise ValueError(f"Eksik pencere; sistematik seçim yapılamaz: {d.sayac}")
    if list(Counter(d.gun).values()) not in ([960, 959], [960, 960]):
        raise ValueError("Gün sınırları bozuk.")
    ornekler = dizin / "ornekler"
    ornekler.mkdir(parents=True)
    with (dizin / "etiketler.csv").open("x", encoding="utf-8", newline="") as f:
        etiket = csv.writer(f, lineterminator="\n")
        etiket.writerow(["dosya_adi", "deger"])
        for no, i in enumerate(range(0, len(d.gecmis), 4), 1):
            ad = f"ornek_{no:03}.csv"
            with (ornekler / ad).open("x", encoding="utf-8", newline="") as dosya:
                w = csv.writer(dosya, lineterminator="\n")
                w.writerow(BASLIK)
                w.writerows((sn, *cift) for sn, cift in enumerate(d.gecmis[i]))
            etiket.writerow([ad, d.hedef[i, -1].item()])


def olc(yol, cikti, prova):
    if sha256(MODEL.read_bytes()).hexdigest() != OZET:
        raise ValueError("Dondurulan model değişmiş.")
    paket = paket_oku()
    bilgi = dogrula(yol)
    if prova:
        d = yukle(yol, "dogrulama")
    else:
        sayac = Counter(aday=0, kullanilan=0, eksik_saniye=0)
        d = matris(test_kayitlari(yol, sayac), sayac)
        if d.sayac["kullanilan"] != 1920:
            raise ValueError(f"Test eksik; puan üretilmedi: {d.sayac}")
    sabitler = kestirimler(paket, d.gecmis)
    rapor = degerlendir(d, sabitler, paket)
    rapor.update(kaynak=bilgi, model_sha256=OZET, bolum="dogrulama" if prova else "test")
    # Ana kümenin zaten üretilmiş tahminlerinden alt küme için beklenen puan.
    b = [basitler(g) for g in d.gecmis[::4]]
    kestirim = {k: np.array([v[k] for v in b]) for k in b[0]}
    kestirim[paket["aile"]] = np.array([s.rh30 for s in sabitler[::4]])
    rapor["juri"] = ozet(d.hedef[::4, -1], kestirim)
    metin = json.dumps(rapor, ensure_ascii=False, allow_nan=False, indent=2)
    (cikti / "olcum.json").write_text(metin + "\n", encoding="utf-8")
    alt_kume(d, cikti / "test-seti")
    print("Bölüm:", rapor["bolum"], "|", d.sayac, "| Tüm boşluk MAE:", rapor["tum_mae"])
    print("+30 s:", rapor["sonuclar"]["tum"])
    print("Alt küme:", rapor["juri"])
    print("Çıktı:", cikti)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mod = p.add_mutually_exclusive_group(required=True)
    mod.add_argument("--prova", action="store_true", help="Yalnız doğrulamada paket provası")
    mod.add_argument("--tek-sefer", action="store_true", help="Dondurma sonrası bağımsız test")
    p.add_argument("--veri")
    args = p.parse_args()
    yol = dosya_bul(args.veri)
    kok = Path(tempfile.gettempdir()) / "opencode" / "team1010-kayip-pencere"
    kok.mkdir(parents=True, exist_ok=True)
    if args.prova:
        cikti = Path(tempfile.mkdtemp(dir=kok, prefix="prova-"))
    else:
        cikti = kok / "bagimsiz-test"
        if (MODEL.parents[1] / "test-seti" / "etiketler.csv").exists() or cikti.exists():
            p.error("Bağımsız test zaten açılmış. Tekrar için yalnız jüri paketini kullanın.")
        cikti.mkdir()
    olc(yol, cikti, args.prova)


if __name__ == "__main__":
    main()
