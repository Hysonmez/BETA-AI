"""Kayıtları hasar haritalarıyla eşleştirir, veri seti istatistiğini çıkarır ve test-seti/ klasörünü kurar.

Beklenen düzen:
    veri/hasar_haritalari/panel{N}.csv   6 x 6 kodlar (S/D/B/?)
    veri/kayitlar/panel{N}/p{N}_{satir}{sutun}_{vurus}.wav

    python egitim/etiketle.py --veri veri --test-panel 6
"""
import argparse
import csv
import os
import shutil
import sys
from collections import Counter

K = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(K, "..", "src"))
from veri import SINIFLAR, coz, harita_oku  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", default=os.path.join(K, "..", "veri"))
    ap.add_argument("--test-panel", type=int, help="Bu panelin kayıtları test-seti/ klasörüne kopyalanır")
    ap.add_argument("--test-seti", default=os.path.join(K, "..", "test-seti"))
    a = ap.parse_args()

    haritalar, satirlar, belirsiz, tanimsiz = {}, [], 0, 0
    for kok, _, dosyalar in os.walk(os.path.join(a.veri, "kayitlar")):
        for d in sorted(dosyalar):
            bilgi = coz(d)
            if not bilgi:
                tanimsiz += 1
                continue
            p, r, c, v = bilgi
            if p not in haritalar:
                haritalar[p] = harita_oku(os.path.join(a.veri, "hasar_haritalari", f"panel{p}.csv"))
            et = int(haritalar[p][r, c])
            if et < 0:
                belirsiz += 1
                continue
            yol = os.path.relpath(os.path.join(kok, d), a.veri).replace("\\", "/")
            satirlar.append({"dosya": yol, "panel": p, "satir": r, "sutun": c, "vurus": v, "etiket": et})

    if not satirlar:
        sys.exit("Hiç kayıt bulunamadı.")
    with open(os.path.join(a.veri, "etiketler.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        w.writeheader()
        w.writerows(satirlar)

    # Veri seti istatistiği (README'ye kopyalanır)
    sayim = Counter((s["panel"], s["etiket"]) for s in satirlar)
    paneller = sorted({s["panel"] for s in satirlar})
    md = ["| Panel | " + " | ".join(SINIFLAR) + " | Toplam |", "|---" * (len(SINIFLAR) + 2) + "|"]
    for p in paneller:
        say = [sayim[(p, c)] for c in range(len(SINIFLAR))]
        md.append(f"| {p}{' (test)' if p == a.test_panel else ''} | " + " | ".join(map(str, say)) + f" | {sum(say)} |")
    top = [sum(sayim[(p, c)] for p in paneller) for c in range(len(SINIFLAR))]
    md.append("| **Toplam** | " + " | ".join(map(str, top)) + f" | **{sum(top)}** |")
    md.append(f"\nBelirsiz (hasar sınırı) olduğu için çıkarılan kayıt: {belirsiz}. Adı kurala uymayan dosya: {tanimsiz}.")
    with open(os.path.join(a.veri, "istatistik.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))

    if a.test_panel is not None:
        test = [s for s in satirlar if s["panel"] == a.test_panel]
        if not test:
            sys.exit(f"Panel {a.test_panel} için kayıt yok.")
        os.makedirs(a.test_seti, exist_ok=True)
        for eski in os.listdir(a.test_seti):
            if eski.lower().endswith(".wav") or eski in ("etiketler.csv", "hasar_haritasi.csv", "SENTETIK.txt"):
                os.remove(os.path.join(a.test_seti, eski))
        for s in test:
            shutil.copy2(os.path.join(a.veri, s["dosya"]), a.test_seti)
        with open(os.path.join(a.test_seti, "etiketler.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["dosya", "panel", "satir", "sutun", "vurus", "etiket"])
            w.writeheader()
            w.writerows([{**s, "dosya": os.path.basename(s["dosya"])} for s in test])
        shutil.copy2(os.path.join(a.veri, "hasar_haritalari", f"panel{a.test_panel}.csv"),
                     os.path.join(a.test_seti, "hasar_haritasi.csv"))
        print(f"test-seti: {len(test)} kayıt -> {os.path.abspath(a.test_seti)}")


if __name__ == "__main__":
    main()
