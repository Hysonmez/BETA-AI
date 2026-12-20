#!/usr/bin/env python3
"""Test setindeki hataları docs/hata-analizi.md'ye yazar (yalnız raporlama; ayar seçiminde kullanılmaz). Yalnız PC.

Teslimdeki ONNX'i CPU'da (float) çalıştırır; --tidl verilirse 8-bit tahminlerle karşılaştırır.
Örnek: $py training/analiz/hata_analizi.py --tidl ~/.cache/gagahertz/veri/sonuclar/<koşu>/tidl_emu/tahminler.csv
"""
import argparse
import collections
import csv
import sys
from pathlib import Path

import numpy as np

TAKIM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TAKIM / "src"))
import metrikler  # noqa: E402
from degerlendir import oturum_ac, softmax  # noqa: E402
from onisleme import girdi, wav_oku  # noqa: E402


def v(x, n=3):
    return f"{x:.{n}f}".replace(".", ",")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tidl", help="TIDL koşusunun tahminler.csv'si")
    p.add_argument("--cikti", default=str(TAKIM / "docs/hata-analizi.md"))
    a = p.parse_args()
    test = TAKIM / "test-seti"
    sinif = [s.strip() for s in (TAKIM / "model/siniflar.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    with open(test / "etiketler.csv", encoding="utf-8") as f:
        satir = list(csv.DictReader(f))
    y = np.array([sinif.index(r["sinif"]) for r in satir])
    oturum, _ = oturum_ac(TAKIM / "model", "cpu")
    giris = oturum.get_inputs()[0].name
    o = np.concatenate([softmax(oturum.run(None, {giris: girdi(wav_oku(test / "girdi" / r["dosya"]))})[0]) for r in satir])
    t, guven = o.argmax(1), o.max(1)
    dogru = t == y
    m = metrikler.hepsi(o, y)
    ilk3 = (np.argsort(-o, axis=1)[:, :3] == y[:, None]).any(1)
    with open(test / "kaynaklar.csv", encoding="utf-8") as f:
        dolgu = {r["dosya"]: float(r["doldurulan_sn"]) for r in csv.DictReader(f)}
    kisa = np.array([dolgu[r["dosya"]] > 0 for r in satir])
    cins = np.array([s.split()[0] for s in sinif])
    yanlis = ~dogru

    s = ["# Hata analizi", "",
         "`training/analiz/hata_analizi.py` üretir; elle düzenlemeyin. Teslimdeki öğrenci, ONNX float, PC CPU.",
         "Test sonuçları yalnız raporlanır, ayar seçiminde kullanılmadı.", "", "## Özet", "",
         f"- {len(y)} klip, {len(np.unique(y))} sınıf: makro AUC {v(m['makro_roc_auc'])}, top-1 {v(m['top1_dogruluk'])}, "
         f"top-3 {v(ilk3.mean())}, makro F1 {v(m['makro_f1'])}.",
         f"- Yanlış {yanlis.sum()} klibin {int((yanlis & ilk3).sum())}'inde doğru tür ilk 3'te; "
         f"{int((yanlis & (cins[t] == cins[y])).sum())}'inde tahmin aynı cinsten.",
         f"- `kus_yok` denen kuş klibi: {int((yanlis & (t == len(sinif) - 1)).sum())}; kuş denen `kus_yok` klibi: "
         f"{int((yanlis & (y == len(sinif) - 1)).sum())} / {int((y == len(sinif) - 1).sum())}."]
    if kisa.any():
        s.append(f"- 5 sn'den kısa (sıfırla doldurulmuş) {kisa.sum()} klipte top-1 {v(dogru[kisa].mean())}, "
                 f"diğerlerinde {v(dogru[~kisa].mean())}.")
    if a.tidl:
        with open(a.tidl, encoding="utf-8") as f:
            q = {r["dosya"]: r["tahmin"] for r in csv.DictReader(f)}
        if set(q) != {r["dosya"] for r in satir}:
            sys.exit("--tidl başka bir test setinden")
        q = np.array([sinif.index(q[r["dosya"]]) for r in satir])
        s.append(f"- TIDL 8-bit (PC emülasyonu) ile float tahmini {int((q != t).sum())} klipte farklı: "
                 f"{int((dogru & (q != y)).sum())} klip bozuldu, {int((yanlis & (q == y)).sum())} klip düzeldi.")
    s += ["", "## Güven eşiği", "", "Canlı kullanımda düşük olasılıklı tahminler elenebilir:", "",
          "| En az olasılık | Kalan klip | Kalanlarda top-1 |", "| ---: | ---: | ---: |"]
    for e in (0.0, 0.3, 0.5, 0.7, 0.9):
        k = guven >= e
        if k.any():
            s.append(f"| {v(e, 1)} | {k.sum()} (%{100 * k.mean():.0f}) | {v(dogru[k].mean())} |")
    s += ["", "## En sık karışan çiftler", "", "| Gerçek | Tahmin | Klip |", "| --- | --- | ---: |"]
    cift = collections.Counter((sinif[b], sinif[c]) for b, c in zip(y[yanlis], t[yanlis]))
    for (b, c), n in sorted(cift.items(), key=lambda z: (-z[1], z[0])):
        if n >= 2:
            s.append(f"| {b} | {c} | {n} |")
    s += ["", "## Sınıf bazında", "", "Duyarlılığa göre artan sırada. 5'ten az klipli sınıflarda sayılar gürültülüdür.", "",
          "| Sınıf | Klip | Duyarlılık | Kesinlik | AUC | En sık yanlış tahmin |", "| --- | ---: | ---: | ---: | ---: | --- |"]
    bilgi = []
    for c in np.unique(y):
        g, h = y == c, t == c
        y_t = collections.Counter(sinif[i] for i in t[g & yanlis]).most_common(1)
        bilgi.append((dogru[g].mean(), sinif[c], f"| {sinif[c]} | {g.sum()} | {v(dogru[g].mean(), 2)} | "
                      f"{v(dogru[h].mean(), 2) if h.any() else '—'} | {v(metrikler.roc_auc(o[:, c], g))} | "
                      f"{f'{y_t[0][0]} ({y_t[0][1]})' if y_t else '—'} |"))
    s += [b[2] for b in sorted(bilgi)]
    Path(a.cikti).write_text("\n".join(s) + "\n", encoding="utf-8")
    print("\n".join(s[:16]))


if __name__ == "__main__":
    main()
