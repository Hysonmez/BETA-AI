"""SANPO ve GOOSE için dengeli kare seçimi.

Kural: nadir sınıf içeren kareler öncelikli ve sık alınır; sıradan kareler zamanca seyreltilir
(ardışık, neredeyse aynı kareler veri setini şişirmesin).

Histogram şemaları (her biri 9 eleman, son eleman = 255 belirsiz):
  SANPO kareler.jsonl: ESKİ tarama (8 Aralık), eski 8 sınıflı şema:
      0 düz, 1 yumuşak, 2 gevşek, 3 su, 4 kenar, 5 çukur, 6 engel, 7 diğer, 8 belirsiz
  GOOSE kareler.jsonl: YENİ tarama (goose_1_etiket_tara.py), v3 şema:
      0 yaya, 1 araç yolu, 2 doğal, 3 su, 4 kenar, 5 çukur, 6 engel, 7 gökyüzü, 8 belirsiz
Seçim kuralları yalnızca su, kenar, doğal zemin ve belirsiz paylarını kullanır; bunlar
aşağıdaki erişim fonksiyonlarıyla her şemadan doğru okunur. Nihai istatistikler seçim
histogramlarından değil, yazılan maskelerden (sonlandir.py) hesaplanır.

Çıktı: secim_sanpo.jsonl, secim_goose.jsonl
"""
import json
import sys
from collections import defaultdict

import numpy as np

KOK = sys.argv[1]


def oran(r):
    h = np.array(r["hist"], float)
    assert len(h) == 9, len(h)
    return h / max(h.sum(), 1)


# her şema için: (su, kenar, doğal zemin, belirsiz) payları
def paylar_sanpo_eski(r):
    f = oran(r)
    return {"su": f[3], "kenar": f[4], "dogal": f[1] + f[2], "belirsiz": f[8]}


def paylar_v3(r):
    f = oran(r)
    return {"su": f[3], "kenar": f[4], "dogal": f[2], "belirsiz": f[8]}


def seyrelt(kareler, aralik, anahtar):
    """Sıralı kare listesinden en az `aralik` uzaklıkta olanları seçer."""
    out, son = [], -10**9
    for r in sorted(kareler, key=anahtar):
        if anahtar(r) - son >= aralik:
            out.append(r)
            son = anahtar(r)
    return out


def sanpo():
    R = [json.loads(line) for line in open(f"{KOK}/sanpo/kareler.jsonl")]
    gruplar = defaultdict(list)
    for r in R:
        gruplar[(r["oturum"], r["kamera"])].append(r)
    secilen = []
    for _, g in gruplar.items():
        su, kenar, dogal, diger = [], [], [], []
        for r in g:
            p = paylar_sanpo_eski(r)
            if p["belirsiz"] > 0.5:  # yarısından fazlası etiketsiz: alma
                continue
            if p["su"] > 0.002:
                su.append(r)
            elif p["kenar"] > 0.005:
                kenar.append(r)
            elif p["dogal"] > 0.03:
                dogal.append(r)
            else:
                diger.append(r)
        k = lambda r: r["kare"]  # noqa: E731
        secilen += su  # su çok nadir: hepsi (insan etiketli kareler zaten ~6 kare arayla)
        secilen += seyrelt(kenar, 12, k)  # ~0.8 sn
        secilen += seyrelt(dogal, 18, k)  # ~1.2 sn
        secilen += seyrelt(diger, 45, k)  # ~3 sn
    secilen.sort(key=lambda r: (r["oturum"], r["kamera"], r["kare"]))
    with open(f"{KOK}/secim_sanpo.jsonl", "w") as f:
        for r in secilen:
            f.write(json.dumps(r) + "\n")
    rapor("SANPO", R, secilen, paylar_sanpo_eski)


def goose():
    R = [json.loads(line) for line in open(f"{KOK}/goose/kareler.jsonl")]
    if "cakil_pay" not in R[0]:
        raise SystemExit("GOOSE kareler.jsonl eski taramadan; goose_1_etiket_tara.py yeniden çalıştırılmalı")
    secilen = []
    gruplar = defaultdict(list)
    for r in R:
        gruplar[r["sekans"]].append(r)
    for _, g in gruplar.items():
        nadir, cakil, diger = [], [], []
        for r in g:
            p = paylar_v3(r)
            if p["belirsiz"] > 0.5:
                continue
            if p["su"] > 0.001 or p["kenar"] > 0.003:
                nadir.append(r)
            elif r["cakil_pay"] > 0.03:
                cakil.append(r)
            else:
                diger.append(r)
        # su/kenar hepsi; çakıllı kareler sekans içinde ardışık, yarısı yeterli; kalan 1/6
        secilen += nadir + cakil[::2] + diger[::6]
    with open(f"{KOK}/secim_goose.jsonl", "w") as f:
        for r in secilen:
            f.write(json.dumps(r) + "\n")
    rapor("GOOSE", R, secilen, paylar_v3)


def rapor(ad, R, S, paylar):
    for etiket, X in (("tümü", R), ("seçilen", S)):
        P = [paylar(r) for r in X]
        print(f"{ad} {etiket}: {len(X)} kare")
        for anahtar, esik in (("su", 0.001), ("kenar", 0.001), ("dogal", 0.001)):
            print(f"   {anahtar:6s} içeren kare: {sum(p[anahtar] > esik for p in P):6d}   "
                  f"ort. pay %{np.mean([p[anahtar] for p in P]) * 100:.2f}")


if __name__ == "__main__":
    hangi = sys.argv[2:] or ["sanpo", "goose"]
    if "sanpo" in hangi:
        sanpo()
    if "goose" in hangi:
        goose()
