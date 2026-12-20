"""Listelenen kareleri veri setinden çıkarır ve nedenini kaydeder.

Kullanım: python cikar.py <cikti> <liste.tsv>
liste.tsv satırı: <bolum>\t<ad>\t<neden>
Silinen dosyalar: images, masks, masks_kaynak, depth. Kayıt dosyalarından da düşülür.
Çıkarılanlar <cikti>/meta/cikarilanlar.csv dosyasına eklenir (şeffaflık için).
"""
import csv
import glob
import json
import os
import sys

CIKTI, LISTE = sys.argv[1], sys.argv[2]
cikar = {}
for line in open(LISTE):
    if line.strip():
        b, ad, neden = line.rstrip("\n").split("\t")
        cikar[(b, ad)] = neden

silinen = 0
for (b, ad) in cikar:
    for p in (f"images/{b}/{ad}.jpg", f"masks/{b}/{ad}.png", f"masks_kaynak/{b}/{ad}.png", f"depth/{b}/{ad}.png"):
        if os.path.exists(f"{CIKTI}/{p}"):
            os.remove(f"{CIKTI}/{p}")
            silinen += 1

dusulen = 0
kaynaklar = {}
for f in glob.glob(f"{CIKTI}/meta/kayitlar_*.jsonl"):
    kalan = []
    for line in open(f):
        k = json.loads(line)
        if (k["bolum"], k["ad"]) in cikar:
            dusulen += 1
            kaynaklar[(k["bolum"], k["ad"])] = k["kaynak"]
        else:
            kalan.append(line)
    open(f + ".tmp", "w").writelines(kalan)
    os.replace(f + ".tmp", f)

yol = f"{CIKTI}/meta/cikarilanlar.csv"
yeni = not os.path.exists(yol)
with open(yol, "a", newline="") as fh:
    w = csv.writer(fh)
    if yeni:
        w.writerow(["ad", "bolum", "kaynak", "neden"])
    for (b, ad), neden in sorted(cikar.items()):
        w.writerow([ad, b, kaynaklar.get((b, ad), "?"), neden])

print(f"listede {len(cikar)} kare, kayıttan düşülen {dusulen}, silinen dosya {silinen}")
if dusulen != len(cikar):
    sys.exit("UYARI: listedeki bazı kareler kayıtlarda yoktu")
