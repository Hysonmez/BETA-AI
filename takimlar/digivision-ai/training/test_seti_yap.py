"""Yarışma biçiminde test-seti/ üretir: yalnız eğitim/doğrulamaya HİÇ benzemeyen videolardan.

Video düzeyindeki bölme (veri_hazirla.py) tek başına yetmedi: denetimde (sizinti_denetle.py) bazı
test karelerinin eğitimde neredeyse aynı kopyası çıktı. Nedenleri: aynı videonun "ad (1)" kopyası,
farklı stok koduyla satılan aynı çekim, tek tek numaralanmış komşu kareler. Bu yüzden bir test
video grubu, aşağıdakilerden BİRİ bile varsa tümüyle dışlanır:
  1. herhangi bir karesinin eğitim/doğrulamadaki en yakın görüntüye dHash uzaklığı <= --esik bit (256 bitte),
  2. adı " (n)" eki atılınca eğitim/doğrulamadaki bir grupla aynı,
  3. dosya adındaki sayılar atılınca eğitim/doğrulamadaki bir dosya adıyla aynı (numaralı kare dizileri).
Kalan gruplardan sırayla (her turda grup başına bir kare, video içinde eşit aralıklı) --adet kare seçilir.
Çıktı: siniflar.txt, goruntuler/ornek_XXXX.jpg, etiketler/ornek_XXXX.txt, kaynak.csv (+ en yakın uzaklık)
"""
import argparse
import csv
import os
import random
import re
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sizinti_denetle import dhash, hamming  # noqa: E402


def ad_kok(g):
    return re.sub(r'\s*\(\d+\)\s*$', '', g).strip()


def rakamsiz(yol):
    st = os.path.splitext(os.path.basename(yol))[0]
    return re.sub(r'\s*\(\d+\)', '', re.sub(r'\d+', '#', st)).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--veri', required=True)
    ap.add_argument('--cikti', required=True)
    ap.add_argument('--adet', type=int, default=400)
    ap.add_argument('--esik', type=int, default=36)
    ap.add_argument('--isci', type=int, default=6)
    a = ap.parse_args()
    satirlar = list(csv.DictReader(open(f'{a.veri}/bolme.csv')))
    var = set(os.listdir(f'{a.veri}/images/test'))
    test = [r for r in satirlar if r['bolme'] == 'test' and r['ad'] + '.jpg' in var]
    egitim_yol = [f'{a.veri}/images/{b}/{f}' for b in ('train', 'val') for f in sorted(os.listdir(f'{a.veri}/images/{b}'))]
    onbellek = f'{a.veri}/dhash_egitim_dogrulama.npz'  # eğitim+doğrulama parmak izleri (yeniden hesaplamamak için)
    if os.path.exists(onbellek) and list(np.load(onbellek)['yol']) == egitim_yol:
        E = np.load(onbellek)['E']
    else:
        with ProcessPoolExecutor(a.isci) as ex:
            E = np.stack(list(ex.map(dhash, egitim_yol, chunksize=64)))
        np.savez(onbellek, E=E, yol=np.array(egitim_yol))
    with ProcessPoolExecutor(a.isci) as ex:
        T = np.stack(list(ex.map(dhash, [f"{a.veri}/images/test/{r['ad']}.jpg" for r in test], chunksize=32)))
    uzak = {r['ad']: int(hamming(t, E).min()) for r, t in zip(test, T)}
    eg = [r for r in satirlar if r['bolme'] in ('train', 'val')]
    eg_kok = {ad_kok(r['video_grubu']) for r in eg}
    eg_rakamsiz = {rakamsiz(r['kaynak_dosya']) for r in eg}
    gruplar = defaultdict(list)
    for r in test:
        gruplar[r['video_grubu']].append(r)
    temiz = {}
    for g, k in gruplar.items():
        if min(uzak[r['ad']] for r in k) <= a.esik or ad_kok(g) in eg_kok or \
                any(rakamsiz(r['kaynak_dosya']) in eg_rakamsiz for r in k):
            continue
        temiz[g] = sorted(k, key=lambda r: r['ad'])
    # sırayla seçim: her turda her gruptan bir kare (video içinde eşit aralıklı sıra)
    def sira(k):  # önce video boyunca eşit aralıklı en çok 6 kare, sonra kalanlar
        n = len(k)
        idx = list(dict.fromkeys(np.linspace(0, n - 1, min(n, 6)).round().astype(int).tolist()))
        return [k[i] for i in idx + [i for i in range(n) if i not in idx]]
    kuyruk = {g: sira(k) for g, k in sorted(temiz.items())}
    secim, tur = [], 0
    while len(secim) < a.adet and any(len(v) > tur for v in kuyruk.values()):
        for g in sorted(kuyruk):
            if tur < len(kuyruk[g]) and len(secim) < a.adet:
                secim.append(kuyruk[g][tur])
        tur += 1
    random.Random(2026).shuffle(secim)
    secim = sorted(secim, key=lambda r: (r['video_grubu'], r['ad']))
    if os.path.isdir(a.cikti):
        shutil.rmtree(a.cikti)
    os.makedirs(f'{a.cikti}/goruntuler'); os.makedirs(f'{a.cikti}/etiketler')
    with open(f'{a.cikti}/siniflar.txt', 'w') as f:
        f.write('tasit\ninsan\n')
    with open(f'{a.cikti}/kaynak.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['ornek', 'video_grubu', 'kaynak_dosya', 'egitime_en_yakin_dhash'])
        for i, r in enumerate(secim, 1):
            ad = f'ornek_{i:04d}'
            shutil.copy(f"{a.veri}/images/test/{r['ad']}.jpg", f'{a.cikti}/goruntuler/{ad}.jpg')
            shutil.copy(f"{a.veri}/labels/test/{r['ad']}.txt", f'{a.cikti}/etiketler/{ad}.txt')
            w.writerow([ad, r['video_grubu'], r['kaynak_dosya'], uzak[r['ad']]])
    print(f'test bölmesi {len(gruplar)} grup; temiz {len(temiz)} grup; seçilen {len(secim)} kare, '
          f'{len({r["video_grubu"] for r in secim})} video; en yakın uzaklık min {min(uzak[r["ad"]] for r in secim)} -> {a.cikti}')


if __name__ == '__main__':
    main()
