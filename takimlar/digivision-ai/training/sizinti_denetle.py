"""Test seti sızıntı denetimi: test görüntüleri eğitim/doğrulama görüntülerine benziyor mu?

1. Video grubu: test-seti/kaynak.csv'deki grupların hiçbiri eğitim/doğrulama bölmesinde olmamalı (bolme.csv).
2. Görsel parmak izi: her görüntünün 16x16 fark özeti (dHash, 256 bit). Her test görüntüsü için
   eğitim+doğrulamadaki EN YAKIN görüntünün Hamming uzaklığı bulunur. Aynı videonun komşu kareleri
   tipik olarak < 20 bit; bağımsız sahneler > 60 bit.
Kullanım: python sizinti_denetle.py <veri_hazir> <test-seti> [--kendi-icinde-ornek 200]
"""
import argparse, csv, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image


def dhash(yol, n=16):
    with Image.open(yol) as im:
        g = np.asarray(im.convert('L').resize((n + 1, n), Image.BILINEAR), np.int16)
    return np.packbits((g[:, 1:] > g[:, :-1]).ravel())


def hamming(a, B):
    return np.unpackbits(np.bitwise_xor(B, a[None]), axis=1).sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('veri'); ap.add_argument('test_seti')
    ap.add_argument('--isci', type=int, default=4)
    a = ap.parse_args()
    bolme = {r['video_grubu']: r['bolme'] for r in csv.DictReader(open(f'{a.veri}/bolme.csv'))}
    test_gruplar = {r['video_grubu'] for r in csv.DictReader(open(f'{a.test_seti}/kaynak.csv'))}
    kesisim = [g for g in test_gruplar if bolme.get(g) in ('train', 'val')]
    print(f'test video grubu: {len(test_gruplar)}; eğitim/doğrulamada da olan: {len(kesisim)}')
    egitim = [f'{a.veri}/images/{b}/{f}' for b in ('train', 'val') for f in sorted(os.listdir(f'{a.veri}/images/{b}'))]
    testler = [f'{a.test_seti}/goruntuler/{f}' for f in sorted(os.listdir(f'{a.test_seti}/goruntuler'))]
    onbellek = f'{a.veri}/dhash_egitim_dogrulama.npz'
    with ProcessPoolExecutor(a.isci) as ex:
        if os.path.exists(onbellek) and list(np.load(onbellek)['yol']) == egitim:
            E = np.load(onbellek)['E']
        else:
            E = np.stack(list(ex.map(dhash, egitim, chunksize=64)))
        T = np.stack(list(ex.map(dhash, testler, chunksize=16)))
    en_yakin = np.array([hamming(t, E).min() for t in T])
    # karşılaştırma ölçeği: eğitimdeki komşu kareler (aynı video) ne kadar yakın?
    rng = np.random.default_rng(0)
    secim = rng.choice(len(E), 300, replace=False)
    ic = np.array([np.sort(hamming(E[i], E))[1] for i in secim])
    print(f'test -> eğitim/doğrulama en yakın uzaklık (bit/256): min {en_yakin.min()}, %5 {np.percentile(en_yakin, 5):.0f}, '
          f'ortanca {np.median(en_yakin):.0f}; <=20 bit olan test görüntüsü: {(en_yakin <= 20).sum()}')
    print(f'karşılaştırma: eğitim içinde (aynı videonun komşu kareleri dahil) en yakın: ortanca {np.median(ic):.0f}, '
          f'%95 {np.percentile(ic, 95):.0f}')


if __name__ == '__main__':
    main()
