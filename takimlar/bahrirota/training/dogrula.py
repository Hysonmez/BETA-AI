"""Compare manually read ruler observations with nearest video readings (seconds, cm)."""
import argparse
import csv
from bisect import bisect_left
import json
import math
from statistics import fmean


def number(value):
    n = float(value)
    if not math.isfinite(n) or n < 0:
        raise ValueError('Negatif veya geçersiz değer')
    return n


def compare(rows, refs, tolerance=.16):
    times = [number(r['zaman_sn']) for r in rows]
    if any(a>b for a,b in zip(times,times[1:])) or any(r['kaynak']!='file' for r in rows):
        raise ValueError('Tek, zaman sıralı bir video CSV kaydı gerekli')
    errors, used, previous = [], set(), -1
    for ref in refs:
        t = number(ref['zaman_sn'])
        v = number(ref['cetvel_cm'])
        if t<=previous:
            raise ValueError('Referans zamanları artan sırada olmalı')
        previous = t
        j = bisect_left(times,t)
        idx = [i for i in (j-1,j) if 0<=i<len(rows)]
        if not idx:
            continue
        k = min(idx,key=lambda i:abs(t-times[i]))
        if k in used or abs(times[k]-t)>tolerance or rows[k]['seviye_cm']=='':
            continue
        used.add(k)
        errors.append(abs(v-number(rows[k]['seviye_cm'])))
    return dict(referans=len(refs),eslesen=len(errors),eksik=len(refs)-len(errors),
                mae_cm=round(fmean(errors),4) if errors else None,
                en_buyuk_hata_cm=round(max(errors),4) if errors else None)


def read(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('video_csv')
    p.add_argument('cetvel_csv')
    args=p.parse_args()
    print(json.dumps(compare(read(args.video_csv),read(args.cetvel_csv)),indent=2))
