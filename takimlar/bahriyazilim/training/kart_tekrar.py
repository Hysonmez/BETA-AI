"""Reproducible serial runs. Fail on fallback or a missing field trace."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from ayarlar import VERSION



def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def trace(path):
    with path.open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 349 or len({r['t'] for r in rows}) != len(rows):
        raise ValueError('Eksik veya yinelenen gerçek ölçüm')
    return rows


def run(engine, folder):
    folder.mkdir()
    env = dict(os.environ, AQUA_DONGU='0', AQUA_MOTOR=engine, AQUA_STRICT='1', CIKTI_DIZINI=str(folder),
               TEST_SETI=str(ROOT/'test-seti'))
    with (folder/'gunluk.txt').open('w') as log:
        subprocess.run(['bash','degerlendir.sh'], cwd=ROOT, env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    main = load(folder/'sonuc.json')
    meta = load(folder/'ortam.json')
    field = load(folder/'gercek/saha.json')
    extra = main['ek_metrikler']
    if any(m['surum'] != VERSION or m['dongu_tahmini'] is not False for m in (meta,field)):
        raise RuntimeError('Sürüm veya tahmin modu farklı')
    if (meta['motor'] != engine or field['motor'] != engine or
            main['ornek_sayisi'] != 500 or extra['tidl_yedek_cpu'] or
            (engine == 'tidl8' and extra['tidl_dogrulanan_cagri'] != 500)):
        raise RuntimeError('Motor veya çağrı denetimi başarısız')
    path = folder/'gercek/v57.csv'
    trace(path)
    return dict(mae_cm=extra["mae_cm"], p95_cm=extra["p95_hata_cm"], ort_ms=main['gecikme_ort_ms'], p95_ms=main['gecikme_p95_ms'],
                isabet=extra['isabet'], gorunur=extra['gorunur'],
                sahte=extra['susuz_sahte_olcum'], erken=extra['erken_uyari'],
                yanlis=extra['yanlis'], gercek=field['yontemler']['v57'],
                iz=sha256(path.read_bytes()).hexdigest())


def compare(a,b):
    if [r['t'] for r in a] != [r['t'] for r in b]:
        raise ValueError('Zaman eksenleri eşleşmiyor')
    errors = [abs(float(x['cm'])-float(y['cm'])) for x,y in zip(a,b) if x['cm'] and y['cm']]
    return dict(ortak_okuma=len(errors), maks_fark_cm=round(max(errors),4) if errors else None,
                tek_motor_okudu=sum(bool(x['cm']) != bool(y['cm']) for x,y in zip(a,b)),
                durum_farki=sum(x['durum'] != y['durum'] for x,y in zip(a,b)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--motor', choices=('cpu','tidl8','ikisi'), default='cpu')
    p.add_argument('--tur', type=int, choices=range(1,11), default=3)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    engines = ['cpu','tidl8'] if args.motor=='ikisi' else [args.motor]
    report = dict(surum=VERSION, dongu_tahmini=False, platform=platform.system(), mimari=platform.machine(),
                  dosyalar_sha256=sha256((ROOT/'dosyalar.sha256').read_bytes()).hexdigest(),
                  turlar={key:[] for key in engines}, medyan_ms={}, ayni_iz={}, kiyas=[])
    for i in range(args.tur):
        paths = {}
        for eng in (engines if i%2==0 else engines[::-1]):
            dest = out/f'{eng}-{i+1}'
            result = run(eng,dest)
            paths[eng] = dest/'gercek/v57.csv'
            report['turlar'][eng].append(result)
            print(eng,i+1,result['isabet'],result['gercek']['isabet_05cm'],
                  round(result['ort_ms'],3),'ms',flush=True)
        if len(paths)==2:
            report['kiyas'].append(compare(trace(paths['cpu']),trace(paths['tidl8'])))
        for eng, rows in report['turlar'].items():
            report['medyan_ms'][eng] = median(r['ort_ms'] for r in rows)
            report['ayni_iz'][eng] = len({r['iz'] for r in rows})==1 if len(rows)>1 else None
        (out/'ozet.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(out/'ozet.json')
