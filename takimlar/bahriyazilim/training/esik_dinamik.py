"""Eşik bildirimi karşı testleri: plato 11,9/12,0/12,1 cm, dalga, kare kaybı, zaman sarsıntısı.

Kullanım: python -I -B esik_dinamik.py <takim_klasoru> <cikti.json>
Görüntüler goruntu_egilim.rgb ile üretilir (16 cm alan, 12 cm eşik). Eşik değiştirilmez.
Ölçülen:
  esik_sn        ilk 'limit' durumu
  gecikme_sn     esik_sn - gerçek (ortalama seviye) geçiş zamanı
  yanlis_esik    plato < 12 iken 'limit' (dalga tepesi dahil)
  esik_tutma     geçişten sonra gözlenen karelerin 'limit' oranı (kayıpta alarm sürekliliği)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(1, str(ROOT/'training'))
from goruntu_egilim import rgb  # noqa: E402
from aqua import Detector  # noqa: E402
from dogrulama import BoundaryTracker  # noqa: E402

DET = Detector('cpu')


def level_fn(plateau, rate):
    start = 6.0  # 6 sn sabit, sonra doğrusal yükseliş, platoda kal
    base = plateau - 4.0
    return lambda t: base + min(4.0, max(0., t-start)*rate)


def run(plateau, rate, wave, drop, jitter, seed=0):
    rng = np.random.default_rng(seed)
    f = level_fn(plateau, rate)
    cross = None if plateau < 12 else 6.0 + (12-(plateau-4.0))/rate
    tr = BoundaryTracker(12)
    tr.forecast_cycles = False
    end = 6.0 + 4.0/rate + 15
    first = None
    after = []
    for i in range(int(end*5)):
        t = i/5
        if drop == 'rastgele20' and rng.random() < .2:
            continue
        if drop == 'patlama2sn' and cross is not None and cross+.5 <= t < cross+2.5:
            continue
        if drop == 'patlama1sn' and cross is not None and cross+.5 <= t < cross+1.5:
            continue
        ts = t + (rng.uniform(-.06, .06) if jitter else 0.)
        ts = max(ts, 0.)
        r = tr.update(ts, *DET.measure(rgb(t, f(t), wave), 16))
        if first is None and r['state'] == 'limit':
            first = round(t, 2)
        if cross is not None and t >= cross+.5:
            after.append(r['state'] == 'limit')
    return dict(gercek_gecis_sn=None if cross is None else round(cross, 2), esik_sn=first,
                gecikme_sn=None if (first is None or cross is None) else round(first-cross, 2),
                yanlis_esik=bool(cross is None and first is not None),
                esik_tutma=None if not after else round(float(np.mean(after)), 3))


def main():
    out = {}
    for plateau in (11.9, 12.0, 12.1):
        for rate in (.05, .3):
            for wave in (False, True):
                for drop in ('yok', 'rastgele20', 'patlama1sn', 'patlama2sn'):
                    for jitter in (False, True):
                        if drop != 'yok' and jitter:
                            continue
                        key = f'{plateau}|{rate}|{"dalga" if wave else "duz"}|{drop}|{"sarsinti" if jitter else "-"}'
                        out[key] = run(plateau, rate, wave, drop, jitter)
                        print(key, out[key], flush=True)
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1, ensure_ascii=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
