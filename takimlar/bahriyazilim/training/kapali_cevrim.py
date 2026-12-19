"""Kapalı çevrim kavram kanıtı: sanal pompa seviyeyi gerçekten düşürürse kamera kaybı ne yapar?

Kullanım: python -I -B kapali_cevrim.py <takim_klasoru> <cikti.json>
Kütle dengesi (cm/sn): dh/dt = giriş - pompa*açık. Görüntü ida.pixels ile aynı çizimle seviyeden üretilir.
Pompa kapasitesi 1,2 cm/sn, girişler takımın senaryo hızları. Kamera, pompa ilk çalıştıktan 1 sn sonra
6 sn kaybolur. Bu bir fizik doğrulaması değil, karar mantığının kapalı çevrimde sınanmasıdır.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT/'src'))
from aqua import Detector  # noqa: E402
from dogrulama import BoundaryTracker  # noqa: E402
sys.path.insert(0, str(ROOT/'training'))
from pompa_deney import HoldPump
from pompa import Pump  # noqa: E402

Y, X = np.mgrid[:192, :160]
BG = np.repeat((210 + X//20 + Y//30)[:, :, None], 3, axis=2)


def render(cm, t):
    line = 192 - 12*min(cm, 15.5) + np.sin(t+X*.07)
    im = BG.copy()
    im[Y >= line] -= [90, 43, 19]
    im[abs(Y-line) < 1] -= 19
    im[:, 120:131] += 11
    return im.astype(np.uint8)


def run(det, inflow, pump_rate=1.2, loss=6.0, secs=90, factory=Pump):
    h, tr, pump = 3.2, BoundaryTracker(12), factory()
    start = None
    hist = []
    for i in range(secs*5):
        t = i/5
        lost = start is not None and start+1 <= t < start+1+loss
        obs = (None, 0., 'Görüntü yok') if lost else det.measure(render(h, t), 16)
        w = tr.update(t, *obs)
        if lost:
            w.update(cm=None, state='unseen', eta=None)
        p = pump.update(w, 12)
        on = p['durum'] == 'çalışıyor'
        if on and start is None:
            start = t
        h = max(0., h + .2*(inflow*(t >= 3) - pump_rate*on))
        hist.append((t, h, on, lost))
    hs = np.array([x[1] for x in hist])
    return dict(en_yuksek_cm=round(float(hs.max()), 2), esik_ustu_sn=round(float((hs >= 12).sum()*.2), 1),
                kayipta_pompa_acik_sn=round(sum(.2 for x in hist if x[3] and x[2]), 1),
                pompa_ilk_sn=start, son_seviye_cm=round(float(hs[-1]), 2))


def main():
    det = Detector('cpu')
    out = {}
    for name, q in (('sizinti', .19), ('birlikte', .53), ('baskin', .81)):
        out[name] = dict(askiya_al=run(det,q), deney_10sn=run(det,q,factory=HoldPump))
        print(name, out[name], flush=True)
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1, ensure_ascii=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
