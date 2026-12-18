"""A3 kısa kesitinde AQUA-Net katkısının ablasyonu (inceleme betiği, takım kodunu değiştirmez).

Kullanım: python -I -B ablasyon_a3.py <takim_klasoru> <cikti.json>

Dört kol aynı kareler, aynı kırpım, aynı izleyiciyle çalışır:
  ag_acik     : V5.7 (BandSurface) + AQUA-Net (takımın varsayılanı)
  ag_kapali   : V5.7 + sıfır logit (takımın NoVote ablasyonu)
  yalniz_ag   : V5.7, optik ışık/doku ipuçları sıfır, yalnız CNN oyu (+ referans farkı maskesi)
  karistir    : V5.7 + AQUA-Net, ama logitler rastgele başka bir kareden (yanlış ağ çıktısı)
Ayrıca 'bos_kap_v42' (EmptyReference: CNN tek konumlayıcı) ve 'standart' (referanssız yarışma yolu)
gerçek kesitte ölçülür. Her kol saha_stres.py bozulmalarıyla tekrarlanır.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(1, str(ROOT/'training'))

import yuzey  # noqa: E402
from saha import load, predict, metrics, NoVote, CNN  # noqa: E402
from saha_stres import perturb  # noqa: E402
from referans import EmptyReference, ReferenceError  # noqa: E402
from takip import Tracker  # noqa: E402
from dogrulama import BoundaryTracker  # noqa: E402
from aqua import Detector  # noqa: E402

FOLDER = ROOT/'test-seti'/'gercek'
LABELS = json.loads((FOLDER/'cetvel.json').read_text(encoding='utf-8'))
_original = yuzey.DryView.evidence


def cnn_only(self, g, logits):
    cues = _original(self, g, logits)
    if cues is None:
        return None
    score, light, texture, cnn = cues
    # Optik ışık/doku katkısını kaldır. CNN oyu ve referans farkı (changed) kalır.
    score = 12*cnn
    score[:8] = score[-14:] = 0
    return score, light*0, texture*0, cnn


class Shuffled:
    """Gerçek ağ, fakat çıktı başka bir zaman damgasındaki kareden geliyor."""
    def __init__(self, net, seed=0):
        self.net = net
        self.mode = 'karistir'
        self.calls = 0
        self.rng = np.random.default_rng(seed)
        self.bank = []

    def infer(self, x):
        self.calls += 1
        z = self.net.infer(x)
        self.bank.append(z)
        return self.bank[int(self.rng.integers(len(self.bank)))]


def signed(rows):
    values = {r['t']: r['cm'] for r in rows}
    e = [values[t]-y for t, y in LABELS['cm'] if values.get(t) is not None]
    return round(float(np.mean(e)), 4) if e else None


def summarize(rows):
    m = metrics(rows, LABELS, 15.)
    keep = ('okuma', 'etikette_okuma', 'isabet_05cm', 'isabet_03cm', 'mae_cm', 'p95_cm',
            'ilk_on_uyari_sn', 'ilk_esik_sn', 'duraklamada_uyari')
    out = {k: m[k] for k in keep}
    out['isaretli_sapma_cm'] = signed(rows)
    return out


def arm(clip, net, name):
    if name == 'ag_acik':
        return predict(clip, net, 'v57')
    if name == 'ag_kapali':
        return predict(clip, NoVote(), 'v57')
    if name == 'karistir':
        return predict(clip, Shuffled(net), 'v57')
    if name == 'yalniz_ag':
        yuzey.DryView.evidence = cnn_only
        try:
            return predict(clip, net, 'v57')
        finally:
            yuzey.DryView.evidence = _original
    raise ValueError(name)


def empty_reference(clip, net, zero=False):
    images, times, span, limit = clip
    ref = EmptyReference()
    tr = Tracker(limit)
    tr.forecast_cycles = False
    rows = []
    for im, t in zip(images, times):
        t = float(t)
        if not ref.ready:
            try:
                ref.add(im, t)
            except ReferenceError:
                ref = EmptyReference()
            continue
        if zero:
            from girdi import tensor
            x = tensor(im)
            obs = ref.locate(x, np.zeros((1, 1, 192, 10), np.float32), span)
            ref.last = t
        else:
            obs = ref.measure(net, im, span, t)
        r = tr.update(t, *obs)
        rows.append(dict(t=t, cm=r['cm'], durum=r['state'], tahmin_sn=r['eta'], duzeltme_px=0))
    return rows


def standard(clip, det):
    images, times, span, limit = clip
    tr = BoundaryTracker(limit)
    tr.forecast_cycles = False
    rows = []
    for im, t in zip(images, times):
        t = float(t)
        if t < 1.0:
            continue  # aynı ölçüm kareleri
        r = tr.update(t, *det.measure(im, span))
        rows.append(dict(t=t, cm=r['cm'], durum=r['state'], tahmin_sn=r['eta'], duzeltme_px=0))
    return rows


def main():
    os.environ['AQUA_DONGU'] = '0'
    out = Path(sys.argv[2])
    net = CNN('cpu')
    base = load(FOLDER/'a3k.npz')
    report = {}
    for case in ('normal', 'isik+', 'isik-', 'y+', 'y-', 'kayip', 'bulanık'):
        clip = perturb(base, case)
        report[case] = {}
        for name in ('ag_acik', 'ag_kapali', 'yalniz_ag', 'karistir'):
            report[case][name] = summarize(arm(clip, net, name))
            print(case, name, report[case][name], flush=True)
    clip = perturb(base, 'normal')
    report['bos_kap_v42'] = dict(ag_acik=summarize(empty_reference(clip, net)),
                                 ag_kapali=summarize(empty_reference(clip, net, zero=True)))
    print('bos_kap_v42', report['bos_kap_v42'], flush=True)
    report['standart_referanssiz'] = dict(ag_acik=summarize(standard(clip, Detector('cpu'))),
                                          kenar=summarize(standard(clip, Detector('edge'))))
    print('standart', report['standart_referanssiz'], flush=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
