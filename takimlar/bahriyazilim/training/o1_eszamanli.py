"""O1 eşzamanlı deney: su (gerçek A3K kareleri, çift görüntü yolu, CPU veya TIDL8) 5 Hz
ve ortam (HDC2010 canlı veya arşiv, ONNX CPU) 1 Hz AYRI İŞ PARÇACIĞINDA.

Yapay görüntü üretimi süreye girmez. Su ve ortam aynı fiziksel olay değildir; çıktıda ayrı tutulur.

Kart (TI ortamı açık, sudo gerekebilir):
  python3 -B training/o1_eszamanli.py --su tidl8 --ortam hdc --tur 3 --out o1-esz-tidl8.json
  python3 -B training/o1_eszamanli.py --su cpu   --ortam hdc --tur 3 --out o1-esz-cpu.json
Mac/x86 kuru deneme:
  python3 -B training/o1_eszamanli.py --su cpu --ortam arsiv --tur 1 --out kuru.json
"""
import argparse
import json
import platform
import threading
import time
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'training'))
from cift import PairNet  # noqa: E402
from cift_takip import PairTracker  # noqa: E402
from serit import BandSurface  # noqa: E402
from saha import load, metrics  # noqa: E402
from ida import Live, Climate, archive  # noqa: E402


class ArchiveReader:
    def __init__(self):
        self.rows, self.i = archive(), 0

    def __call__(self):
        v = self.rows[self.i % len(self.rows)]
        self.i += 1
        return v


def water_round(net, clip, realtime, send=None):
    images, times, span, limit = clip
    ref, tr = BandSurface(), PairTracker(limit)
    tr.forecast_cycles = False
    rows, ms, late = [], [], 0
    begin = time.monotonic()
    for idx, (frame, stamp) in enumerate(zip(images, times)):
        t = float(stamp)
        if realtime:
            wait = begin+t-time.monotonic()
            if wait > 0:
                time.sleep(wait)
            elif wait < -.2:
                late += 1
        a = time.perf_counter()
        if not ref.ready:
            ref.add(frame, t)
            if send: send(idx, t, None, net.calls, None)
            continue
        obs = ref.measure(net, frame, span, t)
        r = tr.observe(t, obs, frame, span, ref.info)
        ms.append((time.perf_counter()-a)*1000)
        rows.append(dict(t=t, cm=r['cm'], durum=r['state'], tahmin_sn=r['eta'],
                         duzeltme_px=ref.info.get('serit_px', 0)))
        if send: send(idx, t, rows[-1], net.calls, ms[-1])
    return rows, ms, late


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--su', choices=('cpu', 'tidl8'), required=True)
    p.add_argument('--ortam', choices=('hdc', 'arsiv', 'yok'), required=True)
    p.add_argument('--tur', type=int, default=3)
    p.add_argument('--hizli', action='store_true', help='Gerçek zaman beklemesi olmadan')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--akis', action='store_true', help='Panel için zaman damgalı canlı çıktı')
    a = p.parse_args()
    raw = a.out.with_suffix('.jsonl')
    if a.tur < 1 or a.out.suffix != '.json' or (a.hizli and a.ortam == 'hdc'):
        p.error('En az bir tur ve .json çıktısı gerekli. Canlı sensör gerçek zaman gerektirir.')
    if a.out.exists() or raw.exists():
        raise SystemExit('Çıktı var, yeni ad seçin')
    clip = load(ROOT/'test-seti/gercek/a3k.npz')
    labels = json.loads((ROOT/'test-seti/gercek/cetvel.json').read_text())
    net = PairNet(a.su)
    live, thread, air = None, None, []
    begin = time.monotonic()
    stream = raw.open('x', encoding='utf-8', buffering=1)
    if a.ortam != 'yok':
        live = Live(None if a.ortam == 'hdc' else ArchiveReader())
        orig = live.step

        def step(stamp):
            s = time.perf_counter()
            orig(stamp)
            value = live.last[1]
            if value is not None and a.ortam == 'arsiv':
                value = dict(value, source='archive')
            stream.write(json.dumps(dict(t=stamp-begin, ortam=a.ortam, air=value), allow_nan=False)+'\n')
            air.append(dict(ms=(time.perf_counter()-s)*1000, ok=live.last[1] is not None,
                            temp=None if live.last[1] is None else live.last[1]['temp'],
                            rh=None if live.last[1] is None else live.last[1]['rh']))
        live.step = step
        thread = threading.Thread(target=live.run, daemon=True)
        thread.start()
    def send(idx, t, row, calls, ms):
        now = time.monotonic()
        sample = live.get(now) if live else None
        if sample is not None and a.ortam == 'arsiv':
            sample = dict(sample, source='archive')
        item = dict(elapsed=now-begin, idx=idx, t=t, water=row, calls=calls,
                    motor=net.mode, ms=ms, source=a.ortam, machine=platform.machine(),
                    air=sample)
        print('AQUA72 '+json.dumps(item,allow_nan=False),flush=True)
    rounds = []
    for k in range(a.tur):
        before = net.calls
        rows, ms, late = water_round(net, clip, not a.hizli, send if a.akis else None)
        m = metrics(rows, labels, clip[2])
        rounds.append(dict(tur=k+1, kare=len(rows), cagri=net.calls-before,
                           ms_p50_p95_maks=np.percentile(ms, [50, 95, 100]).round(2).tolist(),
                           gec_kare=late, okuma=m['okuma'], isabet_05cm=m['isabet_05cm'], mae_cm=m['mae_cm'],
                           ilk_on_uyari_sn=m['ilk_on_uyari_sn'], ilk_esik_sn=m['ilk_esik_sn']))
        print(rounds[-1], flush=True)
    if live:
        live.stop.set()
        thread.join(2)
        if thread.is_alive():
            raise RuntimeError('Ortam örnekleme işlemi sonlanmadı')
    stream.close()
    am = [x['ms'] for x in air]
    report = dict(makine=platform.machine(), python=platform.python_version(), su_motor=a.su,
                  su_kaynak='A3K gerçek kesit (kayıtlı, anonim)', ortam=a.ortam,
                  not_='Su kaydı ve ortam ölçümü aynı fiziksel olay değildir.',
                  gercek_zaman=not a.hizli, turlar=rounds,
                  ortam_ozet=dict(ornek=len(air), gecerli=sum(x['ok'] for x in air),
                                  ms_p50_p95_maks=np.percentile(am, [50, 95, 100]).round(2).tolist() if am else None))
    a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(json.dumps(report['ortam_ozet']))


if __name__ == '__main__':
    main()
