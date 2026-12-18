"""Capture and compare raw CPU and TIDL outputs on identical inference inputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from ayarlar import VERSION
from algila import locate
from aqua import Detector
from saha import load
from serit import BandSurface
from girdi import grid, tensor


def inputs(net):
    for name in ('yapay', 'ek'):
        for path in sorted((ROOT/'test-seti'/name).glob('*.npz')):
            with np.load(path, allow_pickle=False) as data:
                for i, image in enumerate(data['rgb']):
                    yield f'{name}/{path.stem}:{i}', net.prepare(image)[0], float(data['span'])
    images, times, span, _ = load(ROOT/'test-seti/gercek/a3k.npz')
    ref = BandSurface()
    for i, (image, t) in enumerate(zip(images, times)):
        if not ref.ready:
            ref.add(image, float(t))
            continue
        aligned, _ = ref.view.align(grid(image))
        yield f'a3k:{i}', tensor(aligned), span


def record(mode, out):
    import onnxruntime as ort
    net = Detector(mode)
    keys, logits, spans = [], [], []
    digest = sha256()
    for key, x, span in inputs(net):
        digest.update(x.tobytes())
        keys.append(key)
        spans.append(span)
        logits.append(net.infer(x).reshape(192, 10).astype(np.float32))
    if net.calls != 849 or not np.isfinite(logits).all():
        raise ValueError('Eksik veya bozuk ağ çıktısı')
    meta = dict(motor=mode, surum=VERSION, cagri=net.calls, ort=ort.__version__,
                mimari=platform.machine(), sistem=platform.system(),
                saglayici=net.net.get_providers(), girdi=digest.hexdigest(),
                model=sha256(net.path.read_bytes()).hexdigest())
    with out.open('xb') as stream:
        np.savez_compressed(stream, keys=keys, spans=spans, logits=np.stack(logits),
                            meta=json.dumps(meta))
    print(json.dumps(meta))


def read(path, mode):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data['meta']))
        keys, spans, z = (data[k] for k in ('keys', 'spans', 'logits'))
    provider = 'CPUExecutionProvider' if mode == 'cpu' else 'TIDLExecutionProvider'
    if (meta['motor'] != mode or meta['saglayici'][0] != provider or
            meta['surum'] != VERSION or meta['cagri'] != 849 or
            keys.shape != (849,) or len(set(keys)) != 849 or
            sum(s.startswith('a3k:') for s in keys) != 349 or
            spans.shape != keys.shape or not np.all((0 < spans) & (spans <= 200)) or
            z.shape != (849, 192, 10) or not np.isfinite(z).all()):
        raise ValueError('Motor, sürüm veya ölçüm dizisi tutarsız')
    return meta, keys, spans, z


def summary(a, b, spans):
    # Diagnostic only. locate excludes the tracker and the optical rejection rules.
    def levels(z):
        rows = [locate(frame)[0] for frame in z]
        return (1 - np.array(rows, dtype=float)/192)*spans
    x, y = levels(a), levels(b)
    valid = np.isfinite(x) & np.isfinite(y)
    dz = np.abs(a-b)
    peaks = np.abs(a.argmax(axis=1)-b.argmax(axis=1))
    return dict(kare=len(a), fark_medyan=float(np.median(dz)), fark_p95=float(np.percentile(dz, 95)),
                fark_maks=float(dz.max()), ayni_tepe_orani=float((peaks == 0).mean()),
                tepe_fark_maks=int(peaks.max()), ortak_okuma=int(valid.sum()),
                tek_motor_okudu=int(np.count_nonzero(np.isfinite(x) != np.isfinite(y))),
                ham_seviye_fark_maks_cm=float(np.abs(x-y)[valid].max()) if valid.any() else None)


def compare(cpu, tidl):
    ma, ka, sa, a = read(cpu, 'cpu')
    mb, kb, sb, b = read(tidl, 'tidl8')
    if (not np.array_equal(ka,kb) or not np.array_equal(sa,sb) or
            any(ma[k] != mb[k] for k in ('model', 'girdi', 'mimari', 'sistem', 'ort'))):
        raise ValueError('Model, ortam veya girdiler farklı')
    real = np.char.startswith(ka, 'a3k:')
    return dict(cpu=ma, tidl8=mb, yapay=summary(a[~real],b[~real],sa[~real]),
                a3k=summary(a[real],b[real],sa[real]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--motor', choices=('cpu','tidl8'))
    group.add_argument('--kiyas', nargs=2, type=Path)
    parser.add_argument('--out', type=Path, required=True)
    opts = parser.parse_args()
    if opts.motor:
        record(opts.motor, opts.out)
    else:
        text = json.dumps(compare(*opts.kiyas), indent=2, allow_nan=False)
        with opts.out.open('x') as f:
            f.write(text+'\n')
        print(text)
