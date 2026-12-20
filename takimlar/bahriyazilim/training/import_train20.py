"""Rebuild the local six-axis Pohang 00–02 training cache, never test features.

Run from the team directory with
python -m training.import_train20 PATH_TO_NAV_ZIPS PATH_TO_OUTPUT

Pohang Canal Dataset, KAIST MORIN Lab, D. Chung, J. Kim, C. Lee and J. Kim.
https://github.com/dhchung/pohang_canal_dataset  CC BY-NC 4.0.
https://creativecommons.org/licenses/by-nc/4.0/
These voyages already appeared in development as low-frequency block summaries.
The conversion selects the six raw channels, converts angular rate to degrees/s
and stores only relative time. No navigation fix or absolute clock is exported.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

FIT = {
    '00': 'db8158e0398748e604706e7aa330506f9c5c7eae730ddd3d1b48d6251afe98db',
    '01': 'ab0d2a49d3152916a87c2ca49a501098461d46821751b35cb197bea962ce1c10',
    '02': '463cb6c96eac3649a379a7c189ae05ec64be9ec665e6352665181c8ada8196a4',
}
# Earliest start of any of 03, 04, 05, rounded DOWN to a whole second.
# Computed from the public AHRS clock alone. No held-out file is read.
RESERVED_START = 1626332499


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(path, expected):
    if digest(path) != expected:
        raise ValueError('Pohang train archive mismatch: ' + path.name)
    with zipfile.ZipFile(path) as archive, archive.open('navigation/ahrs.txt') as f:
        a = np.loadtxt(f, usecols=(0, 5, 6, 7, 8, 9, 10))
    if not np.isfinite(a).all() or a.shape[0] < 220 or a.shape[1] != 7:
        raise ValueError('missing or invalid measurements')
    t = a[:, 0]
    if t[-1] >= RESERVED_START:
        raise ValueError('clock overlaps reserved voyages')
    # Preserve the source arrival times, including packet bursts. Never upsample.
    ns = np.rint((t - t[0]) * 1.e9).astype('<i8')
    dt = np.diff(ns)
    hz = (len(t) - 1) * 1.e9 / ns[-1]
    if dt.min() <= 0 or dt.max() > 150_000_000 or abs(hz - 100) > .1:
        raise ValueError('incomplete 100 Hz input')
    x = np.column_stack((np.rad2deg(a[:, 1:4]), a[:, 4:])).astype('<f4')
    if not 9 < np.median(np.linalg.norm(x[:, 3:], axis=1)) < 11:
        raise ValueError('unexpected accelerometer units')
    # Descriptive adjacent-block statistics only. No model sees these counts.
    v = x[:len(x)//10*10, :3].astype(float).reshape(-1, 10, 3)
    speed = np.sqrt(np.square(v).sum(2).mean(1))
    info = dict(samples=len(t), duration_s=float(ns[-1]/1e9), average_hz=float(hz),
                dt_ms_q01_q50_q99_max=(np.percentile(dt,[1,50,99,100])/1e6).tolist(),
                blocks=len(speed), dropped_tail_for_statistics=len(x)%10,
                down_crossings_2_blocks=int(np.sum((speed[:-2] > 1.5) & (speed[2:] <= 1.5))),
                abrupt_2_blocks=int(np.sum((speed[:-2] >= 3) & (speed[2:] <= 1.5))),
                before_reserved_s_min=int(RESERVED_START - t[-1]),
                source_sha256=expected, source_name=path.name)
    return ns, x, info, (t[0], t[-1])


def build(source, output):
    output.mkdir(parents=True, exist_ok=True)
    records, hashes = {}, {}
    last = -np.inf
    for tag, sha in FIT.items():
        path = source / f'pohang{tag}-nav.zip'
        ns, x, info, (start, end) = extract(path, sha)
        if start <= last:
            raise ValueError('training voyage overlap')
        last = end
        out = output / f'pohang{tag}.npz'
        # Uncompressed NPZ keeps the digest independent of zlib versions.
        np.savez(out, t_ns=ns, x=x)
        hashes[out.name] = digest(out)
        info['source_url'] = f'https://pohang-canal-dataset.s3.amazonaws.com/pohang{tag}/navigation.zip'
        records[out.name] = info
    for name, value in [('stats', records), ('fit', hashes)]:
        (output / (name+'.json')).write_text(json.dumps(value, indent=2)+'\n', encoding='utf-8')
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    for name, info in build(args.source, args.output).items():
        print(name, info['samples'], info['down_crossings_2_blocks'], info['abrupt_2_blocks'])
