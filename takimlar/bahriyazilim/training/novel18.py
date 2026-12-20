"""One previously unused real vessel. No network, predictions or model imports.

Use --build CACHE --out EMPTY_PATH to reproduce the bundle from Zenodo.
At slot j, expose only g[i, j:j+20] to the model. Labels stay in the evaluator.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import zipfile

import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data/novel18'
GROUPS = ('novel',)
KEY = 'valkyrie'
DOI = '10.5281/zenodo.14174138'
RECORD = 'https://zenodo.org/api/records/14174138'
ARCHIVE = 'PC4_Forward_RLG.zip'
SHA = '84e17ed67860761686a7047ef968a08fd0602308086a5b2dbd7b8492dd40dbcc'
MTB = 'PC4_Forward_RLG/IMUXSensPC4_2024-05-22_15h10.mtb'
TXT = 'PC4_Forward_RLG/PC4_IMUFront_1510_New_VelPosOnlyNew.txt'
# Calibrated rate of turn, packet counter, fine time, status word.
SIZES = {0x8023: 24, 0x1020: 2, 0x1060: 4, 0xE020: 4}


def digest(b):
    return hashlib.sha256(b).hexdigest()


def packets(b):
    """Read only four XBus fields. No navigation fields or identifiers."""
    i = 0
    while i < len(b):
        if i+5 > len(b) or b[i:i+2] != b'\xfa\xff':
            raise ValueError('XBus header')
        mid, size, start = b[i+2], b[i+3], i+4
        if size == 255:
            size = int.from_bytes(b[start:start+2], 'big')
            start += 2
        end = start + size
        if end >= len(b) or sum(b[i+1:end+1]) % 256:
            raise ValueError('XBus length or checksum')
        i = end + 1
        if mid in (0x0D, 0x91):
            continue
        if mid != 0x36:
            raise ValueError('unexpected message')
        found = {}
        while start < end:
            if start + 3 > end:
                raise ValueError('truncated block')
            key, n = struct.unpack_from('>HB', b, start)
            start += 3
            if key in SIZES:
                if key in found or n != SIZES[key]:
                    raise ValueError('unexpected XDI type')
                found[key] = start
            start += n
        if start != end or found.keys() != SIZES.keys():
            raise ValueError('required XDI fields missing')
        yield (struct.unpack_from('>H', b, found[0x1020])[0],
               struct.unpack_from('>I', b, found[0x1060])[0],
               struct.unpack_from('>I', b, found[0xE020])[0],
               *struct.unpack_from('>3d', b, found[0x8023]))


def text_clocks(file):
    """Check the same two integer counters against the author's text export."""
    header = False
    for row in file:
        if row.startswith(b'//') or not row.strip():
            continue
        a, b, _ = row.split(b'\t', 2)
        if not header:
            if (a, b) != (b'PacketCounter', b'SampleTimeFine'):
                raise ValueError('unexpected clock columns')
            header = True
        else:
            yield int(a), int(b)


def windows(counter, ticks, status, radians):
    if (ticks.ndim != 1 or len(ticks) < 2 or ticks.shape != counter.shape
            or ticks.shape != status.shape or radians.shape != (len(ticks), 3)
            or not np.isfinite(radians).all() or np.any(status & 0x3800)):
        raise ValueError('shape, gyro clipping or nonfinite rate')
    steps = np.diff(counter.astype(np.int64)) % 65536
    ticks = ticks.astype(np.int64) - int(ticks[0])
    dt = np.diff(ticks)
    if np.any((steps < 4) | (steps > 6)) or np.any(~np.isin(dt - 50*steps, (0, 1))):
        raise ValueError('clock or packet gap')
    bins = ticks // 1000
    count = np.bincount(bins)[:-1]  # final partial interval
    if len(count) < 31 or np.any((count < 3) | (count > 5)):
        raise ValueError('incomplete recording or block')
    v = np.rad2deg(radians)
    means = np.stack([np.bincount(bins, weights=a)[:-1]/count for a in v.T], axis=1)
    rms = np.sqrt(np.bincount(bins, weights=(v*v).sum(axis=1))[:-1]/count)
    starts = np.arange(0, len(count)-30, 50, dtype=np.int64)
    idx = starts[:, None] + np.arange(31)
    last = np.cumsum(count) - 1
    arrays = dict(ix=starts+19, g=means[idx[:, :29]].astype('<f4'),
                  y=rms[idx].astype('<f4'), t=(ticks[last[idx]]-1000*starts[:, None])/10000.)
    def hist(a):
        values, totals = np.unique(a, return_counts=True)
        return {str(x): int(n) for x, n in zip(values, totals)}
    stats = dict(rows=len(ticks), duration_s=float(ticks[-1]/10000), complete_bins=len(count),
                 n=len(starts), excluded=0, clock_steps_100us=hist(dt), packet_steps=hist(steps),
                 samples_per_bin=hist(count), clipped_rows=0)
    return arrays, stats


def build(cache, out):
    rec = json.loads((cache/'stream.json').read_text(encoding='utf-8'))
    meta = rec['metadata']
    files = [f for f in rec['files'] if f['key'] == ARCHIVE]
    raw = (cache/ARCHIVE).read_bytes()
    if (rec['doi'] != DOI or meta['license']['id'] != 'cc-by-4.0'
            or meta['access_right'] != 'open' or len(files) != 1
            or 'Valkyrie VI' not in meta['description']
            or digest(raw) != SHA or len(raw) != files[0]['size']
            or 'md5:'+hashlib.md5(raw, usedforsecurity=False).hexdigest() != files[0]['checksum']):
        raise ValueError('source metadata, license or checksum')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        a = np.array(list(packets(z.read(MTB))), dtype=np.float64)
        with z.open(TXT) as f:
            if len(a) != 215763 or not np.array_equal(a[:, :2], list(text_clocks(f))):
                raise ValueError('text and binary clocks disagree')
    arrays, stats = windows(*a[:, :3].astype(np.int64).T, a[:, 3:])
    out.mkdir(parents=True, exist_ok=False)
    bundle = out/(KEY+'.npz')
    np.savez_compressed(bundle, **arrays)
    info = dict(group=GROUPS[0], key=KEY, doi=DOI, title=meta['title'],
                author=meta['creators'][0]['name'], license='CC BY 4.0', record=RECORD,
                url=RECORD+'/files/'+ARCHIVE+'/content', sha256=SHA, bytes=len(raw),
                published_checksum=files[0]['checksum'], sensor='PC4 roof Xsens 680G',
                raw_unit='rad/s', unit='deg/s', clock_hz=10000, clocks_matched=len(a),
                npz_sha256=digest(bundle.read_bytes()), **stats)
    (out/'sources.json').write_text(json.dumps([info], indent=2, allow_nan=False)+'\n')


def streams(group='novel', folder=DATA):
    if group not in (*GROUPS, None):
        raise ValueError('unknown group')
    entry, = json.loads((folder/'sources.json').read_text())
    raw = (folder/(KEY+'.npz')).read_bytes()
    if (entry['group'] != GROUPS[0] or entry['key'] != KEY or entry['sha256'] != SHA
            or entry['license'] != 'CC BY 4.0' or entry['doi'] != DOI
            or digest(raw) != entry['npz_sha256'] or entry['n'] != 1106):
        raise ValueError('source mismatch')
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        if set(f.files) != {'ix', 'g', 'y', 't'}:
            raise ValueError('unexpected fields')
        ix, g, y, t = (f[key] for key in ('ix', 'g', 'y', 't'))
    n = entry['n']
    if (not np.array_equal(ix, 19+50*np.arange(n)) or g.shape != (n, 29, 3)
            or y.shape != (n, 31) or y.shape != t.shape or np.any(y < 0)
            or not all(np.isfinite(v).all() for v in (g, y, t))
            or np.any(np.abs(np.diff(t)-.1) > .031)):
        raise ValueError('invalid windows')
    yield KEY, ix, g, y[:, 21:], t[:, 21:]-t[:, 21:22]


datasets = streams
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path)
    parser.add_argument('--out', type=Path, default=DATA)
    args = parser.parse_args()
    if args.build is not None:
        build(args.build, args.out)
    for name, ids, *_ in streams(folder=args.out):
        print(name, len(ids), 'verified')
