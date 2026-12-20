"""Prepare one external surface-vessel trial with no model or result inspection.

By default verify only. Rebuild from the three specified public files with
python -m training.extra16 --build <cache> --out <new folder>. No network.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parents[1]/'docs/v16/extra'
KEY = 'zenodo18390431'
FILE = 'extra16-zenodo18390431.npz'
MANIFEST = 'extra16-source.json'
RECORD = 'https://zenodo.org/api/records/18390431'
DOI = '10.5281/zenodo.18390431'
SOURCE = {
    'Gyro.txt': (19103700, 'a83c7a6282f605ef1f872b9af517812f77a429c341d2c5720501f5f08e9d7302'),
    'Readme.txt': (4740, 'c4d16a9ec09d51e459bef6481719bc441f5fa33003a58a1e29711490421dc175')
}
HZ, PER_BLOCK, BLOCKS, STRIDE, HISTORY = 40, 4, 31, 50, 20


def source(cache):
    """Use a single gyro stream, with the published license and two checksums."""
    record = json.loads((cache/'record18390431.json').read_text(encoding='utf-8'))
    meta = record['metadata']
    if (record['doi'] != DOI or meta['access_right'] != 'open'
            or meta['license']['id'] != 'cc-by-4.0'):
        raise ValueError('source or license mismatch')
    files = {f['key']: f for f in record['files']}
    public = {}
    for name, (size, sha) in SOURCE.items():
        path = cache/name
        url = f'{RECORD}/files/{name}/content'
        rec = files[name]
        if path.stat().st_size != size or rec['size'] != size or rec['links']['self'] != url:
            raise ValueError('file identity mismatch')
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError('input SHA256 mismatch')
        # MD5 is the archive's published file checksum. We also pin the exact SHA256 above.
        if 'md5:'+hashlib.md5(data, usedforsecurity=False).hexdigest() != rec['checksum']:
            raise ValueError('Zenodo checksum mismatch')
        public[name] = dict(bytes=size, sha256=sha, zenodo_checksum=rec['checksum'], url=url)
        if name == 'Readme.txt':
            if not all(s in data for s in (b'40 Hz sampling', b'Gyro_X, Gyro_Y, Gyro_Z',
                                          b'Units: rad/s', b'CC BY 4.0')):
                raise ValueError('missing input documentation')
        else:
            raw = data
    info = dict(doi=DOI, record=RECORD, title=meta['title'], publication_date=meta['publication_date'],
                credit='E. Shami and M. Namvar (as requested in Readme.txt)',
                access=meta['access_right'], license=meta['license']['id'],
                terms='https://creativecommons.org/licenses/by/4.0/', files=public)
    values = np.loadtxt(io.BytesIO(raw), dtype=np.float64, comments=None)
    if values.shape != (382074, 3):
        raise ValueError('unexpected record dimensions')
    return values, info


def prepare(gyro):
    """Contiguous relative-time windows. No value-based filtering or time interpolation."""
    a = np.asarray(gyro, dtype=np.float64)
    if (a.ndim != 2 or a.shape[1] != 3 or len(a) < PER_BLOCK*BLOCKS
            or not np.isfinite(a).all()):
        raise ValueError('source must be finite triaxial gyro data')
    start = np.arange(0, len(a)-PER_BLOCK*BLOCKS+1, STRIDE*PER_BLOCK, dtype=np.int64)
    samples = start[:, None]+np.arange(PER_BLOCK*BLOCKS)
    v = np.rad2deg(a[samples]).reshape(len(start), BLOCKS, PER_BLOCK, 3)
    times = np.arange(PER_BLOCK-1, PER_BLOCK*BLOCKS, PER_BLOCK, dtype=np.float64)/HZ
    return dict(ix=start//PER_BLOCK + HISTORY-1,
                g=v[:, :29].mean(2).astype('<f4'),
                y=np.sqrt(np.square(v).sum(3).mean(2)).astype('<f4'),
                t=np.broadcast_to(times, (len(start), BLOCKS)).copy())


def validate(d):
    n = len(d['ix'])
    shape = {'ix': (n,), 'g': (n, 29, 3), 'y': (n, 31), 't': (n, 31)}
    if (not n or set(d) != set(shape) or any(d[k].shape != v for k, v in shape.items())
            or any(not np.isfinite(a).all() for a in d.values())
            or not np.array_equal(d['ix'], np.arange(n)*50+19)
            or not np.allclose(d['t'], .075+.1*np.arange(31), rtol=0, atol=1e-12)):
        raise ValueError('structural check failed')


def build(cache, out):
    gyro, info = source(cache)
    arrays = prepare(gyro)
    validate(arrays)
    out.mkdir(parents=True, exist_ok=True)
    target = out/FILE
    if target.exists() or (out/MANIFEST).exists():
        raise FileExistsError('use a new output folder')
    np.savez_compressed(target, **arrays)
    info.update(source_rows=len(gyro), nominal_hz=HZ, timing='nominal, no timestamp column',
                input_units='rad/s', output_units='deg/s', samples_per_block=PER_BLOCK,
                rows_per_window=PER_BLOCK*BLOCKS, stride_rows=STRIDE*PER_BLOCK,
                windows=len(arrays['ix']), file=FILE,
                sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (out/MANIFEST).write_text(json.dumps(info, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def datasets(folder=OUTPUT):
    """V1.4 fresh interface. Reveal only g[i, j:j+20] at slot j. Labels are for scoring."""
    meta = json.loads((folder/MANIFEST).read_text(encoding='utf-8'))
    raw = (folder/FILE).read_bytes()
    if (meta['doi'] != DOI or meta['license'] != 'cc-by-4.0'
            or hashlib.sha256(raw).hexdigest() != meta['sha256']):
        raise ValueError('trial identity mismatch')
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        a = dict(z)
    validate(a)
    if len(a['ix']) != meta['windows'] or meta['windows'] != 1910:
        raise ValueError('incomplete trial')
    yield KEY, a['ix'], a['g'], a['y'][:, 21:], a['t'][:, 21:]-a['t'][:, 21:22]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.build is not None:
        build(args.build, args.out)
    for key, ix, g, y, t in datasets(args.out):
        print('Verified', key, 'windows', len(ix), 'shapes', g.shape, y.shape, t.shape)


if __name__ == '__main__':
    main()
