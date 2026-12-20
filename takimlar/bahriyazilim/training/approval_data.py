"""Create position-free test cuts from preregistered byte ranges. No network at inference."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import numpy as np
from .cuts14 import save

RANGES = (
    ('20-16-07', 61000000, 64000000), ('21-11-31', 61000000, 64000000),
    *((key, start, end) for key in ('20-18-07', '21-14-08') for start, end in (
        (84000000, 89000000), (106000000, 109000000),
        (140500000, 141500000), (160500000, 161500000))),
)


def prepare(key, start, end, cache, out):
    name = f'{key}-{start}'
    raw = cache / (name+'.csv')
    hdr = cache / (name+'.headers')
    url = f'https://canoe-data.s3.amazonaws.com/canoe-2025-08-{key}/imu/imu.csv'
    if not raw.exists():
        subprocess.run(['curl', '--fail', '--silent', '--show-error', '--max-time', '75',
                        '--retry', '2', '--range', f'{start}-{end-1}', '--max-filesize',
                        str(end-start), '-D', str(hdr), '-o', str(raw), url], check=True)
    if (raw.stat().st_size != end-start or
            f'content-range: bytes {start}-{end-1}/' not in hdr.read_text().lower()):
        raise ValueError('incomplete range')
    buf = raw.read_bytes()
    x = np.loadtxt(buf.splitlines()[1:-1], delimiter=',', usecols=(0, 1, 2, 3))
    g = np.rad2deg(x[:, 1:])
    if not np.isfinite(x).all() or np.max(abs(g*131.072-np.round(g*131.072))) > 1.e-5:
        raise ValueError('gyro unit or input')
    meta = dict(key=key, name=name, url=url, start=start, end_exclusive=end,
                sha256=hashlib.sha256(buf).hexdigest(), rows=len(x))
    return save(out, name, (x[:, 0]-x[0, 0])/1.e6, g, meta)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('cache', type=Path)
    cli.add_argument('out', type=Path)
    args = cli.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = []
    for spec in RANGES:
        row = prepare(*spec, args.cache, args.out)
        manifest.append(row)
        print(row['name'], row['n'], row['excluded'], flush=True)
    (args.out/'sources.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    main()
