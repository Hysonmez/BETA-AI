"""Local reconstruction of gyro-only, full-lead replay histories. No training.

Slot j receives exactly x[:,10*j:10*j+80]. Neither the trailing samples nor
the start timestamps are observable at decision time. The latter are for audit.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np

from src.task import ROOT
from src.final08 import EARLY

DATA = ROOT / 'data/raw19'
DOC = ROOT / 'docs/v19/raw'
GROUPS = ('legacy', 'fresh', 'canoe17')
POHANG = {
    '04': 'c60630e83c52baf9049f2b8fa9b2c4ad1b0afd68c09f4f35a90d3054a6d81c84',
    '05': '1c7af3050a10eac49fd953300d9b50cca40e38e3719780d6e8651e4142e3e373',
}
FIELDS = ('x', 'ns', 'start', 'ix')


def _metadata(path, key):
    rows = json.loads((ROOT/path).read_text())
    row, = [v for v in rows if v['key']==key]
    return row


def _pohang(base, key):
    # Hash the original archive, decompress only AHRS time and angular rates.
    path = base/'bahrirota-stabil/data'/f'pohang{key}-nav.zip'
    if sha256(path.read_bytes()).hexdigest()!=POHANG[key]:
        raise ValueError('Pohang source checksum')
    with zipfile.ZipFile(path) as z, z.open('navigation/ahrs.txt') as f:
        a = np.loadtxt(f, usecols=(0, 5, 6, 7))
    return (a[:,0]-a[0,0], np.rad2deg(a[:,1:]),
            dict(source='Pohang Canal Dataset',license='CC BY-NC 4.0',
                 source_sha256=POHANG[key],archive=path.name))


def _canoe(base, group, key):
    prefix = False
    if group=='canoe17':
        name = key.removeprefix('tail-')
        path = base/'bahrirota-stabil-v17/lab/blind17'/f'{name}.raw'
        meta = _metadata('data/blind17/sources.json', key)
    elif group=='fresh':
        name = key
        path = base/'bahrirota-stabil-v14/lab/training-run'/f'new-{name}.raw'
        meta = _metadata('docs/v14/sources.json', name)
    elif group=='legacy' and key.startswith('suffix-'):
        name = key.removeprefix('suffix-')
        path = base/'bahrirota-stabil-v09/STABIL/run'/f'fresh-{name}.raw'
        meta = _metadata('docs/suffix09.json', name)
    elif group=='legacy':
        name = key
        prefix = True
        path = base/'bahrirota-stabil-v08/STABIL/run'/f'canoe-2025-08-{name}.part'
        meta = _metadata('docs/sources08.json', name)
    else:
        raise ValueError('unsupported archive')
    raw = path.read_bytes()
    if prefix:
        lines = raw.splitlines(keepends=True)
        if name in EARLY:
            lines = lines[:30001]
        if not lines[-1].endswith(b'\n'):
            lines.pop()
        raw = b''.join(lines)
        lines = lines[1:]
    else:
        lines = raw.splitlines()[1:-1]
    digest = sha256(raw).hexdigest()
    if digest!=meta.get('sha256',meta.get('sha')):
        raise ValueError('CANOE source checksum')
    a = np.loadtxt(lines,delimiter=',',usecols=(0,1,2,3))
    t = (a[:,0]-a[0,0])/1e6
    gyro = np.rad2deg(a[:,1:])
    if np.max(np.abs(gyro*131.072-np.rint(gyro*131.072)))>1e-5:
        raise ValueError('CANOE unit consistency')
    info = dict(source='CANOE',license='CC BY 4.0',source_sha256=digest,
                archive=f'canoe-2025-08-{name}/imu/imu.csv',
                offset=meta.get('offset',meta.get('start',0)),size=len(raw))
    return t, gyro, info


def _validate(values, n):
    x, ns, start, ix = values
    if (not n or x.shape!=(n,160,3) or ns.shape!=(n,160) or
            start.shape!=(n,9) or ix.shape!=(n,) or
            x.dtype!=np.float32 or any(a.dtype!=np.int64 for a in (ns,start,ix)) or
            not np.isfinite(x).all() or np.any(ix<0) or np.any(np.diff(ix)<50)):
        raise ValueError('invalid gyro-only history')
    if (np.any(ns[:,0]!=0) or np.any(np.diff(ns)<=0) or
            np.any(np.diff(ns)>150_000_000) or np.any(np.diff(start)<=0) or
            np.any(start<=ns[:,79::10]) or not np.array_equal(start[:,:7],ns[:,90::10])):
        raise ValueError('invalid clock or target alignment')


def _clip(t, gyro, group, key, ix, g, y, dt):
    # Pohang ix denotes the start of its longer 192-block context.
    pohang = group=='legacy' and key in POHANG
    origin = ix.astype('int64') + (191 if pohang else 0)
    idx = (origin[:,None]-19)*10 + np.arange(310)
    if idx.min()<0 or idx.max()>=len(t) or len(gyro)!=len(t):
        raise ValueError('incomplete source history')
    samples = gyro[idx]
    clock = t[idx]
    delta = np.diff(clock)
    if (not np.isfinite(samples).all() or not np.isfinite(clock).all() or
            np.any(delta<=0) or np.any(delta>(.15 if pohang else .04))):
        raise ValueError('sample gap')
    blocks = samples.reshape(-1,31,10,3)
    means = blocks[:,:29].mean(2)
    speed = np.sqrt(np.square(blocks[:,21:]).sum(3).mean(2))
    # Preserve the exact timing convention of each earlier benchmark.
    end = clock[:,199:290:10] if group=='legacy' else clock[:,219:310:10]
    delay = end-end[:,:1]
    np.testing.assert_allclose(means,g,atol=2e-6,rtol=0,err_msg='history')
    np.testing.assert_allclose(speed,y,atol=2e-6,rtol=0,err_msg='RMS')
    np.testing.assert_allclose(delay,dt,atol=2e-9,rtol=0,err_msg='clock')
    x = samples[:,120:280].astype('<f4')
    relative = np.rint((clock-clock[:,120:121])*1.e9).astype('<i8')
    ns = relative[:,120:280].copy()
    start = relative[:,210:300:10].copy()
    values = (x,ns,start,ix.astype('<i8'))
    _validate(values,len(ix))
    lead = start-ns[:,79::10]
    checks = dict(max_g_error=float(np.max(abs(means-g))),
                  max_y_error=float(np.max(abs(speed-y))),
                  max_dt_error_s=float(np.max(abs(delay-dt))),
                  min_lead_ns=int(lead.min()),max_lead_ns=int(lead.max()))
    target_end = clock[:,219:300:10]
    audit_ns = np.rint((target_end-target_end[:,:1])*1.e9).astype('<i8')
    return values, checks, audit_ns


def load(group, key, folder=DATA):
    """Return (x, ns, start, ix) or None for keys without a recovered clip."""
    folder = Path(folder)
    manifest = folder/'manifest.json'
    if not manifest.is_file():
        return None
    entries = json.loads(manifest.read_text())
    rows = [r for r in entries if r['group']==group and r['key']==key]
    if not rows:
        return None
    row, = rows
    raw = (folder/f'{group}-{key}.npz').read_bytes()
    if sha256(raw).hexdigest()!=row['sha256']:
        raise ValueError('raw19 clip checksum')
    with np.load(BytesIO(raw),allow_pickle=False) as z:
        if sorted(z.files)!=sorted(FIELDS):
            raise ValueError('unexpected raw19 fields')
        values = tuple(z[k] for k in FIELDS)
    _validate(values,row['n'])
    return values


def _audit(folder, out, end_delays, audit):
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/'target-end.npz'
    np.savez_compressed(path,**end_delays)
    info = dict(manifest_sha256=sha256((out/'manifest.json').read_bytes()).hexdigest(),
                target_end_sha256=sha256(path.read_bytes()).hexdigest(),
                timing='nanoseconds relative to first candidate target end, audit only',
                entries=audit)
    (folder/'audit.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


def build(base, out=DATA, audit_dir=DOC, *, audit_only=False):
    from .replay18 import cases
    out.mkdir(parents=True,exist_ok=True)
    records = []
    end_delays = {}
    audit = []
    for group in GROUPS:
        for key,ix,g,y,dt in cases(group):
            try:
                t,gyro,info = (_pohang(base,key) if group=='legacy' and key in POHANG
                               else _canoe(base,group,key))
                values,checks,actual_ns = _clip(t,gyro,group,key,ix,g,y,dt)
            except (FileNotFoundError,ValueError,AssertionError) as reason:
                if audit_only:
                    raise
                print('SKIP',group,key,str(reason)[:230],flush=True)
                continue
            path = out/f'{group}-{key}.npz'
            if audit_only:
                saved = load(group,key,out)
                if saved is None:
                    raise ValueError('missing clip during audit')
                for a,b in zip(values,saved):
                    np.testing.assert_array_equal(a,b)
            else:
                np.savez_compressed(path,**dict(zip(FIELDS,values)))
            label = f'{group}.{key}'
            end_delays[label] = actual_ns
            base_ns = np.rint(dt[:,:9]*1e9).astype('int64')
            _,ns,start,_ = values
            audit.append(dict(label=label,n=len(ix),
                max_abs_change_ns=int(abs(actual_ns-base_ns).max()),
                legacy_late_slots=int((base_ns>900_000_100).sum()),
                actual_late_slots=int((actual_ns>900_000_100).sum()),
                min_sample_gap_ns=int(np.diff(ns).min()),
                max_sample_gap_ns=int(np.diff(ns).max()),
                sub_100ms_lead_slots=int(((start-ns[:,79::10])<100_000_000).sum())))
            records.append(dict(group=group,key=key,n=len(ix),**info,**checks,
                                sha256=sha256(path.read_bytes()).hexdigest()))
            print('OK',group,key,len(ix),flush=True)
    manifest = out/'manifest.json'
    if audit_only:
        if records!=json.loads(manifest.read_text()):
            raise ValueError('manifest changed')
    else:
        manifest.write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')
    _audit(audit_dir,out,end_delays,audit)
    print('Recovered',sum(r['n'] for r in records))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('--audit-only',action='store_true')
    args = parser.parse_args()
    build(args.base,audit_only=args.audit_only)
