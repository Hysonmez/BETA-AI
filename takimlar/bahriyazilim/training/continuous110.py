"""One accelerometer channel per corresponding gyro packet in flow19.

The new archives store only acceleration (float32 XYZ in m/s², including gravity).
Run python3 -m training.continuous110 --check for a comparison with all 173 clips.
Rebuild with --build DMIAN --out new-directory --check using original IMU1.
"""
import argparse
import io
import json
from pathlib import Path
import numpy as np
from . import flow19

DATA=flow19.ROOT/'data/continuous110'


def continuous(folder=DATA, flow=flow19.DATA):
    """Yield key, request indices, ns relative to first packet, N×6 IMU data.

    Each row has the same source timestamp. Gyro XYZ (°/s) precedes accel XYZ
    (m/s²). Indices and timestamps are those of training.flow19.continuous().
    """
    folder=Path(folder)
    records=json.loads((folder/'manifest.json').read_text())
    if [row['key'] for row in records]!=list(flow19.KEYS):
        raise ValueError('unexpected recordings')
    for (key,ix,t,x),row in zip(flow19.continuous(flow),records):
        buf=(folder/(key+'.npz')).read_bytes()
        if (flow19.digest(buf)!=row['sha256'] or row['samples']!=len(x)
                or row['n']!=len(ix) or row['flow_sha256']!=flow19.digest((Path(flow)/(key+'.npz')).read_bytes())):
            raise ValueError('mismatched acceleration or gyro')
        with np.load(io.BytesIO(buf),allow_pickle=False) as z:
            if z.files!=['a']:
                raise ValueError('acceleration only')
            a=z['a']
        if (a.dtype!=np.float32 or a.shape!=x.shape or not np.isfinite(a).all()
                or abs(a).max()>2000.):
            raise ValueError('invalid accelerometer array')
        yield key,ix,t,np.concatenate((x,a),axis=1)


def check(key,ix,t,x):
    from .flow_refine110 import read
    ix2,c,y,dt,lead=read(key)
    np.testing.assert_array_equal(ix,ix2)
    ti,h=flow19.cut(ix,t,x)
    np.testing.assert_array_equal(h[:,:280,:],c)
    speed=np.sqrt(np.square(h[:,210:,:3].astype('d').reshape(-1,9,10,3)).sum(3).mean(2))
    delt=(ti[:,219::10]-ti[:,219:220])*1.e-9
    gap=(ti[:,210::10]-ti[:,199:280:10])*1.e-6
    np.testing.assert_allclose(speed,y[:,:9],rtol=0,atol=2.e-5)
    np.testing.assert_array_equal(speed<=1.5,y[:,:9]<=1.5)
    np.testing.assert_allclose(delt,dt[:,:9],rtol=0,atol=1.01e-9)
    np.testing.assert_allclose(gap,lead,rtol=0,atol=1.01e-6)
    np.testing.assert_array_equal(delt<=.9000001,dt[:,:9]<=.9000001)
    return dict(clips_equal=len(ix),max_target_abs=float(abs(speed-y[:,:9]).max()),
                max_delay_abs_ns=float(abs(delt-dt[:,:9]).max()*1.e9),
                max_lead_abs_ns=float(abs(gap-lead).max()*1.e6))


def build(dm,folder):
    folder.mkdir(parents=True,exist_ok=False)
    records=[]
    for i,(key,ix,t,g) in enumerate(flow19.continuous(),1):
        path=dm/f'{i}-imu1.npy'
        sha=flow19.digest(path.read_bytes())
        known=json.loads((flow19.ROOT/f'docs/dm11-{i}.json').read_text())
        if sha!=known[f'test/trajectory_{i:02d}/imu1_data.npy']:
            raise ValueError('source checksum')
        h=np.load(path,allow_pickle=False)[:len(g)]
        np.testing.assert_array_equal(np.rad2deg(h[:,3:6]).astype('f'),g)
        np.testing.assert_array_equal(np.rint((h[:,6]-h[0,6])*1.e9).astype('int64'),t)
        a=h[:,:3].astype('<f4')
        report=check(key,ix,t,np.concatenate((g,a),axis=1))
        file=folder/(key+'.npz')
        np.savez_compressed(file,a=a)
        records.append(dict(key=key,n=len(ix),samples=len(g),field='a',unit='m/s^2',
            sha256=flow19.digest(file.read_bytes()),source_sha256=sha,
            flow_sha256=flow19.digest((flow19.DATA/file.name).read_bytes()),**report))
    (folder/'manifest.json').write_text(json.dumps(records,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--build',type=Path)
    p.add_argument('--out',type=Path,default=DATA)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    if args.build:
        build(args.build,args.out)
    for key,ix,t,x in continuous(args.out):
        print(key,len(ix),x.shape,check(key,ix,t,x) if args.check else '')
