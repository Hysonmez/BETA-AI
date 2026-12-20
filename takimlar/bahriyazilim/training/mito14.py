"""Independent RIB MITO 31 proxy. Only time-of-day and orientation are read.
Input is the publisher's zip or the public multi-file bundle containing that zip.
"""
import argparse
from io import BytesIO
import hashlib,json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from src.task import ROOT

DIGEST='06f4a18a5a5d5b1517227377b2908a2bb818f3d1489ba5729c4dad2ccfc16084'
LABELS=('drift','run_turn','turn')

def extract(path):
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=DIGEST:
        with ZipFile(BytesIO(data)) as z:
            data=z.read(next(n for n in z.namelist() if n.endswith('RIB_MITO31_Mendeley_Data_FINAL.zip')))
    if hashlib.sha256(data).hexdigest()!=DIGEST:
        raise ValueError('source checksum')
    with ZipFile(BytesIO(data)) as z:
        names=sorted(n for n in z.namelist() if 'IMU' in n and n.endswith('.TXT') and '/01_raw_data/' in n)
        if len(names)!=3:
            raise ValueError('source layout')
        for name,tag in zip(names,LABELS):
            yield tag,z.read(name)

def angles(raw):
    # An attitude immediately precedes GGA in the device's repeating message group.
    rows=[]
    pending=[]
    for line in raw.decode('latin1').splitlines():
        if line.startswith('$PRDID,'):
            pending.append(line)
        if line.startswith('$GPGGA,'):
            try:
                x=line.split(',',2)[1]
                if len(x)!=9 or x[6]!='.':
                    raise ValueError('clock')
                t=100*(int(x[:2])*3600+int(x[2:4])*60+int(x[4:6]))+int(x[7:])
                if not 0<=t<8640000:
                    raise ValueError('clock')
            except ValueError:
                t=-1
            try:
                if len(pending)!=1:
                    raise ValueError('missing attitude')
                pitch,roll,yaw=map(float,pending[0].split(',')[1:])
                if not (-90<=pitch<=90 and -180<=roll<=180 and 0<=yaw<=360):
                    raise ValueError('invalid angles')
            except ValueError:
                pitch=roll=yaw=np.nan
            rows.append((t,yaw,pitch,roll))
            pending=[]
    a=np.array(rows)
    return a[:,0].astype(int),a[:,1:]

def rotation(deg):
    # Z-Y-X body to world. No absolute attitude or position is exported.
    y,p,r=np.deg2rad(deg).T
    a,b,c=np.cos([y,p,r])
    d,e,f=np.sin([y,p,r])
    return np.stack([a*b,a*e*f-d*c,a*e*c+d*f,
                     d*b,d*e*f+a*c,d*e*c-a*f,-e,b*f,b*c],-1).reshape(-1,3,3)

def body_rate(a,dt):
    m=rotation(a)
    q=m[:-1].transpose(0,2,1)@m[1:]
    v=(q-q.transpose(0,2,1))[:,[2,0,1],[1,2,0]]*.5
    c=np.clip((np.trace(q,axis1=1,axis2=2)-1)*.5,-1,1)
    theta=np.arctan2(np.linalg.norm(v,axis=1),c)
    return np.rad2deg(v/np.sinc(theta[:,None]/np.pi))/dt[:,None]

def process(raw):
    t,a=angles(raw)
    origin=t[t>=0][0]
    t=t-origin
    # Each 100 ms bin uses only rates whose final sample has arrived by its right edge.
    n=int(t.max()//10)
    dt=np.diff(t)
    good=(dt>=1)&(dt<=4)
    rates=body_rate(a,np.where(good,dt,.02)*.01)
    good&=np.isfinite(rates).all(1)
    bin_id=(t[1:]-1)//10
    active=(bin_id>=0)&(bin_id<n)
    count=np.bincount(bin_id[active],minlength=n)
    ok=(count>=3)&(count<=6)
    ok[bin_id[active&~good]]=False
    target=active&good
    idx=bin_id[target]
    speed=rates[target]
    def mean(x):
        return np.bincount(idx,weights=x,minlength=n)/np.maximum(count,1)
    g=np.stack([mean(v) for v in speed.T],1)
    y=np.sqrt(mean((speed**2).sum(1)))
    ix=np.arange(0,n-30,50)
    passed=ix[ok[ix[:,None]+np.arange(31)].all(1)]
    if not len(passed):
        raise ValueError('empty recording')
    data=dict(ix=passed+19,g=g[passed[:,None]+np.arange(29)].astype('f'),
              speed=y[passed[:,None]+np.arange(21,31)].astype('f'))
    meta=dict(rows=len(t),interval_20ms=int(sum(dt==2)),interval_30ms=int(sum(dt==3)),
              potential=len(ix),excluded=len(ix)-len(passed),included=len(passed),
              sha256=hashlib.sha256(raw).hexdigest())
    return data,meta

def main():
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    a=p.parse_args()
    out=ROOT/'data/mito14'
    out.mkdir(exist_ok=True)
    report={}
    for name,raw in extract(a.archive):
        data,meta=process(raw)
        np.savez_compressed(out/(name+'.npz'),**data)
        report[name]=meta
    (ROOT/'docs/v14/mito.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
if __name__=='__main__':
    main()
