"""Read only IMU or Norbit records in consecutive initial chunks of the POS Beach Pond archive.

Krasnosky, Roman & Casagrande, IJRR. https://doi.org/10.1177/02783649211044749
The archive (not included) is available from https://seaward.science/data/pos/
Use --mib to repeat a partial download byte-for-byte on a full archive.
The derived arrays contain neither navigation fixes nor absolute time.
"""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path
from struct import unpack_from

import numpy as np
from .source21 import fields, number, records

URL='https://seaward.science/files/pos-datasets/bag/beach_pond.tar.gz'
IMU=b'/nav/sensors/microstrain/imu/raw'
SONAR=b'/norbit/detections'
FORMATS={IMU:b'6a62c6daae103f4ff57a132d6f95cec2',SONAR:b'1158d486dd51d683ce2f1be655c3c181'}

class Prefix:
    """Only the first n bytes count even if a download is still running."""
    def __init__(self,f,n):
        self.f=f
        self.remain=n
        self.h=hashlib.sha256()
    def read(self,n):
        b=self.f.read(min(self.remain,n))
        if len(b)!=min(self.remain,n):
            raise EOFError('prefix exceeds available archive')
        self.h.update(b)
        self.remain-=len(b)
        return b

def chunks(f):
    if f.read(13)!=b'#ROSBAG V2.0\n':
        raise ValueError('invalid ROS archive')
    while True:
        n=f.read(4)
        if len(n)!=4:return
        size=number(n)
        if not 0<size<2**20:raise ValueError('header')
        hdr=f.read(size+4)
        if len(hdr)<size+4:return
        meta=fields(memoryview(hdr)[:size])
        size=number(hdr,size)
        if size>2**26:raise ValueError('payload')
        raw=f.read(size)
        if len(raw)!=size:return
        if meta[b'op']==b'\x05':
            if meta[b'compression']!=b'none' or len(raw)!=number(meta[b'size']):
                raise ValueError('unexpected ROS compression')
            yield memoryview(raw)

def complete_chunks(f,prefix):
    # A bounded prefix ends at an arbitrary compressed byte. Reject all
    # processing errors except the final incomplete record at that boundary.
    try:
        yield from chunks(f)
    except tarfile.ReadError as err:
        if prefix.remain or str(err)!='unexpected end of data':raise

def packets(chunks,topic):
    keys=set()
    for chunk in chunks:
        for h,msg in records(chunk,0):
            if h[b'op']==b'\x07' and h[b'topic']==topic:
                meta=fields(msg)
                if meta[b'md5sum']!=FORMATS[topic]:raise ValueError('unknown ROS type')
                if topic==IMU and not all(v in meta[b'message_definition'] for v in (b'rad/sec',b'm/s^2')):
                    raise ValueError('unexpected units')
                keys.add(h[b'conn'])
            if h[b'op']==b'\x02' and h[b'conn'] in keys:
                seq,s,ns,n=unpack_from('<4I',msg,0)
                if ns>=10**9:raise ValueError('bad sample time')
                yield seq,s*10**9+ns,msg[16+n:]

def roughness(points):
    """Median absolute vertical residual against the dominant horizontal line."""
    x,y,z=points.T
    k=np.isfinite(points).all(axis=1)&(z!=0)&(np.hypot(x,y)<=.5*abs(z))
    if k.sum()<10:return np.nan
    horizontal=points[k,:2]
    horizontal-=horizontal.mean(axis=0)
    w,axes=np.linalg.eigh(horizontal.T@horizontal)
    if w[-1]<=1.e-12:return np.nan
    h=horizontal@axes[:,-1]
    residual=z[k]-z[k].mean()
    residual-=h*(h@residual)/(h@h)
    return float(np.median(abs(residual)))

def sonar_score(msg):
    height,width,n=unpack_from('<III',msg,0)
    if n>50:raise ValueError('field count')
    offset=12
    schema={}
    for _ in range(n):
        length=number(msg,offset)
        offset+=4
        key=msg[offset:offset+length].tobytes()
        offset+=length
        schema[key]=unpack_from('<IBI',msg,offset)
        offset+=9
    big,step,row,bytes_=unpack_from('<BIII',msg,offset)
    offset+=13
    if big or height!=1 or width*step!=row or row!=bytes_ or len(msg)!=offset+bytes_+1:
        raise ValueError('unsupported layout')
    if any(schema[k]!=(i*4,7,1) for i,k in enumerate((b'x',b'y',b'z'))):
        raise ValueError('coordinates')
    return roughness(np.ndarray((width,3),dtype='<f4',buffer=msg,offset=offset,strides=(step,4)).astype(float))

def read(f,sonar):
    clocks=[]
    seqs=[]
    data=[]
    origin=None
    with tarfile.open(fileobj=f,mode='r|gz',bufsize=2**18) as tf:
        for member in tf:
            if member.name!='beach_pond/beach_pond.bag':continue
            with tf.extractfile(member) as raw:
                for seq,t,msg in packets(complete_chunks(raw,f),SONAR if sonar else IMU):
                    if origin is None:origin=t
                    if t-origin>3600*10**9:break
                    clocks.append(t)
                    if sonar:
                        data.append(sonar_score(msg))
                    else:
                        seqs.append(seq)
                        if len(msg)!=296:raise ValueError('IMU payload size')
                        data.append(unpack_from('<3d',msg,104)+unpack_from('<3d',msg,200))
            break
    if origin is None:raise ValueError('no sensor samples')
    t=np.asarray(clocks,dtype='int64')
    if (np.diff(t)<=0).any():raise ValueError('non-monotone sensor')
    x=np.array(data,float)
    if not sonar:
        if not np.isfinite(x).all():raise ValueError('invalid IMU')
        x[:,:3]=np.rad2deg(x[:,:3])
        x=x.astype('<f4')
    return t,x,np.array(seqs,dtype=np.int64)

def build(src,out,mib,sonar=False):
    size=mib*(2**20)
    if src.stat().st_size<size:raise ValueError('archive is too short')
    with src.open('rb') as raw:
        prefix=Prefix(raw,size)
        t,x,seq=read(prefix,sonar)
        while prefix.remain:prefix.read(2**20)
    dt=np.diff(t)
    if sonar:
        with src.open('rb') as raw:
            imu_t,_,_=read(Prefix(raw,4*2**20),False)
        t=t-imu_t[0]
    else:
        t=t-t[0]
    meta=dict(source=URL,doi='https://doi.org/10.1177/02783649211044749',prefix_bytes=size,
              sha256=prefix.h.hexdigest(),rows=len(t),duration_s=float((t[-1]-t[0])*1e-9),
              topic=(SONAR if sonar else IMU).decode(),dt_ns=[int(v) for v in np.percentile(dt,[0,50,100])],
              time_source='ROS Header.stamp relative to first raw IMU sample')
    if sonar:
        arrays={'t':t,'value':x}
        meta['invalid']=int(np.sum(~np.isfinite(x)))
    else:
        miss=np.diff(seq)!=1
        gap=(dt<=5000000)|(dt>=15000000)
        if np.any(miss&~gap):raise ValueError('sequence gap not reflected by clock')
        cuts=np.r_[0,1+np.where(gap)[0],len(t)]
        arrays={'t':t,'x':x}
        meta.update(sequence_gaps=int(miss.sum()),timing_gaps=int(gap.sum()),
                    max_run_sec=float(np.max(t[cuts[1:]-1]-t[cuts[:-1]])*1e-9),
                    layout='gyro xyz deg/s, accel xyz m/s²')
    with out.open('xb') as handle:np.savez_compressed(handle,**arrays)
    meta['derived_sha256']=hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix('.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(meta,ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    p.add_argument('npz',type=Path)
    p.add_argument('--mib',type=int,required=True)
    p.add_argument('--sonar',action='store_true')
    a=p.parse_args()
    build(a.archive,a.npz,a.mib,a.sonar)
