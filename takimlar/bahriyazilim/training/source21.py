"""Extract a fixed consecutive prefix of a new ROS1 boat trial without an installed ROS.

Daniel Filipe Campos, ROAM@CRAS, SENSE /imu/data, https://doi.org/10.25747/66gt-m481
Source and derived motion data CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/
The dataset repository names the Xsens and license, at
https://github.com/danielfbcampos/ROAM-CRAS. The ROS connection header specifies
radians per second and metres per second squared. Only complete messages in
complete uncompressed chunks are read. No navigation or image output.
"""
import argparse
import hashlib
import json
from pathlib import Path
from struct import unpack_from
import numpy as np

URL = ('https://rdm.inesctec.pt/dataset/a5e032b6-dd33-4d06-a176-e97e9871fccf/'
       'resource/89088eb0-7733-4389-8993-c0ebbc6f6bc1/download/harbor0.bag')
SIZE = 734479771


def number(data, pos=0):
    return unpack_from('<I', data, pos)[0]


def fields(data):
    result = {}
    i = 0
    while i < len(data):
        n = number(data, i)
        i += 4
        if i+n > len(data) or n == 0:
            raise ValueError('bad field size')
        k,v = data[i:i+n].tobytes().split(b'=',1)
        result[k] = v
        i += n
    return result


def records(data, pos, prefix=False):
    while pos < len(data):
        if prefix and pos+4 > len(data):
            break
        n = number(data,pos)
        start = pos+4+n
        if prefix and start+4 > len(data):
            break
        end = start+4+number(data,start)
        if end > len(data):
            if prefix:
                break
            raise ValueError('partial inner record')
        yield fields(data[pos+4:start]),data[start+4:end]
        pos = end


def read(blob):
    if blob[:13] != b'#ROSBAG V2.0\n':
        raise ValueError('ROS1 bag format')
    rows = []
    conn = None
    for header,chunk in records(memoryview(blob),13,prefix=True):
        if header[b'op'] != b'\x05':
            continue
        if header[b'compression'] != b'none' or number(header[b'size']) != len(chunk):
            raise ValueError('unsupported chunk')
        for h,m in records(chunk,0):
            if h[b'op']==b'\x07' and h[b'topic']==b'/imu/data':
                meta = fields(m)
                if (meta[b'type'] != b'sensor_msgs/Imu' or meta[b'md5sum'] != b'6a62c6daae103f4ff57a132d6f95cec2'
                      or b'rad/sec' not in meta[b'message_definition'] or b'm/s^2' not in meta[b'message_definition']):
                    raise ValueError('unexpected units or message')
                conn = h[b'conn']
            elif h[b'op']==b'\x02' and h[b'conn']==conn:
                seq,sec,ns,n = unpack_from('<4I',m,0)
                o = 16+n
                if o+296 != len(m) or ns>=1_000_000_000:
                    raise ValueError('invalid packet')
                rows.append((seq,sec*1_000_000_000+ns,*unpack_from('<3d',m,o+104),
                             *unpack_from('<3d',m,o+200)))
    if not rows:
        raise ValueError('no Xsens packets')
    seq,t = np.array([r[:2] for r in rows],dtype=np.int64).T
    x = np.array([r[2:] for r in rows],dtype=np.float64)
    if not np.isfinite(x).all() or (np.diff(t)<=0).any() or (np.diff(seq)<=0).any():
        raise ValueError('invalid stream')
    x[:,:3] = np.rad2deg(x[:,:3])
    return seq,t-t[0],x


def build(blob,out):
    seq,t,x=read(blob)
    if not 4_500_000 < np.median(np.diff(t)) < 5_500_000:
        raise ValueError('not a 200 Hz signal')
    cut=np.nonzero((np.diff(seq)!=1)|(np.diff(t)>9_000_000)|(np.diff(t)<1_000_000))[0]+1
    cuts=np.r_[0,cut,len(t)]
    out.mkdir(exist_ok=False,parents=True)
    seg=[]
    for i,(a,b) in enumerate(zip(cuts[:-1],cuts[1:])):
        # Preserve actual sampling times. A pair is available only at the second timestamp.
        end=np.arange(a+1,b,2)
        if len(end)<300:
            continue
        stamp=t[end]
        z=((x[end-1]+x[end])*.5).astype('<f4')
        part=out/f'sense{i:02d}.npz'
        np.savez(part,t_ns=stamp,x=z)
        seg.append(dict(name=part.name,rows=len(z),requests=(len(z)-300)//500+1,
                        start=int(a),stop=int(b),sha256=hashlib.sha256(part.read_bytes()).hexdigest()))
    manifest=dict(source='ROAM@CRAS, Daniel Filipe Campos, INESC TEC, 2020',vessel='SENSE',
          doi='https://doi.org/10.25747/66gt-m481',url=URL,
          license='https://creativecommons.org/licenses/by-sa/4.0/',
          repository='https://github.com/danielfbcampos/ROAM-CRAS',
          changes='Extract only Xsens MTi-30 /imu/data. Convert gyro xyz rad/s to deg/s. Keep acceleration xyz in m/s². Relative nanoseconds at the end of each nonoverlapping two-reading average. No location, imagery or absolute time. Split at missing packets or abnormal intervals, discard runs under 300 pairs.',
          role='held_out_one_short_trial',bytes_read=len(blob),file_bytes=SIZE,
          bytes_sha256=hashlib.sha256(blob).hexdigest(),raw_count=len(t),duration_s=float(t[-1]*1.e-9),
          median_dt_ns=int(np.median(np.diff(t))),breaks=len(cut),segments=seg)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('bag',type=Path)
    p.add_argument('new_output_directory',type=Path)
    p.add_argument('--bytes',type=int,default=SIZE)
    a=p.parse_args()
    if not 0<a.bytes<=SIZE:
        p.error('invalid range')
    with a.bag.open('rb') as f:
        data=f.read(a.bytes)
    if len(data)!=a.bytes:
        p.error('short file')
    print(build(data,a.new_output_directory))
