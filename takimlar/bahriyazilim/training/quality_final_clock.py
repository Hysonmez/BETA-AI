"""Explicit clock exclusion for the Beach Pond Norbit epoch fault, with no timestamp repair."""
from pathlib import Path
import argparse
import hashlib
import json
import tarfile
import numpy as np
from .quality_final_pond import Prefix, packets, complete_chunks, SONAR, IMU, sonar_score
from .quality_final import DOC

def valid_clocks(t,end):
    """Mark the first returning packet invalid so that no request skips the hole."""
    keep=(t>=-10**9)&(t<=end+10**9)
    if not (keep[0] and keep[-1]) or np.sum(keep[1:]&~keep[:-1])!=1:
        raise ValueError('unexpected clock fault')
    rows=np.where(keep)[0]
    if (np.diff(t[rows])<=0).any():raise ValueError('clock disorder')
    return rows,int(np.flatnonzero(np.diff(rows)>1)[0])+1

def build(src,motion,out):
    info=json.loads(motion.with_suffix('.json').read_text())
    if hashlib.sha256(motion.read_bytes()).hexdigest()!=info['derived_sha256']:raise ValueError('IMU changed')
    with np.load(motion,allow_pickle=False) as f:end=int(f['t'][-1])
    with src.open('rb') as raw:
        prefix=Prefix(raw,info['prefix_bytes'])
        vals=[]
        times=[]
        with tarfile.open(fileobj=prefix,mode='r|gz',bufsize=2**18) as tf:
            for member in tf:
                if member.name!='beach_pond/beach_pond.bag':continue
                with tf.extractfile(member) as f:
                    for _,t,msg in packets(complete_chunks(f,prefix),SONAR):
                        times.append(t)
                        vals.append(sonar_score(msg))
                break
        while prefix.remain:prefix.read(2**20)
        if prefix.h.hexdigest()!=info['sha256']:raise ValueError('archive changed')
    with src.open('rb') as raw:
        prefix=Prefix(raw,4*2**20)
        with tarfile.open(fileobj=prefix,mode='r|gz',bufsize=2**18) as tf:
            for member in tf:
                if member.name=='beach_pond/beach_pond.bag':
                    with tf.extractfile(member) as f:
                        _,origin,_=next(packets(complete_chunks(f,prefix),IMU))
                    break
    source=np.array(times,dtype=np.int64)-origin
    rows,return_index=valid_clocks(source,end)
    t=source[rows]
    value=np.array(vals)[rows]
    value[return_index]=np.nan
    meta={k:info[k] for k in ('source','doi','prefix_bytes','sha256','time_source')}
    meta.update(topic=SONAR.decode(),total_packets=len(source),bad_clock=len(source)-len(rows),
                recovered_after=int(t[return_index]),last_before=int(t[return_index-1]),
                excluded_reentry=1,other_invalid=int((~np.isfinite(value)).sum())-1)
    with out.open('xb') as handle:np.savez_compressed(handle,t=t,value=value)
    meta['derived_sha256']=hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix('.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
    print(meta)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('archive','imu','out'):p.add_argument(name,type=Path)
    a=p.parse_args()
    build(a.archive,a.imu,a.out)
