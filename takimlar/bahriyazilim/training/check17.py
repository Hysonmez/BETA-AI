"""Offline release checks. No training, network or access to a sensor."""
import argparse,csv,json,tempfile
import numpy as np
from pathlib import Path
from .replay17 import DOC,OLD,NEW,verify,run,cases
from .panel17 import read,extract,BOARD
from src.wave17 import Settings
from .choose17 import choose
from .durability17 import rows,origin

def check():
    lock=verify()
    trace,meta=read(BOARD)
    if meta['lock']!=lock or meta['machine']!='aarch64':raise ValueError('source')
    extract(trace,meta)
    if sum(len(x) for x in trace.values())!=34170:raise ValueError('scope')
    cfg,_=choose()
    if cfg!=Settings.load():raise ValueError('cannot reproduce model selection')
    status=json.loads((BOARD/'v17-durum.json').read_text())
    if status['durum']!='basarili':raise ValueError('reference harness')
    actual=status['sonuc']
    d=meta['summary']['v17.legacy']
    if actual['ornek_sayisi']!=3286 or abs(actual['metrik_degeri']-d['gain'])>1e-6:raise ValueError('metric')
    for key,col in [('late','late'),('wrong','wrong'),('on_time_correct','correct'),('approved','yes')]:
        if actual['ek_metrikler'][key]!=d[col]:raise ValueError(key)
    if any(a!=b for a,b in zip(rows(),origin(),strict=True)):raise ValueError('sensor export')
    print('V1.7: locked configuration, raw decisions, harness, sensor export OK')
    return trace

def compare(ref,other):
    if set(ref)!=set(other):raise ValueError('keys')
    maxerr=0.
    n=0
    for k in ref:
        a,b=ref[k],other[k]
        np.testing.assert_array_equal(a[:,:3],b[:,:3],err_msg=k)
        np.testing.assert_array_equal(a[:,5:9],b[:,5:9],err_msg=k)
        np.testing.assert_allclose(a[:,3:5],b[:,3:5],atol=1e-4,rtol=1e-4,err_msg=k)
        maxerr=max(maxerr,float(abs(a[:,3:5]-b[:,3:5]).max()))
        n+=len(a)
    print('O1 match',n,maxerr)
    return n,maxerr

def all_checks():
    ref=check()
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'local'
        run(path,('v14','v16','v17'),OLD+NEW)
        return compare(ref,read(path)[0])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--full',action='store_true')
    args=p.parse_args()
    if args.full:all_checks()
    else:check()
