"""Prepare the offline audit without OS logs, absolute paths, board access data or raw media."""
from pathlib import Path
import argparse
import json
import gzip
import hashlib
import shutil
from .health16 import process,dump,check_guarded,DOC
from .verify_demo16 import audit
from src.task import ROOT

def emit(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def build(root,guarded=False):
    sub='liveguard' if guarded else 'long16'
    dest=DOC/sub
    dest.mkdir(exist_ok=True,parents=True)
    src=root/sub
    for item in ['summary.json']+([] if guarded else ['load.json']):
        shutil.copyfile(src/item,dest/item)
    infile=src/'events.jsonl'
    raw=infile.read_bytes()
    for word in (b'/home/',b'/Users/',b'PRIVATE KEY',b'@',b'://'):
        if word in raw:raise ValueError('unexpected input')
    with (dest/'events.jsonl.gz').open('wb') as f,gzip.GzipFile(fileobj=f,mode='wb',mtime=0) as gz:
        gz.write(raw)
    emit(dest/'source.json',dict(sha256_uncompressed=hashlib.sha256(raw).hexdigest(),bytes=len(raw)))
    if guarded:
        print('guarded',check_guarded(dest))
        return
    summary,mins=process(dest)
    dump(DOC,summary,mins)
    print('audited long16',len(mins),summary['missed_in_blocks'])
    folder=DOC.parent/'demo'
    folder.mkdir(exist_ok=True)
    for name in ('release14','pair16'):
        f=ROOT/'run'/(name+'.jsonl')
        results=audit(f,infile)
        print(name,results['models'])
        if not results['imu_log_checked']:raise ValueError('missing IMU reference')
        shutil.copyfile(f,folder/f.name)
        emit(folder/(name+'.json'),results)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--guarded',action='store_true')
    a=p.parse_args()
    build(a.root,a.guarded)
