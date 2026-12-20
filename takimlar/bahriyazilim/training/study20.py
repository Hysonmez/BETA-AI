"""Reproduce frozen V2.0 study. The independent voyage is never used for selection."""
from pathlib import Path
import argparse,json,csv,hashlib
from .replay20 import run,ROOT,ALL,FOLDER
from .import_voyage20 import voyages

DOC=ROOT/'docs/v20'
NEW=ROOT/'data/dimda20'
STUDY=(('primary','balanced',''),('strict','strict',''),('without_new','without_new',''),
       ('pohang','balanced','extended1'),('sea','balanced','extended2'),('thin','balanced','thin'))

def verify():
    p=DOC/'locked.sha256'
    for line in p.read_text().splitlines():
        digest,name=line.split('  ',1)
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('V2.0 input changed '+name)
    return hashlib.sha256(p.read_bytes()).hexdigest()

def study(out):
    sha=verify()
    out.mkdir(parents=True,exist_ok=False)
    (out/'lock.txt').write_text(sha+'\n')
    comparison=[]
    for name,profile,path in STUDY:
        folder=out/name
        groups=ALL if name=='primary' else ('prior','seen','holdout')
        run(folder,groups,FOLDER/path,NEW,profile)
        for group,m in json.loads((folder/'metrics.json').read_text()).items():
            comparison.append(dict(profile=name,group=group,**m))
    with (out/'compare.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(comparison[0]),lineterminator='\n')
        w.writeheader();w.writerows(comparison)
    verify()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    study(p.parse_args().out)
