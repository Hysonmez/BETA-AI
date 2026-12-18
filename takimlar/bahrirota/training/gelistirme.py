"""Run a development session separately without mixing it into the challenge test set."""
from pathlib import Path
import argparse
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from prova import score


def evaluate(source,out):
    files=sorted(source.glob('*.npz'))
    if not files:raise ValueError('Geliştirme kaydı bulunamadı')
    seen=set()
    for path in files:
        with np.load(path,allow_pickle=False) as d:
            if str(d['bolum'])!='gelistirme' or not str(d['oturum']).strip():
                raise ValueError('Yalnızca geliştirme kliplerini seçin')
            sha=str(d['video_sha256'])
            if sha in seen:raise ValueError('Aynı video iki defa verilmiş')
            seen.add(sha)
    return score(files,out,'cpu','gelistirme')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dizin',type=Path)
    p.add_argument('cikti',type=Path)
    a=p.parse_args()
    evaluate(a.dizin,a.cikti)
