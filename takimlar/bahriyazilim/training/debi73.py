"""Keep tank ceiling, inputs and feedback controller fixed. Change only outflow."""
import argparse
from pathlib import Path
import json
from lab73 import Detector, trial


def compare(engine):
    net=Detector(engine)
    runs=[trial(net,'baskin',True,c,40) for c in (0.,.4,1.,1.6)]
    if any(r['blind_pump_frames'] or r['invalid_as_normal'] for r in runs):
        raise RuntimeError('Geçersiz giriş sınıflaması')
    return dict(engine=net.mode,seconds=40,trials=runs)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--motor',choices=['cpu','tidl8'],default='cpu')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    result=compare(a.motor)
    with a.out.open('x') as f:
        json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')
