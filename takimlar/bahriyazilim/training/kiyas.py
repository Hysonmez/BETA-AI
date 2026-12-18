"""Compare the detectors with the same tracker and data."""
import argparse,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from prova import run
from aqua import ROOT
p=argparse.ArgumentParser()
p.add_argument('out',type=Path)
p.add_argument('--source',type=Path,default=ROOT/'test-seti')
p.add_argument('--tidl',action='store_true')
a=p.parse_args()
modes=['edge','lr','cpu']+(['tidl8'] if a.tidl else [])
items={mode:run(a.source,a.out/mode,mode) for mode in modes}
(a.out/'kiyas.json').write_text(json.dumps(items,indent=2,allow_nan=False)+'\n')
