"""One offline command. Runs the GRU and quality network and re-scores all 11 folds."""
import json,hashlib,sys,unittest
from pathlib import Path
import numpy as np
from src.task import ROOT
from src.evaluate10 import evaluate
from src.quality11 import Scorer
from .score11 import report
from .archive11 import evaluate as archive
from .audit11 import audit,EVIDENCE
from .guard11 import run as guard

def verify(manifest):
    count=0
    for line in manifest.read_text().splitlines():
        digest,key=line.split(None,1)
        f=(ROOT/key).resolve()
        if not f.is_relative_to(ROOT) or not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=digest:
            raise ValueError(f'checksum mismatch {key}')
        count+=1
    if not count:
        raise ValueError('empty manifest')

def run():
    for filename in ('dosyalar.sha256','docs/plan11.sha256','docs/juri/plan.sha256'):
        verify(ROOT/filename)
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
    tests=unittest.TextTestRunner(verbosity=0).run(suite)
    if not tests.wasSuccessful():
        raise RuntimeError('unit tests')
    out=ROOT/'run/juri11'
    main=evaluate(ROOT/'test-seti',out)
    current=json.loads((out/'kararlar.json').read_text())['rows']
    previous=json.loads((ROOT/'docs/card10/kararlar.json').read_text())['rows']
    keys=('key','ix','slot','decision')
    if len(current)!=3286 or [[r[k] for k in keys] for r in previous]!=[[r[k] for k in keys] for r in current]:
        raise RuntimeError('offline GRU decisions differ from O1-05')
    fixed,probes=report('confirm',Scorer())
    old=json.loads((ROOT/'docs/evidence11/quality11-confirm-cpu-probes.json').read_text())
    def decisions(p):
        return [(x['i'],x['ix'],x['index']['neural']) for x in p]
    if decisions(probes)!=decisions(old) or fixed['all']['n']!=182:
        raise RuntimeError('paired packet mismatch')
    cross=audit(EVIDENCE/'folds11')
    checks=guard()
    archived=archive([12,13])
    result=dict(context='local_cpu_replay',tests=tests.testsRun,official_input=main,quality=fixed,
                folds=cross,guard=checks,archive=archived)
    (out/'rapor.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    base=fixed['all']['methods']
    m=cross['all']['methods']
    print(f"GRU | 3286/3286 O1 kararlarıyla eşleşti · hareket azalması %{main['metrik_degeri']:.2f}")
    print(f"Sabit ağ | 182 istek · ilk pakete göre hata azalması %{base['neural']['gain']:.2f} · düşük hız kuralına göre %{base['slow']['neural_gain']:.2f}")
    print(f"Seyir bazlı çapraz kontrol | {cross['all']['n']} istek · düşük hız kuralına göre %{m['slow']['gain']:.2f} · doğrusal modele göre %{m['linear']['gain']:.2f}")
    print(f"Akış kontrolü | {checks['retained']}/{checks['requests']} kabul · {checks['accepted_faults']}/{checks['injections']} yapay hata kabulü")
    print('Ayrıntılar  run/juri11/rapor.json')

if __name__=='__main__':
    run()
