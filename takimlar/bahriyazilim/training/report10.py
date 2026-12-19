"""Verify published V1.0 decisions against a fresh run, excluding machine-dependent timings."""
import numpy as np, json, hashlib
from src.task import ROOT
def read(p):return json.loads((ROOT/p).read_text())
def compare(a,b):
    assert len(a)==len(b)==3286
    for x,y in zip(a,b):
        for k in ['key','ix','decision','slot','cause','past']:
            if x[k]!=y[k]:raise ValueError((x['key'],x['ix'],k))
        if not np.allclose([x[k] for k in ('estimate','upper','measured')],[y[k] for k in ('estimate','upper','measured')],atol=.00005,rtol=.00005):
            raise ValueError('mismatch')
def main():
    compare(read('docs/card10/kararlar.json')['rows'],read('run/results10/kararlar.json')['rows'])
    for k in ('fresh10','external10'):
        a,b=[read(q+'/'+k+'.json') for q in ['docs/card10','run']]
        if k=='fresh10':
            for s in a:
                for m in ('v09','v10'):
                    for key in ['accepted','wrong','missed','n','good']:
                        assert a[s][m][key]==b[s][m][key],(s,m,key)
        else:
            assert len(a['rows'])==len(b['rows'])==173
            for x,y in zip(a['rows'],b['rows']):
                assert x['decision']==y['decision'] and x['gru']['slot']==y['gru']['slot']
    print('Kararlar ve öneriler doğrulandı. Ana 3286, yeni 481, H2OmniX 173.')
if __name__=='__main__':main()
