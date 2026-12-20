"""Generate the offline methods explorer from decision logs and the exploratory sweep."""
import json
import csv
from .final21 import DOC,ROOT


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def build():
    collected={}
    for archive in ('pos','known','gxmti'):
        folder=DOC/archive
        primary={}
        for r in rows(folder/'comparison.csv'):
            if r['group']!='all':continue
            primary.setdefault(r['motion'],{})[r['method']]=[
                float(r[k]) if r[k] else None for k in
                ('n','reachable','correct','wrong','mean_wait_ms','mae','p95_wait_ms')]
        curves={}
        for r in rows(folder/'curve/curve.csv'):
            curve=curves.setdefault(r['method'],[])
            if len(curve)!=round(float(r['cut'])*100):raise ValueError('missing point')
            curve.append([int(r['correct']),int(r['wrong'])])
        for model,values in curves.items():
            if values[-1]!=primary['all'][model][2:4]:raise ValueError('control')
        collected[archive]=dict(primary=primary,curves=curves)
    contents=(ROOT/'training/report_final21.template').read_text()
    result=contents.replace('__DATA__',json.dumps(collected,separators=(',',':'),allow_nan=False))
    (ROOT/'STABIL-KARSILASTIRMA.html').write_text(result)


if __name__=='__main__':build()
