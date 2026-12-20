"""Rebuild the final paired ablations without changing the frozen predictor."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from .replay17 import DOC, OLD, NEW, run

def summarize(*directories):
    summary = {}
    for path in directories:
        data=json.loads((Path(path)/'metrics.json').read_text())
        for key,stats in data['summary'].items():
            if key.split('.')[0] not in ('v17','static','control'):
                continue
            if key in summary:
                raise ValueError('duplicate group')
            summary[key]={k:stats[k] for k in ('n','yes','correct','wrong','late','gain')}
    if len(summary)!=27:
        raise ValueError('incomplete selection')
    board=json.loads((DOC/'board/metrics.json').read_text())['summary']
    for group in OLD+NEW:
        key='v17.'+group
        for field,n in summary[key].items():
            if board[key][field]!=n:
                raise ValueError((key,field))
    return summary

if __name__=='__main__':
    with TemporaryDirectory() as d:
        out=Path(d)/'local'
        run(out,('static','control'),OLD+NEW)
        if summarize(DOC/'board',out)!=json.loads((DOC/'ablation.json').read_text()):
            raise ValueError('ablation changed')
        print('Ablation check OK')
