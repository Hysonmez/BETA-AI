"""Fixed V1.9, block-only confidence decomposition and separate 40 Hz diagnostic.

Never alters models, operating points or reference traces. CPU replay only.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from src.fusion19 import LIMIT, Uncertainty, ROOT
from src.team19 import Team
from . import extra16 as archive
from . import replay19 as previous

DOC = ROOT/'docs/v110/ext'
DATA = ROOT/'data/ext110'
GROUPS = ('external','mito','novel','seafar')
FIELDS = ('full','gate_off','wave_margin','no_risk','unadapted','no_risk_unadapted')
ID = {key:i for i,key in enumerate(previous.COLS)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(cache):
    """Only archive-provided angular rates, contemporaneous V1.6 labels checked."""
    raw,source = archive.source(cache)
    a = archive.prepare(raw)
    archive.validate(a)
    key,ix,g,y,t = next(archive.datasets())
    for v,w in ((ix,a['ix']), (g,a['g']), (y,a['y'][:,21:]),
                (t,a['t'][:,21:]-a['t'][:,21:22])):
        np.testing.assert_array_equal(v,w)
    # Ends at sample 79+4*j. Slot 0 needs 47..79. Slot 8 needs 79..111.
    pos = (ix[:,None]-19)*4 + np.arange(47,112)
    x = np.rad2deg(raw[pos]).astype('<f4')
    DATA.mkdir(parents=True,exist_ok=True)
    target = DATA/'gyro40.npz'
    np.savez_compressed(target,x=x,ix=ix.astype('<i8'))
    meta = dict(key=key, n=len(ix), hz=40, unit='degree/s', timing='nominal',
                doi=source['doi'], credit=source['credit'], license=source['license'],
                terms=source['terms'], source_sha256=source['files']['Gyro.txt']['sha256'],
                sha256=sha(target))
    (DATA/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')


def load40(ix,g,y):
    path = DATA/'gyro40.npz'
    meta = json.loads((DATA/'manifest.json').read_text())
    if (sha(path)!=meta['sha256'] or meta['source_sha256']!=archive.SOURCE['Gyro.txt'][1]
            or meta['license']!='cc-by-4.0' or meta['doi']!=archive.DOI):
        raise ValueError('40 Hz source changed')
    with np.load(path,allow_pickle=False) as z:
        if sorted(z.files)!=['ix','x'] or not np.array_equal(z['ix'],ix):
            raise ValueError('40 Hz window identifiers')
        x = z['x']
    if x.shape!=(len(ix),65,3) or x.dtype!=np.float32 or not np.isfinite(x).all():
        raise ValueError('40 Hz angular-rate format')
    blocks = x[:,1:].astype('d').reshape(-1,16,4,3)
    np.testing.assert_allclose(blocks.mean(2),g[:,12:28],atol=2e-6,rtol=2e-6)
    np.testing.assert_allclose(np.sqrt(np.square(blocks[:,9:]).sum(3).mean(2)),
                               y[:,:7],atol=2e-6,rtol=2e-6)
    return x


def interpolate(x):
    """Each last sample exactly coincides with an existing 40 Hz timestamp."""
    a = np.asarray(x,dtype='d')
    if a.ndim!=3 or a.shape[1:]!=(65,3) or not np.isfinite(a).all():
        raise ValueError('expected vector rate histories')
    fifths = 2+2*np.arange(160)
    left = fifths//5
    right = (fifths+4)//5
    w = (fifths%5)[None,:,None]*.2
    return ((1-w)*a[:,left]+w*a[:,right]).astype('f')


class Probe(Team):
    """Track a second tail calibration only after the actual chosen target closes."""
    def __init__(self):
        self.records=[]
        super().__init__('blocks')

    def reset(self):
        super().reset()
        self.other=Uncertainty()

    def step(self,history,slot,raw=None):
        row = super().step(history,slot,raw)
        if row['state']=='selected':
            wave = self.taps[0].z[0]
            self.tail = max(.025+.05*float(wave[0]),float(wave[21])-float(wave[0]))
            q = self.cfg['q']
            bound = row['mix']+q*self.other.factor()*self.tail
            allow = not self.timing.veto
            gate = row['risk']<=self.cfg['risk']
            flags = dict(full=row['decision']=='oner',
                         gate_off=allow and row['upper']<=LIMIT,
                         wave_margin=allow and bound<=LIMIT and gate,
                         no_risk=allow and bound<=LIMIT,
                         unadapted=allow and gate and row['mix']+q*row['scale']<=LIMIT,
                         no_risk_unadapted=allow and row['mix']+q*self.tail<=LIMIT)
            self.records.append([slot,*[int(flags[f]) for f in FIELDS],bound,self.tail])
        return row

    def finish(self,values,delays):
        super().finish(values,delays)
        self.other.observe(self.event['mix'],self.tail,values[-1])


def counts(group,method,a,mask):
    yes = a[:,ID['yes']].astype(bool)
    safe = a[:,ID['selected']]<=LIMIT
    timely = a[:,ID['delay']]<=.9000001
    ok = safe&timely
    return dict(group=group,method=method,n=len(a),reachable=int(a[:,ID['reachable']].sum()),
                selected_ok=int(sum(ok)),correct=int(sum(mask&ok)),
                wrong=int(sum(mask&~safe)),late=int(sum(mask&~timely)),
                changed=int(sum(mask!=yes)),true_added=int(sum(mask&~yes&ok)),
                true_lost=int(sum(~mask&yes&ok)),wrong_avoided=int(sum(~mask&yes&~safe)),
                wrong_added=int(sum(mask&~yes&~safe)))


def aligned(a,b):
    columns = [ID[k] for k in ('ix','slot','selected','delay','base_yes','model')]
    np.testing.assert_array_equal(a[:,columns],b[:,columns])


def run(out):
    digest = previous.verify()
    rows = []
    diagnosis = {}
    raw_info = {}
    changes = []
    adaptation = {}
    for group in GROUPS:
        records = []
        for key,ix,g,y,t in previous.cases(group):
            probe = Probe()
            a = previous.series(probe,key,ix,g,y,t)
            b = previous.series(Team('no_risk'),key,ix,g,y,t)
            aligned(a,b)
            counter = np.asarray(probe.records)
            np.testing.assert_array_equal(counter[:,0],a[:,ID['slot']])
            np.testing.assert_array_equal(counter[:,1],a[:,ID['yes']])
            np.testing.assert_array_equal(counter[:,1+FIELDS.index('no_risk')],b[:,ID['yes']])
            np.testing.assert_allclose(counter[:,-2],b[:,ID['upper']],rtol=0,atol=1e-10)
            flags = counter[:,1:1+len(FIELDS)].astype(bool)
            records.append((a,flags))
            for i in np.flatnonzero(flags[:,FIELDS.index('no_risk')]!=flags[:,0]):
                j = int(a[i,ID['slot']])
                changes.append(dict(
                    group=group,key=key,ix=int(ix[i]),slot=j,
                    old=int(flags[i,0]),new=int(flags[i,FIELDS.index('no_risk')]),
                    past=int(a[i,ID['past']]),estimate=float(a[i,ID['mix']]),
                    risk=float(a[i,ID['risk']]),old_upper=float(a[i,ID['upper']]),
                    wave_tail=float(counter[i,-1]),q=float(b[i,ID['q']]),
                    new_upper=float(counter[i,-2]),actual=float(y[i,j]),delay_s=float(t[i,j])))
            if group=='external':
                # Existing 100 Hz specialist, no retraining. Only its closed
                # samples are interpolated, never target values or labels.
                x = load40(ix,g,y)
                hf = interpolate(x)
                replay = previous.series(Team('full'),key,ix,g,y,t,
                                         (hf,np.full((len(ix),9),125.)))
                aligned(a,replay)
                proposed = replay[:,ID['yes']].astype(bool)
                rows.append(counts(group,'interpolated40',a,proposed))
                raw_info = dict(n=len(a),nominal_lead_ms=125,
                    rms_mae=float(abs(replay[:,ID['hf_mu']]-a[:,ID['selected']]).mean()),
                    block_mae=float(abs(a[:,ID['mix']]-a[:,ID['selected']]).mean()))
        a,flags = (np.concatenate(parts) for parts in zip(*records))
        for i,name in enumerate(FIELDS):
            rows.append(counts(group,name,a,flags[:,i]))
        fixed = a.copy()
        fixed[:,ID['yes']] = flags[:,FIELDS.index('no_risk_unadapted')]
        adapted = flags[:,FIELDS.index('no_risk')]
        adaptation[group] = counts(group,'no_risk_vs_fixed',fixed,adapted)
        gained = adapted&~flags[:,0]
        risk = a[:,ID['risk']]>probe.cfg['risk']
        old_bound = a[:,ID['upper']]>LIMIT
        diagnosis[group] = dict(gate_alone=int(sum(gained&risk&~old_bound)),
                                margin_alone=int(sum(gained&~risk&old_bound)),
                                both=int(sum(gained&risk&old_bound)))
        print(group,[(r['method'],r['correct'],r['wrong']) for r in rows if r['group']==group],flush=True)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'paired.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    if changes:
        with (out/'changes.csv').open('w',newline='') as f:
            w = csv.DictWriter(f,fieldnames=list(changes[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(changes)
    info = dict(lock=digest,raw40=raw_info,additional_offers_previously_blocked=diagnosis,
                no_risk_vs_fixed=adaptation)
    (out/'diagnosis.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,help='optional original 40 Hz cache for rebuilding')
    p.add_argument('--out',type=Path,default=DOC)
    args=p.parse_args()
    if args.source is not None:
        build(args.source)
    run(args.out)
