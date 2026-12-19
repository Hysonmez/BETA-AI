"""Run each method on identical causal inputs. No labels are passed to prediction."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from algila import CNN
from cift import PairNet
from cift_takip import PairTracker
from saha import load, metrics, NoVote
from saha_v5 import load_stream
from saha_stres import perturb
from yuzey import Surface, SurfaceTracker
from serit import BandSurface
from benek import PatternStart


class Scrambled(PairNet):
    """Pick a random past or present logit map, never a future one."""
    def __init__(self, source):
        self.source = source
        self.bank = []
        self.calls = 0
        self.rng = np.random.default_rng(691)

    def infer(self, x):
        self.bank.append(self.source.infer(x))
        self.calls += 1
        return self.bank[int(self.rng.integers(len(self.bank)))]


def predict(clip, model, start, *, original=False):
    images, times, span, limit = clip
    ref = {'bos':Surface, 'kismi':PatternStart, 'hizli':BandSurface}[start]()
    paired = isinstance(model, PairNet) and not original
    tracker = PairTracker(limit) if paired else SurfaceTracker(limit)
    tracker.forecast_cycles = False
    rows = []
    before = model.calls
    for frame, stamp in zip(images, times):
        t = float(stamp)
        if not ref.ready:
            ref.add(frame, t)
            continue
        obs = ref.measure(model, frame, span, t)
        r = (tracker.observe(t,obs,frame,span,ref.info) if paired
             else tracker.update(t,*obs))
        rows.append(dict(t=t, cm=r['cm'], durum=r['state'], tahmin_sn=r['eta'],
                         duzeltme_px=ref.info.get('serit_px',0),
                         ag_payi=ref.info.get('ag_pay'),
                         duraklama=bool(r.get('plateau')), destek_cm=r.get('destek_cm')))
    if not rows or model.calls-before != len(rows):
        raise ValueError('Kalibrasyon veya ölçüm karesi eksik')
    return rows


def summary(rows):
    def first(state):
        return next((r['t'] for r in rows if r['durum']==state), None)
    return dict(son_on_uyari_sn=next((r['t'] for r in reversed(rows) if r['durum']=='near'),None),
                on_uyari_kare=sum(r['durum']=='near' for r in rows),
                duraklama_sn=[r['t'] for r in rows if r['duraklama']],
                destekli_kare=sum(r['destek_cm'] is not None for r in rows),
                kare=len(rows), okuma=sum(r['cm'] is not None for r in rows),
                ilk_on_uyari_sn=first('near'), ilk_esik_sn=first('limit'),
                ag_duzeltmesi=sum((r['ag_payi'] or 0)>0 for r in rows))


def run(clip, start, engine, out, *, public=False, shuffle=False):
    out.mkdir(parents=True, exist_ok=False)
    models = {'optik':NoVote(), 'v59':CNN(engine), 'cift':PairNet(engine)}
    models['cift_ilk'] = models['cift']
    if shuffle:
        models['karisik'] = Scrambled(models['cift'])
    traces = {name:predict(clip,model,start,original=name=='cift_ilk')
              for name,model in models.items()}
    times = [r['t'] for r in traces['v59']]
    if any([r['t'] for r in rows] != times for rows in traces.values()):
        raise ValueError('Kalibrasyon süreleri eşleşmiyor')
    report = dict(motor=engine, baslangic=start, dongu=False,
                  model_sha256={name:sha256(m.path.read_bytes()).hexdigest()
                                for name,m in models.items() if name in ('v59','cift')},
                  girdi_sha256=sha256(clip[0].tobytes()+clip[1].tobytes()).hexdigest(),
                  olcek=clip[2], esik=clip[3], sonuclar={})
    if public:
        labels=json.loads((ROOT/'test-seti/gercek/cetvel.json').read_text())
    for name, rows in traces.items():
        item=summary(rows)
        if public:
            item.update(metrics(rows, labels, clip[2]))
        report['sonuclar'][name]=item
        with (out/(name+'.csv')).open('w', newline='') as f:
            w=csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    (out/'kiyas.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--motor',choices=('cpu','tidl8'),default='cpu')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--kayit',type=Path)
    p.add_argument('--baslangic',choices=('bos','kismi','hizli'))
    p.add_argument('--stres',action='store_true')
    args=p.parse_args()
    if args.kayit:
        if not args.baslangic or args.stres:
            p.error('Özel kayıtta başlangıç modu zorunludur. Stres testi yalnız açık kesit içindir.')
        clip=load_stream(args.kayit)
        print(json.dumps(run(clip,args.baslangic,args.motor,args.out),indent=2))
    else:
        if args.baslangic:
            p.error('A3 kısa kesiti hızlı başlangıç kullanır')
        clip=load(ROOT/'test-seti/gercek/a3k.npz')
        cases=['normal']
        if args.stres:
            cases.extend(['isik+','isik-','y+','y-','kayip','bulanık','los'])
        for case in cases:
            if case=='los':
                # Uniform exposure reduction plus independent pixel noise.
                images,t,span,limit=clip
                rng=np.random.default_rng(20261219)
                reduced=np.empty_like(images)
                for j, im in enumerate(images):
                    reduced[j]=np.rint(.55*im+rng.normal(0,3,im.shape)).clip(0,255).astype(np.uint8)
                trial=(reduced,t,span,limit)
            else:
                trial=perturb(clip,case)
            report=run(trial,'hizli',args.motor,args.out/case,
                       public=True,shuffle=(case=='normal'))
            print(case,report['sonuclar']['cift'],flush=True)
