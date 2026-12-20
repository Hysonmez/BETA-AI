"""One chronological holdout. Never select a model here. Only the four simple methods define the bar."""
import argparse, csv, hashlib, json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from predict import HORIZONS, BASES, pairs, infer, hottest, metrics, load_bundle, load_rows


def score(locked,test,out):
    lock=json.loads((locked/'lock.json').read_text())
    for n in ('forecast.json','candidates.json','validation.csv'):
        if hashlib.sha256((locked/n).read_bytes()).hexdigest()!=lock[n]:
            raise ValueError('Model lock mismatch')
    bundle=load_bundle(locked/'forecast.json')
    models=json.loads((locked/'candidates.json').read_text())
    rows=load_rows(test)
    if (any(r['phase']!='test' for r in rows) or rows[0]['ns']<=bundle['val_end_ns']
            or bundle['stage']!='validation_locked'):
        raise ValueError('Test must be after validation')
    out.mkdir(parents=True,exist_ok=False)
    results=[]
    ablations=[]
    detail=[]
    report={'lock_sha256':hashlib.sha256((locked/'lock.json').read_bytes()).hexdigest(),
            'test_sha256':hashlib.sha256(test.read_bytes()).hexdigest(),'test_start_ns':rows[0]['ns'],
            'test_end_ns':rows[-1]['ns'],'target_mae_gain_pct':25,'primary_s':30,'horizons':{}}
    for h in HORIZONS:
        data=list(pairs(rows,h))
        candidates=models[str(h)]
        scores={}
        winner=bundle['selection'][str(h)]['learned']
        if candidates[winner]!=bundle['models'][str(h)]:
            raise ValueError('Locked model differs from candidate')
        for name,model in candidates.items():
            errors=[]
            for a,b,x in data:
                y=infer(model,x,h)
                err=y-hottest(b)
                errors.append(err)
                detail.append(dict(h=h,model=name,t=a['t'],target_t=b['t'],ns=a['ns'],
                    target_ns=b['ns'],actual=hottest(b),forecast=y,error=err,
                    mode=a['mode'],target_mode=b['mode']))
            scores[name]=metrics(errors)
        best=min(BASES,key=lambda k:scores[k]['mae'])
        ref=scores[best]['mae']
        for method in ('ridge','gb','mlp'):
            temp=scores[method+'_temp']['mae']
            full=scores[method+'_all']['mae']
            ablations.append(dict(h=h,method=method,n=len(data),temp_mae_C=temp,all_mae_C=full,
                                  reduction_C=temp-full,all_gain_pct=100*(1-full/temp) if temp else None))
        for name,s in scores.items():
            gain=100*(1-s['mae']/ref) if ref>0 else None
            results.append(dict(h=h,model=name,chosen_on_validation=name==winner,
                                best_simple=best,mae_gain_pct=gain,**s))
            if name==winner:
                report['horizons'][str(h)]=dict(model=winner,baseline=best,ref_mae=ref,
                           mae_gain_pct=gain,possible_origins=len(rows)-h-10,**s)
    primary=report['horizons']['30']
    report['team_goal_met']=(primary['mae_gain_pct']>=25 if primary['mae_gain_pct'] is not None else None)
    for fn,items in [('comparison.csv',results),('forecast_errors.csv',detail),('sensor_effect.csv',ablations)]:
        with (out/fn).open('x',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=items[0])
            w.writeheader()
            w.writerows(items)
    (out/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ['locked','test','out']:
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    print(json.dumps(score(a.locked,a.test,a.out),indent=2))
