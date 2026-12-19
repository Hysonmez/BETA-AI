"""Fit on train, choose by validation MAE. No test input accepted in this step."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from predict import (SCHEMA, HORIZONS, HISTORY, MODES, BASES, LEARNED,
                     load_rows, hottest, metrics, pairs, infer)


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p,obj):
    with p.open('x',encoding='utf8') as f:
        json.dump(obj,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        f.write('\n')


def tree_rows(estimator):
    tree=estimator.tree_
    return [[int(tree.feature[i]),float(tree.threshold[i]),int(tree.children_left[i]),
             int(tree.children_right[i])] if tree.children_left[i]>=0
            else [-1,float(tree.value[i,0,0])] for i in range(tree.node_count)]


def fit_one(train,valid,h,mode,kind):
    x=np.asarray([v[2][mode] for v in train])
    y=np.asarray([hottest(v[1]) for v in train])
    xv=np.asarray([v[2][mode] for v in valid])
    out=dict(method=kind,mode=mode,h=h)
    if kind=='gb':
        model=GradientBoostingRegressor(n_estimators=64,learning_rate=.06,max_depth=2,
            min_samples_leaf=8,random_state=71,subsample=1.0,n_iter_no_change=None).fit(x,y)
        out.update(base=float(model.init_.constant_[0,0]),rate=model.learning_rate,
                   trees=[tree_rows(tree) for tree in model.estimators_[:,0]])
        expected=model.predict(xv)
    else:
        scaler=StandardScaler().fit(x)
        z=scaler.transform(x)
        out.update(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist())
        if kind=='ridge':
            model=Ridge(alpha=10.,solver='svd').fit(z,y)
            out.update(coef=model.coef_.tolist(),bias=float(model.intercept_))
            expected=model.predict(scaler.transform(xv))
        else:
            ym,ys=float(y.mean()),float(y.std()) or 1.
            # Normalize the L2 term by the sample count across horizons and session lengths.
            model=MLPRegressor(hidden_layer_sizes=(12,6),activation='tanh',solver='lbfgs',
                random_state=71,alpha=0.01*len(z),max_iter=2000,tol=1e-4,shuffle=False,
                early_stopping=False).fit(z,(y-ym)/ys)
            out.update(y_mean=ym,y_scale=ys,alpha=model.alpha,n_iter=int(model.n_iter_),limit_reached=bool(model.n_iter_>=model.max_iter),
                       layers=[[w.T.tolist(),b.tolist()] for w,b in zip(model.coefs_,model.intercepts_)])
            expected=model.predict(scaler.transform(xv))*ys+ym
    restored=json.loads(json.dumps(out,allow_nan=False))
    actual=np.array([infer(restored,v,h) for _,_,v in valid])
    np.testing.assert_allclose(actual,expected,atol=1e-8,rtol=1e-10)
    return restored,float(np.max(abs(expected-actual)))


def split_rows(path,phase):
    rows=load_rows(path)
    if any(r['phase']!=phase for r in rows):
        raise ValueError('Unexpected phase in '+str(path))
    return rows


def require_pairs(rows,h):
    data=list(pairs(rows,h))
    if not data:
        raise ValueError(f'No usable {h}s targets. Need contiguous complete windows.')
    return data


def fit(train_path,val_path,out):
    train=split_rows(train_path,'train')
    val=split_rows(val_path,'val')
    if train[-1]['ns']>=val[0]['ns']:
        raise ValueError('Train / validation overlap')
    out.mkdir(parents=True,exist_ok=False)
    bundle={'schema':SCHEMA,'history_s':HISTORY,'primary_s':30,'stage':'validation_locked',
            'models':{},'selection':{},'train_sha256':digest(train_path),'val_sha256':digest(val_path),
            'train_end_ns':train[-1]['ns'],'val_start_ns':val[0]['ns'],'val_end_ns':val[-1]['ns']}
    results=[]
    alternatives={}
    for h in HORIZONS:
        tr,va=require_pairs(train,h),require_pairs(val,h)
        candidates={k:{'method':k} for k in BASES}
        parity={k:0 for k in BASES}
        for mode in MODES:
            for method in LEARNED:
                key=method+'_'+mode
                candidates[key],parity[key]=fit_one(tr,va,h,mode,method)
        scores={}
        for name,m in candidates.items():
            s=metrics([infer(m,x,h)-hottest(b) for a,b,x in va])
            scores[name]=s['mae']
            results.append(dict(h=h,model=name,n_train=len(tr),max_export_error=parity[name],
                                iterations=m.get('n_iter'),iteration_limit=m.get('limit_reached'),**s))
        winner=min((k for k in scores if k not in BASES),key=scores.get)
        ref=min(BASES,key=scores.get)
        bundle['selection'][str(h)]={'learned':winner,'baseline':ref,'validation_mae':scores[winner]}
        bundle['models'][str(h)]=candidates[winner]
        alternatives[str(h)]=candidates
    save(out/'candidates.json',alternatives)
    with (out/'validation.csv').open('x',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
    save(out/'forecast.json',bundle)
    save(out/'lock.json',{n:digest(out/n) for n in ['forecast.json','candidates.json','validation.csv']})
    return bundle


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for arg in ['train','val','out']:
        parser.add_argument(arg,type=Path)
    a=parser.parse_args()
    print(json.dumps(fit(a.train,a.val,a.out)['selection'],indent=2))
