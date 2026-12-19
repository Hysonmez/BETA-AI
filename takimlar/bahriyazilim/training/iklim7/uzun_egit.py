"""Yalnız eğitim ve doğrulama dosyalarıyla model seç. NumPy 1.26.4."""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'src'))
from iklim7.iklim import KOK, PENCERE, csv_oku
from iklim7.ufuk import ADIM, OLCEK, YONTEM, hazirla, uzun


def veri(seri, h):
    x, y = [], []
    for i in range(PENCERE-1, len(seri)-h):
        m, r = hazirla(seri[i-PENCERE+1:i+1])
        x.append(r)
        y.append((np.asarray(seri[i+h])-m)/OLCEK)
    return np.asarray(x), np.asarray(y)


def ileri(p, x, ad):
    w,b = p["w"], p["b"]
    if ad == 'cnn':
        a = np.concatenate([x[:,i:i+8,:] for i in range(3)], axis=2)
        z = a @ w + b
        return z.clip(min=0).mean(axis=1), (a,z)
    gecmis = []
    h = np.zeros((len(x),w.shape[1]//4))
    c = np.zeros_like(h)
    for r in x.swapaxes(0,1):
        a = np.column_stack([r,h])
        z = a @ w+b
        i,f,o = np.split(1/(1+np.exp(-z[:,:3*h.shape[1]])),3,axis=1)
        g = np.tanh(z[:,3*h.shape[1]:])
        once = c
        c = f*once+i*g
        t = np.tanh(c)
        h = o*t
        gecmis.append((a,i,f,o,g,once,t))
    return h, gecmis


def gradyan(p, x, y, ad):
    h,bellek = ileri(p,x,ad)
    # Pseudo-Huber kaybı, iki kanalın ölçeklenmiş hatası
    fark = h @ p["c"] + p["d"] - y
    dy = fark / np.sqrt(1+fark**2) / fark.size
    gr = dict(c=h.T@dy, d=dy.sum(0))
    dh = dy @ p["c"].T
    if ad == 'cnn':
        a,z = bellek
        dz = (z>0)*dh[:,None,:]/a.shape[1]
        gr["w"] = np.einsum('btk,btl->kl',a,dz)
        gr["b"] = dz.sum((0,1))
    else:
        gr["w"], gr["b"], dc = 0, 0, 0
        for a,i,f,o,g,once,t in reversed(bellek):
            dc = dc+dh*o*(1-t*t)
            dz = np.column_stack([dc*g*i*(1-i),dc*once*f*(1-f),
                                  dh*t*o*(1-o),dc*i*(1-g*g)])
            gr["w"] += a.T @ dz
            gr["b"] += dz.sum(0)
            dh = (dz @ p["w"].T)[:,2:]
            dc = dc*f
    return gr


def egit(ad, x, y):
    if ad == 'ridge':
        a = x.reshape(len(x),-1)
        b = a-a.mean(0)
        c = np.linalg.solve(b.T@b+40*np.eye(b.shape[1]), b.T@(y-y.mean(0)))
        return dict(c=c,d=y.mean(0)-a.mean(0)@c)
    rng = np.random.default_rng(81)
    k,l = (6,6) if ad=='cnn' else (8,24)
    p = dict(w=rng.normal(0,.21,(k,l)),b=np.zeros(l),
             c=rng.normal(0,.1,(6,2)),d=np.zeros(2))
    m,v = dict.fromkeys(p,0),dict.fromkeys(p,0)
    for t in range(1,46):
        for a,g in gradyan(p,x,y,ad).items():
            m[a] = .9*m[a]+.1*g
            v[a] = .999*v[a]+.001*g*g
            p[a] -= .008*(m[a]/(1-.9**t))/(np.sqrt(v[a]/(1-.999**t))+1e-8)
    return p


def kur(train, val):
    model = dict(aglar={},secim=[],p90=[],dogrulama={})
    # Bağımsız ufukların ağlarını blok köşegen olarak birleştir.
    for ad in YONTEM:
        p,q = [egit(ad,*veri(train,h)) for h in ADIM]
        out = dict(d=np.r_[p['d'],q['d']])
        if ad=='ridge':
            out['c'] = np.column_stack([p['c'],q['c']])
        else:
            out['c'] = np.kron(np.eye(2),np.ones((6,2)))*np.tile(np.vstack([p['c'],q['c']]),(1,2))
            if ad=='cnn':
                out.update(w=np.column_stack([p['w'],q['w']]),b=np.r_[p['b'],q['b']])
            else:
                w,b = np.zeros((14,48)),np.zeros(48)
                for u,r in enumerate([p,q]):
                    cols = np.arange(24).reshape(4,6)+np.arange(4)[:,None]*6+6*u
                    w[:2,cols.ravel()]=r['w'][:2]
                    w[2+6*u:8+6*u,cols.ravel()]=r['w'][2:]
                    b[cols.ravel()]=r['b']
                out.update(w=w,b=b)
        model['aglar'][ad] = {k:a.tolist() for k,a in out.items()}
        model['dogrulama'][ad]=[]
        for k,h in enumerate(ADIM):
            x,_ = veri(val,h)
            yhat = (x.reshape(len(x),-1) if ad=='ridge' else ileri([p,q][k],x,ad)[0])
            ref = yhat@[p,q][k]['c']+[p,q][k]['d']
            gercek = np.array(val[PENCERE-1+h:])
            pred = np.array([uzun(model,val[i:i+PENCERE],ad)[2*k:2*k+2] for i in range(len(x))])
            merkez = np.array([hazirla(val[i:i+PENCERE])[0] for i in range(len(x))])
            np.testing.assert_allclose(pred,merkez+ref*OLCEK,atol=1e-9,rtol=0)
            abs_err = abs(pred-gercek)
            model['dogrulama'][ad].extend(abs_err.mean(0).tolist())
    for j in range(4):
        ad = min(YONTEM,key=lambda a:model['dogrulama'][a][j])
        model['secim'].append(ad)
        h=ADIM[j//2]
        hata = [abs(uzun(model,val[i-9:i+1],ad)[j]-val[i+h][j%2])
                for i in range(9,len(val)-h)]
        model['p90'].append(float(np.quantile(hata,.9,method="higher")))
    return model


if __name__=='__main__':
    p=Path(sys.argv[1])
    m=kur(csv_oku(KOK/'training/iklim7/egitim.csv'),csv_oku(KOK/'training/iklim7/dogrulama.csv'))
    with p.open('x') as f:
        json.dump(m,f,allow_nan=False,separators=(',',':'))
    print({k:v for k,v in m.items() if k!='aglar'})
