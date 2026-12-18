"""İki aşamalı deney. Eşik ve kod kilitlenmeden test üretilemez."""
from pathlib import Path
import os
import random
import math
import sys
import time

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import bant as b
import kayit as k
import olcum as o


def parca(d, adlar, yapay, kullanilan):
    satirlar, bilgiler = [], {}
    for ad, blok, bilgi in k.gruplar(d,adlar,yapay):
        bilgiler[ad] = bilgi
        for i,x in blok:
            oz = k.sha(repr(x).encode())
            if oz in kullanilan:
                raise ValueError("Aynı pencere iki kez kullanılamaz.")
            kullanilan.add(oz)
            satirlar.append((ad,i,x))
    return satirlar, bilgiler


def ornekler(satirlar,tohum,tekrar):
    r = random.Random(tohum)
    for j,(ad,i,x) in enumerate(satirlar):
        for v in range(tekrar):
            f = b.FREKANS[(j+v+tohum)%4]
            yield x,f,0,"zemin",ad,i
            tur = r.choice(("tek","surekli"))
            yield b.ekle(x,f,2**r.uniform(-1,3),r,tur),f,0,tur,ad,i
            for _ in range(2):
                yield b.ekle(x,f,2**r.uniform(-1,3),r),f,1,"cift",ad,i


def esik_sec(y,ham,suz):
    # Tek eşik, iki kolda da doğrulama FP oranı en çok %5.
    # Öncelik ham Macro-F1, eşitlikte toplam daha az yanlış alarm ve yüksek eşik.
    en = None
    for e in sorted(set(ham+suz)|{math.nextafter(max(ham+suz),math.inf)},reverse=True):
        a = o.say(y,[s>=e for s in ham])
        c = o.say(y,[s>=e for s in suz])
        if max(a["fpr"],c["fpr"])>.05:
            continue
        siralama = (a["macro_f1"],-a["fp"]-c["fp"],e)
        if en is None or siralama>en[0]:
            en = (siralama,e,a,c)
    return en[1:]


def egit(eg,do):
    import numpy as np
    x=np.array([b.kesin(a,f)[0] for a,f,*_ in eg])
    y=np.array([r[2] for r in eg],dtype=float)
    ort,std=x.mean(0),x.std(0).clip(1e-5)
    x=(x-ort)/std
    r=np.random.default_rng(182)
    p=[r.normal(0,0.25,(x.shape[1],16)),np.zeros(16),r.normal(0,0.20,16),np.zeros(1)]
    m=[np.zeros_like(z) for z in p]
    v=[np.zeros_like(z) for z in p]
    for t in range(1,301):
        W,B,V,D=p
        h=np.tanh(x@W+B)
        hata=(1/(1+np.exp(np.clip(-h@V-D,-50,50)))-y)/len(y)
        geri=(hata[:,None]*V)*(1-h*h)
        grad=[x.T@geri+0.00025*W,geri.sum(0),h.T@hata+0.00025*V,hata.sum(keepdims=True)]
        for j,g in enumerate(grad):
            m[j]=0.9*m[j]+0.1*g
            v[j]=0.999*v[j]+0.001*g*g
            p[j]-=0.018*(m[j]/(1-0.9**t))/(np.sqrt(v[j]/(1-0.999**t))+1e-8)
    model=dict(ort=ort.tolist(),std=std.tolist(),W=W.T.tolist(),b=B.tolist(),V=V.tolist(),d=float(D[0]))
    yv = [t[2] for t in do]
    ham = [b.cikar(model,a,f) for a,f,*_ in do]
    suz = [b.cikar(model,b.ayikla(a,f),f) for a,f,*_ in do]
    model["esik"], bilgi = [], {}
    for j,ad in enumerate(o.AD):
        e,h,s = esik_sec(yv,[r[j] for r in ham],[r[j] for r in suz])
        model["esik"].append(e)
        bilgi[ad+"_ham"], bilgi[ad+"_suz"] = h,s
    return model,bilgi


def dondur(kok,d,yapay=False):
    import numpy as np
    alan = kok/"docs"
    model = kok/"model/bant.json"
    if model.exists() or (alan/"donmus.json").exists() or (kok/"test-seti/etiketler.csv").exists():
        raise ValueError("Mevcut deneyi değiştirmeyin.")
    t = time.perf_counter()
    kullanilan = set()
    tr, eg_bilgi = parca(d,["e1","e2","e3"],yapay,kullanilan)
    va, do_bilgi = parca(d,["d1"],yapay,kullanilan)
    eg = list(ornekler(tr,213,4))
    do = list(ornekler(va,781,2))
    m, rapor = egit(eg,do)
    m["yapay"] = yapay
    alan.mkdir(exist_ok=True)
    model.parent.mkdir(exist_ok=True)
    k.yaz(model,m)
    kilit = dict(yapay=yapay, kod=k.kod_ozeti(), kilit=k.sha((d/"kilit.json").read_bytes()),
        model=k.sha(model.read_bytes()),esikler=m["esik"],egitim=len(eg),dogrulama=len(do),
        numpy=np.__version__,python=sys.version.split()[0],egitim_s=time.perf_counter()-t,
        oturumlar={**eg_bilgi,**do_bilgi},sonuc=rapor)
    k.yaz(alan/"donmus.json",kilit)
    print("YAPAY" if yapay else "IMU", "• d1 doğrulama, model kilitlendi")
    for isim, v in rapor.items():
        print(isim, "Macro-F1 %.4f | FP %d | FPR %.3f | duyarlılık %.3f" %
              (v["macro_f1"],v["fp"],v["fpr"],v["duyarlilik"]))
    return m


def test_hazirla(kok,d,yapay=False):
    belge = k.json_oku(kok/"docs/donmus.json")
    if (belge["yapay"] is not yapay or belge["kod"]!=k.kod_ozeti() or
        belge["kilit"]!=k.sha((d/"kilit.json").read_bytes()) or
        belge["model"]!=k.sha((kok/"model/bant.json").read_bytes())):
        raise ValueError("Kod, model veya oturum kilidi değişmiş. Test açılmadı.")
    kullanilan = set()
    parca(d,["e1","e2","e3","d1"],yapay,kullanilan)
    test, bilgi = parca(d,["t1","t2"],yapay,kullanilan)
    yol = kok/"test-seti"
    (yol/"ornekler").mkdir(parents=True)
    etiketler = []
    for no,(x,f,y,tur,ad,i) in enumerate(ornekler(test,977,1),1):
        dosya = f"ornek_{no:03d}.csv"
        data = "".join(f"{v!r}\n" for v in x).encode("ascii")
        with (yol/"ornekler"/dosya).open("xb") as fp:
            fp.write(data)
        etiketler.append(dict(dosya_adi=dosya,hz=f,etiket=y,tur=tur,oturum=ad,pencere=i,sha256=k.sha(data)))
    o.tablo_yaz(yol/"etiketler.csv",etiketler)
    k.yaz(kok/"docs/deney.json",dict(yapay=yapay,test=len(etiketler),oturumlar=bilgi,
        etiket_ozeti=k.sha((yol/"etiketler.csv").read_bytes())))
    print(len(etiketler),"test örneği üretildi. Henüz test puanı yok.")


if __name__=="__main__":
    if len(sys.argv)!=3 or sys.argv[1] not in ("egit","test-hazirla"):
        sys.exit("python training/egit.py egit|test-hazirla OZEL_DIZIN")
    try:
        (dondur if sys.argv[1]=="egit" else test_hazirla)(b.KOK,Path(sys.argv[2]))
    except (ValueError,OSError,KeyError) as e:
        sys.exit(str(e))
