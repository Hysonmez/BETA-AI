"""KörBant • 2 saniyelik Z ivmesi penceresinde çift darbe tanıma ve geri bulma deneyi."""
import math
import statistics
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
FREKANS = (8,16,24,32)
GENLIK = (0.5,1,2,4,8)
N=200
TABLO = {f:[(math.cos(math.tau*f*j/100),math.sin(math.tau*f*j/100)) for j in range(25)]
         for f in range(4,37,4)}


def ekle(x,f,a,r,tur="cift"):
    """Donanım ve asıl veri değişmez. Yalnız kopyaya sayısal referans eklenir."""
    faz = r.uniform(0, math.tau)
    hz = f+r.uniform(-0.42,0.42)
    yer = [r.uniform(0.40,0.60), r.uniform(1.40,1.60)]
    if tur=="tek":
        yer=[r.choice(yer)]
    genislik=r.uniform(0.14,0.21)
    sonuc=[]
    for i,gercek in enumerate(x):
        t=i/100
        env = 1.0 if tur=="surekli" else sum(math.exp(-0.5*((t-m)/genislik)**2) for m in yer)
        sonuc.append(gercek + a*env*math.sin(math.tau*hz*t+faz))
    return sonuc


def enerji(x,hz):
    sonuc=[]
    katsayi=TABLO[hz]
    for j in range(0,N,25):
        u=v=0.0
        for k,(c,s) in enumerate(katsayi):
            u+=x[j+k]*c
            v+=x[j+k]*s
        sonuc.append(0.08*math.hypot(u,v))
    return sonuc


def kesin(x,f):
    if len(x)!=N or f not in FREKANS:
        raise ValueError("Girdi boyutu veya merkez frekansı hatalı.")
    h=enerji(x,f)
    yan=enerji(x,f-4)+enerji(x,f+4)
    taban=statistics.median(yan)+0.01
    tepe1=max(h[1:3])
    tepe2=max(h[5:7])
    vadi=statistics.mean([h[0],h[3],h[4],h[7]])+0.01
    # Model yalnızca ölçüm özniteliklerini görür. Referans etiketi, frekans kimliği,
    # eklenen genlik, rastgelelik tohumu ve dosya adı modele verilmez.
    oz=[math.log1p(a/taban) for a in h]
    oz.extend([math.log1p(min(tepe1,tepe2)/vadi),math.log1p(max(tepe1,tepe2)/vadi),
               math.log1p(abs(tepe1-tepe2)/taban),math.log(taban)])
    return oz, max(h)/taban, min(tepe1,tepe2)/(0.5*(vadi+taban))


def cikar(m,x,f):
    v,klasik,sekil=kesin(x,f)
    z=[(a-b)/c for a,b,c in zip(v,m["ort"],m["std"],strict=True)]
    gizli=[math.tanh(b+sum(p*q for p,q in zip(w,z,strict=True)))
           for w,b in zip(m["W"],m["b"],strict=True)]
    skor=m["d"]+sum(p*q for p,q in zip(gizli,m["V"],strict=True))
    return 1/(1+math.exp(-max(-60,min(60,skor)))),klasik,sekil


def ayikla(x,f,iz=None):
    """Örüntünün dört ara diliminde kalıcı ve fazı tutarlı bileşeni tahmin et.
    Yalnız analiz kopyası üzerinde çalışır, test etiketlerini görmez."""
    katsayi=TABLO[f]
    dusuk=[]
    for bolum in (0,3,4,7):
        u=v=0.
        for j,(c,s) in enumerate(katsayi):
            u+=c*x[25*bolum+j]
            v+=s*x[25*bolum+j]
        dusuk.append(0.08*complex(u,v))
    ort=sum(dusuk)/len(dusuk)
    taban=statistics.median(enerji(x,f-4)+enerji(x,f+4))+0.01
    tutarlilik=abs(ort)/(statistics.mean(map(abs,dusuk))+1e-9)
    etkin=abs(ort)>=2.5*taban and tutarlilik>=0.90
    if iz is not None:
        iz.update(etkin=int(etkin),faz=tutarlilik,oran=abs(ort)/taban)
    if not etkin:
        return x
    return [a-ort.real*katsayi[i%25][0]-ort.imag*katsayi[i%25][1] for i,a in enumerate(x)]


