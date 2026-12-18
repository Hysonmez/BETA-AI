"""Çevrimdışı sınıflandırma, tüm eşler ve ortak negatiflerde geri bulma."""
import csv
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

import bant as b
import kayit as k

AD = ("ag", "spektrum", "iki_tepe")
KOL = ("ham", "suz")
KOSULLAR = {"zemin":(0,0,0), "16":(16,16,3), "16.7":(16.7,16.7,3),
            "16-16.7":(16,16.7,3), "24":(24,24,5)}
CARPAN = 5
ANAHTAR = tuple(f"{y}_{kol}" for y in AD for kol in KOL)


def metrik(tp, fp, tn, fn):
    f1 = tp/max(1,2*tp+fp+fn)+tn/max(1,2*tn+fp+fn)
    return dict(tp=tp,fp=fp,tn=tn,fn=fn,macro_f1=f1,
                duyarlilik=tp/max(1,tp+fn),fpr=fp/max(1,fp+tn),
                maliyet=CARPAN*fp+fn)


def say(y, tahmin):
    hucre = [0]*4
    for a, p in zip(y,tahmin,strict=True):
        hucre[2*a+int(p)] += 1
    tn, fp, fn, tp = hucre
    if not (tn+fp and tp+fn):
        raise ValueError("Her iki sınıf zorunlu.")
    return metrik(tp,fp,tn,fn)


def ton(x, ad, faz):
    f0,f1,g = KOSULLAR[ad]
    if not g:
        return x
    # Sürekli faz. Anlık Hz = f0 + (f1-f0) * t/2.
    return tuple(z+g*math.sin(math.tau*(f0*t+(f1-f0)*t*t/4)+faz)
                 for i,z in enumerate(x) for t in (i/100,))


def karar(m,x,f):
    iz = {}
    s0 = b.cikar(m,x,f)
    s1 = b.cikar(m,b.ayikla(x,f,iz),f)
    return [(int(a>=e),int(c>=e)) for a,c,e in zip(s0,s1,m["esik"],strict=True)], iz


def esler(m, x, r, frekans=b.FREKANS, genlik=b.GENLIK, kosullar=tuple(KOSULLAR)):
    # Önce işaretsiz, değişmemiş pencereyi tüm merkezlerde incele.
    ilk = {f:karar(m,x,f) for f in frekans}
    faz = r.uniform(0,math.tau)
    for f in frekans:
        arka = {ad:ton(x,ad,faz) for ad in kosullar}
        once = {ad:ilk[f] if ad=="zemin" else karar(m,z,f) for ad,z in arka.items()}
        # Aynı şekil, faz ve zamanlama tüm genlik ve parazit koşullarında eşleşir.
        referans = b.ekle((0.,)*b.N,f,1.,r)
        for a in genlik:
            for ad,z in arka.items():
                y = tuple(u+a*v for u,v in zip(z,referans,strict=True))
                son, iz1 = karar(m,y,f)
                bas, iz0 = once[ad]
                yield (ad,f,a),bas,son,iz0,iz1


def ekle_sayac(tablo, deney):
    for (ad,f,a),bas,son,iz0,iz1 in deney:
        for y,(h0,s0),(h1,s1) in zip(AD,bas,son,strict=True):
            t = tablo.setdefault((ad,f,a,y),dict(n=0,ortak=0,ham0=0,suz0=0,ham1=0,suz1=0,
                ham_yeni=0,suz_yeni=0,ham_ortak=0,suz_ortak=0,yalniz_ham=0,yalniz_suz=0,
                etkin0=0,etkin1=0,faz0_top=0.,faz1_top=0.,oran0_top=0.))
            t["n"]+=1
            t["ham0"]+=h0
            t["suz0"]+=s0
            t["ham1"]+=h1
            t["suz1"]+=s1
            t["ham_yeni"]+=(1-h0)*h1
            t["suz_yeni"]+=(1-s0)*s1
            t["etkin0"]+=iz0["etkin"]
            t["etkin1"]+=iz1["etkin"]
            t["faz0_top"]+=iz0["faz"]
            t["faz1_top"]+=iz1["faz"]
            t["oran0_top"]+=iz0["oran"]
            if not (h0 or s0):
                t["ortak"]+=1
                t["ham_ortak"]+=h1
                t["suz_ortak"]+=s1
                t["yalniz_ham"]+=h1*(1-s1)
                t["yalniz_suz"]+=s1*(1-h1)


def harita(tablo):
    for (ad,f,a,y),t in tablo.items():
        d = dict(kosul=ad,hz=f,mg=a,yontem=y,**t)
        n = t["n"]
        for kol in KOL:
            fp, tp = t[kol+"0"], t[kol+"1"]
            d[kol+"_ortak_oran"] = t[kol+"_ortak"]/t["ortak"] if t["ortak"] else None
            d[kol+"_net"] = (tp-fp)/n
            for alan, v in metrik(tp,fp,n-fp,n-tp).items():
                d[kol+"_"+alan]=v
        yield d


def sureli(m,x,f,i):
    # Her yol kendi özniteliklerini hesaplar. Kurallar ağı çalıştırmaz.
    # Maliyet karşılaştırması için sıralamayı döndür.
    sonuc = {}
    for j in range(6):
        idx = (i+j)%6
        y, fil = divmod(idx,2)
        bas = time.perf_counter_ns()
        z = b.ayikla(x,f) if fil else x
        s = b.cikar(m,z,f)[0] if y==0 else b.kesin(z,f)[y]
        p = int(s>=m["esik"][y])
        ms = (time.perf_counter_ns()-bas)/1e6
        isim = ANAHTAR[idx]
        sonuc[isim] = p
        sonuc[isim+"_skor"] = s
        sonuc[isim+"_ms"] = ms
    return sonuc


def ozet(satir):
    y = [r["etiket"] for r in satir]
    rapor = {}
    for ad in ANAHTAR:
        met = say(y,[r[ad] for r in satir])
        sure = [r[ad+"_ms"] for r in satir]
        met.update(ort_ms=statistics.mean(sure),p95_ms=k.yuzde95(sure))
        for tur in ("zemin","tek","surekli"):
            alt = [r[ad] for r in satir if r["tur"]==tur]
            met[tur+"_n"],met[tur+"_fp"] = len(alt),sum(alt)
        rapor[ad] = met
    return rapor


def tablo_yaz(yol, satirlar):
    with yol.open("x",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(satirlar[0]))
        w.writeheader()
        w.writerows(satirlar)


def veriler(test):
    with (test/"etiketler.csv").open(encoding="utf-8") as fp:
        et = list(csv.DictReader(fp))
    for no,r in enumerate(et,1):
        ad = r["dosya_adi"]
        yol = test/"ornekler"/ad
        if (ad != f"ornek_{no:03d}.csv" or not yol.resolve().is_relative_to(test.resolve())
                or r["oturum"] not in ("t1","t2") or k.sha(yol.read_bytes())!=r["sha256"]):
            raise ValueError("Test örneği veya sıra değişti.")
        f, y, tur = int(r["hz"]), int(r["etiket"]), r["tur"]
        if y != {"zemin":0,"tek":0,"surekli":0,"cift":1}[tur]:
            raise ValueError("Etiket uyuşmuyor.")
        x = tuple(map(float,yol.read_text(encoding="utf-8").splitlines()))
        if len(x)!=b.N or not all(map(math.isfinite,x)):
            raise ValueError("Örnek geçersiz.")
        yield dict(dosya=ad,oturum=r["oturum"],pencere=int(r["pencere"]),hz=f,etiket=y,tur=tur), x


def degerlendir(m,test,cikti):
    if m.get("yapay") is not False:
        print("YAPAY PROVA • O1 sonucu olarak kullanılamaz.")
    cikti.mkdir(exist_ok=True,parents=True)
    sonuc, tablo, zeminler = [], {}, set()
    r = random.Random(64029)
    for i,(meta,x) in enumerate(veriler(test)):
        ana = (meta["oturum"],meta["pencere"])
        if meta["tur"]=="zemin":
            if ana in zeminler:
                raise ValueError("Tekrarlanan zemin.")
            zeminler.add(ana)
            ekle_sayac(tablo,esler(m,x,r))
        elif ana not in zeminler:
            raise ValueError("Önce özgün zemin gerekli.")
        sonuc.append({**meta,**sureli(m,x,meta["hz"],i)})
    if len(sonuc)!=4*len(zeminler) or not 90<=len(zeminler)<=120:
        raise ValueError("Örnek sayısı yanlış.")
    gen = ozet(sonuc)
    ayrim = {ad:ozet([r for r in sonuc if r["oturum"]==ad]) for ad in ("t1","t2")}
    ana = gen["ag_ham"]
    ek = {f"{ad}_{j}":u for ad,v in gen.items() for j,u in v.items()
          if j in ("macro_f1","duyarlilik","fpr","p95_ms","maliyet")}
    rapor = dict(metrik_adi="Macro-F1",metrik_degeri=ana["macro_f1"],ornek_sayisi=len(sonuc),
        gecikme_ort_ms=ana["ort_ms"],gecikme_p95_ms=ana["p95_ms"],ek_metrikler=ek,
        yapay=m["yapay"])
    tablo_yaz(cikti/"tahmin.csv",sonuc)
    tablo_yaz(cikti/"harita.csv",list(harita(tablo)))
    k.yaz(cikti/"ayrinti.json",dict(yapay=m["yapay"],toplam=gen,**ayrim))
    k.yaz(cikti/"sonuc.json",rapor)
    print(json.dumps(rapor,ensure_ascii=False,indent=2))
    return gen


if __name__=="__main__":
    if len(sys.argv)!=3:
        sys.exit("Kullanım: python3 src/olcum.py TEST_SETI YENI_CIKTI")
    try:
        m = k.kilitli_model()
        meta = k.json_oku(b.KOK/"docs"/"deney.json")
        if meta.get("yapay") is not False or meta["etiket_ozeti"]!=k.sha((Path(sys.argv[1])/"etiketler.csv").read_bytes()):
            raise ValueError("Test kaynağı veya etiketler değişmiş.")
        degerlendir(m,Path(sys.argv[1]),Path(sys.argv[2]))
    except (ValueError,KeyError,OSError) as hata:
        sys.exit(str(hata))
