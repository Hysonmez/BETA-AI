"""20.12: oylamadan sonraki merkez hesabi deneyi, 1. adim: 500 dogrulama/zor karenin eslerini cikar (test seti YOK).
Kullanim (proje koku): python merkez_esler.py esler.pkl ; sonra python merkez_deney.py esler.pkl"""
import sys,os,math,csv,pickle,pathlib,multiprocessing as mp
sys.path.insert(0,"challenge-01/takimlar/sahin/src")
import numpy as np, cv2, konum as K, xfeat_np
SET=["veri/dogrulama/t2_2018","veri/dogrulama/t2_2024","veri/zor/t3_2018_onceki150","veri/zor/t4_2024_yon20_olcek20"]
a=K.secenekler(["--test-seti","-","--cikti","-","--arka","cpu"])
def is_(k):
    cv2.setNumThreads(1); ag=K.Ag(a.model,a.derlenmis,"cpu"); out=[]
    tut={}
    asil=K.oylama
    def kaydet(kp,N,es,Aff3,a_):
        r=asil(kp,N,es,Aff3,a_); tut.update(s=kp[es[:,0]],h=N[es[:,1]],A=Aff3,r=r); return r
    K.oylama=kaydet
    for i in range(k,len(G),4):
        s,g=G[i]; tut.clear()
        r=K.konum_bul(ag,cv2.imread(f"{s}/ornekler/{g['dosya_adi']}"),{c:g[c] for c in K.IPUCU_SUTUNLARI},H,a)
        if tut: out.append((s.split('/')[-1],g["dosya_adi"],(float(g["x_m"]),float(g["y_m"])),tut["s"],tut["h"],tut["A"],r["inlier"],r["olcek"],r["kabul"],tut["r"][3]))
    return out
if __name__=="__main__":
    G=[(s,g) for s in SET for g in csv.DictReader(open(s+"/etiketler.csv"))]
    z=np.load(a.harita); N=z["nokta"].astype(np.float32); D=z["tanim"].astype(np.float32); H=(N,D,float(z["gsd"]),K.KaroluHarita(N,D,a.karo))
    with mp.get_context("fork").Pool(4) as p: R=sum(p.map(is_,range(4)),[])
    pickle.dump(R,open(sys.argv[1],"wb")); print(len(R),"kare")
