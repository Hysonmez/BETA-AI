"""Yalnız izinli O1. Dosya veya standart girdiden canlı gösterim yapılmaz."""
import random
import subprocess
import sys
import time
import bant as b
import kayit as k
import olcum as o


def goster(tablo, ilk, no, n, sureler, mod):
    """Ekran metni. Özgün kararlar tek pencere, yapay deney sayaçları birikimli."""
    x, kararlari = ilk
    satirlar = [f"KÖRBANT   O1 / ICM-20948 Z   CPU   Pencere {no:02d}/30   Geçerli {n}   Ret {no-n}",
                f"1  CANLI IMU | Değişmemiş Z | {len(x)} okuma | {min(x):.2f} … {max(x):.2f} mg"]
    durum = ("−", "+")
    satirlar.append("   İşaretsiz ağ kararı (ham/süzülmüş)  " + "   ".join(
        f"{f} Hz {durum[h]}/{durum[s]}" for f,(h,s) in kararlari.items()))
    satirlar += ["", "2  YAPAY DENEY | Çift darbe ve ek ton yalnız kopyalarda",
                 "   Birikimli sonuçlar  •  aynı ağ  •  ham → süzülmüş",
                 "   Ek ton      Yapay hedef     Geri bulma     Darbe öncesi +    Süzgeç*"]
    for (ad,f,a,y),t in tablo.items():
        if y != "ag":
            continue
        ton = {"zemin":"yok","16":"16 Hz","16.7":"16,7 Hz","16-16.7":"16→16,7 Hz"}[ad]
        h,s,d = t["ham_ortak"],t["suz_ortak"],t["ortak"]
        bul = f"{h:2}→{s:2} / {d:2}" if d else "tanımsız"
        satirlar.append(f"   {ton:<11} {f:2} Hz {a:3} mg     {bul:<13}  "
                        f"{t['ham0']:2}→{t['suz0']:2} / {t['n']:2}       {t['etkin0']:2}/{t['n']:2}")
    satirlar += ["", "   Geri bulma paydası = eklemeden önce iki kolun da negatif dediği çiftler.",
                 "   * Darbeden önce süzgecin etkin olduğu pencere sayısı." +
                 (" Ton varsa 3 mg." if mod == "kiyas" else ""),
                 f"   Pencere hesabı p95 {k.yuzde95(sureler):.1f} ms | Veri bekleme ve ekran hariç.",
                 "   Sonuçlar yapay darbeye aittir. Fiziksel arıza tanısı yapılmaz."]
    return "\n".join(satirlar)


def canli(mod):
    exe=k.donanim()
    m=k.kilitli_model()
    tablo={}
    r=random.Random(random.SystemRandom().getrandbits(64))
    n=no=0
    sureler=[]
    print("KÖRBANT | T3-GEM-O1 • ICM-20948 Z • /dev/spidev0.3 • CPU",flush=True)
    with subprocess.Popen([exe,"60"],text=True,stdout=subprocess.PIPE,encoding="ascii") as p:
        try:
            for no,(x,ret) in enumerate(k.pencereler(k.satirlar(p.stdout)),1):
                if ret:
                    print("Geçersiz pencere",no,ret,flush=True)
                    continue
                bas=time.perf_counter()
                n+=1
                if mod=="kiyas":
                    deney=o.esler(m,x,r,(16,),(2,),("zemin","16","16.7","16-16.7"))
                else:
                    deney=o.esler(m,x,r,kosullar=("zemin",))
                deney=list(deney)
                once={f:ilk[0] for (ad,f,_),ilk,*_kalan in deney if ad=="zemin"}
                o.ekle_sayac(tablo,deney)
                sureler.append((time.perf_counter()-bas)*1000)
                metin=goster(tablo,(x,once),no,n,sureler,mod)
                print(("\x1b[2J\x1b[H" if sys.stdout.isatty() else "\n")+metin,flush=True)
            if p.wait(timeout=3)!=0 or not n or no!=30:
                raise ValueError("Canlı akış eksik.")
        finally:
            if p.poll() is None:
                p.terminate()


if __name__=="__main__":
    if sys.argv[1:] not in (["kiyas"],["harita"]):
        sys.exit("python3 -B src/canli.py kiyas|harita")
    try:
        canli(sys.argv[1])
    except (ValueError,KeyError,OSError,subprocess.SubprocessError) as hata:
        sys.exit(str(hata))
