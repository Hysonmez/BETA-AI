"""README görsel özeti: python3 ozet_sekil.py <test-seti> <cikti.png>"""
import sys, glob, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle
T=sys.argv[1]; OUT=sys.argv[2]
def pencere(kayit, gaz=40, sira=5):
    fs=sorted(glob.glob(f"{T}/goruntuler/*/{kayit}_w*.csv"), key=lambda p:int(p.rsplit("_w",1)[1][:-4]))
    fs=[f for f in fs if open(f).readlines()[1].strip().endswith(f",{gaz}")]
    d=np.loadtxt(fs[sira],delimiter=",",skiprows=1); t=d[:,0]; a=d[:,1:4]-d[:,1:4].mean(0)
    return t, np.linalg.norm(a,axis=1)*np.sign(a[:,2])  # ivme büyüklüğü, az işaretiyle
t1,s1=pencere("1217_siyah_m0_g30-40-50_r8"); t2,s2=pencere("1217_bant_m2_g30-40-50_r2")
C=dict(ink="#1f2933",mut="#52606d",line="#cbd2d9",bg="#f5f7fa",ok="#2f855a",bad="#c53030",acc="#2b6cb0")
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11})
fig=plt.figure(figsize=(16,7.2),dpi=150); fig.patch.set_facecolor("white")
ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,16); ax.set_ylim(0,7.2); ax.axis("off")
ax.text(0.4,6.75,"Pervane hasarını drone'un kendi kartında, gerçek zamanlı tespit",fontsize=19,weight="bold",color=C["ink"],va="center")
ax.text(0.4,6.3,"Gemstone Drone Force · T3 Gemstone O1 (TI AM67A) · Holybro X500 V2",fontsize=12,color=C["mut"],va="center")
X=[0.4,4.3,8.2,12.1]; W=3.5; Y0=1.75; H=4.0
heads=["1  Ölçüm","2  1 saniyelik titreşim","3  Kartta yapay zekâ","4  Karar ve uyarı"]
for x,h in zip(X,heads):
    ax.add_patch(FancyBboxPatch((x,Y0),W,H,boxstyle="round,pad=0.02,rounding_size=0.15",fc=C["bg"],ec=C["line"],lw=1.2))
    ax.text(x+0.2,Y0+H-0.35,h,fontsize=13.5,weight="bold",color=C["ink"],va="center")
for x in X[:-1]:
    ax.add_patch(FancyArrowPatch((x+W+0.03,Y0+H/2),(x+W+0.37,Y0+H/2),arrowstyle="-|>",mutation_scale=22,color=C["acc"],lw=2.2))
# 1: drone üstten
cx,cy=X[0]+W/2,Y0+2.2
for dx,dy in [(-1,1),(1,1),(-1,-1),(1,-1)]:
    ax.plot([cx,cx+dx*0.78],[cy,cy+dy*0.95],color=C["ink"],lw=4,solid_capstyle="round")
    ax.add_patch(Circle((cx+dx*0.78,cy+dy*0.95),0.34,fc="white",ec=C["mut"],lw=1.3,ls=(0,(3,2))))
    ax.add_patch(Circle((cx+dx*0.78,cy+dy*0.95),0.09,fc=C["ink"]))
ax.add_patch(Rectangle((cx-0.32,cy-0.26),0.64,0.52,fc=C["acc"],ec=C["ink"],lw=1))
ax.text(cx,cy,"O1",color="white",weight="bold",ha="center",va="center",fontsize=12)
ax.text(X[0]+0.2,Y0+0.62,"Kartın kendi IMU'su, 1125 Hz\nEk sensör yok · gaz düzeyi de girdi",fontsize=10.5,color=C["mut"],va="center",linespacing=1.5)
# 2: sinyaller
lim=max(abs(s1).max(),abs(s2).max())*1.05
for i,(t,s,c,lab) in enumerate([(t1,s1,C["ok"],"Sağlam pervane, %40 gaz"),(t2,s2,C["bad"],"Bantlı pervane (≈1,1 g), %40 gaz")]):
    a=fig.add_axes([(X[1]+0.25)/16,(Y0+0.45+(1-i)*1.6)/7.2,(W-0.5)/16,1.05/7.2])
    a.plot(t,s,color=c,lw=0.6); a.set_ylim(-lim,lim); a.set_xlim(0,t[-1])
    a.set_title(lab,fontsize=10.5,color=c,loc="left",pad=3,weight="bold")
    a.set_yticks([]); a.set_xticks([0,0.5,1]) if i==1 else a.set_xticks([])
    if i==1: a.set_xlabel("saniye",fontsize=9.5,color=C["mut"],labelpad=1)
    for sp in ["top","right","left"]+([] if i==1 else ["bottom"]): a.spines[sp].set_visible(False)
    a.tick_params(labelsize=9,colors=C["mut"]); a.set_facecolor(C["bg"])
# 3: ağ
bx=X[2]+0.3; by=Y0+2.75
blocks=[("evrişim",0.38),("evrişim",0.32),("evrişim",0.26),("evrişim",0.2),("havuz",0.14),("çıkış",0.1)]
xx=bx+0.05
for k,(lab,h) in enumerate(blocks):
    hh=h*3.2; ax.add_patch(Rectangle((xx,by-hh/2+0.1),0.32,hh,fc=C["acc"] if k<4 else C["mut"],ec="white",alpha=0.85))
    xx+=0.5
ax.text(bx+0.05,by-1.0,"4 evrişim → havuzlama → tam bağlı",fontsize=10,color=C["mut"])
ax.text(X[2]+0.2,Y0+0.95,"C7x/MMA hızlandırıcıda INT8",fontsize=11.5,color=C["ink"],weight="bold")
ax.text(X[2]+0.2,Y0+0.45,"≈4 ms / karar  ·  model 105 kB",fontsize=11.5,color=C["ink"])
# 4: karar
for k,(txt,c,sub) in enumerate([("SAĞLAM",C["ok"],"her saniye bir karar"),("ARIZALI",C["bad"],"kalkıştan önce uyarı")]):
    yy=Y0+2.75-k*1.25
    ax.add_patch(FancyBboxPatch((X[3]+0.45,yy-0.33),2.6,0.66,boxstyle="round,pad=0.02,rounding_size=0.12",fc=c,ec="none"))
    ax.text(X[3]+0.45+1.3,yy,txt,color="white",weight="bold",fontsize=15,ha="center",va="center")
    ax.text(X[3]+0.45+1.3,yy-0.55,sub,color=C["mut"],fontsize=10.5,ha="center",va="center")
ax.text(X[3]+0.2,Y0+0.3,"Sonraki adım: uçuş sırasında izleme",fontsize=10,color=C["mut"],style="italic")
# alt şerit
chips=[("0 / 216","sağlam pervanede yanlış alarm"),("108 / 108","bantlı pervane penceresi bulundu"),("25 / 108","aşınmış pervane (hafif hasar bulunamadı)"),("Ayrı gün","test kayıtları eğitimde yok")]
cw=(16-0.8-3*0.3)/4
for i,(big,small) in enumerate(chips):
    x=0.4+i*(cw+0.3)
    ax.add_patch(FancyBboxPatch((x,0.35),cw,1.0,boxstyle="round,pad=0.02,rounding_size=0.12",fc="white",ec=C["line"],lw=1.2))
    ax.text(x+cw/2,1.03,big,fontsize=19,weight="bold",color=C["acc"],va="center",ha="center")
    ax.text(x+cw/2,0.6,small,fontsize=11.5,color=C["ink"],va="center",ha="center")
fig.savefig(OUT,dpi=150,facecolor="white")
