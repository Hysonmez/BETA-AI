"""20.12: 2. adim: merkez hesabi seceneklerini (homografi, afin, cezali en kucuk kareler) ayni eslerde karsilastir.
Secilen: ceza 1 (src/konum.py merkez_duzelt). Kullanim: python merkez_deney.py esler.pkl"""
import pickle,sys,math,numpy as np,cv2
R=pickle.load(open(sys.argv[1],"rb")); C=np.array([512.,512.])
def dene(ps,ph,M): return np.linalg.norm(cv2.perspectiveTransform(ps[:,None].astype(np.float64),M)[:,0]-ph,axis=1)
def mer(M): m=M@[512,512,1]; return m[:2]/m[2]
def benz(x,y,w=None):
    A,_=cv2.estimateAffinePartial2D(x,y,method=cv2.LMEDS); return A
def lsq(ps,ph,lam_p,lam_a,M,it=8,c=4.0):
    """Homografi en kucuk kareler; perspektif ve benzerlikten sapma (kesme) terimlerine ceza (ridge). Huber degil: agirlik 4 px Tukey.
    x=(ps-merkez)/400. y = (A x + t)/(1+g.x)"""
    x=(ps-C)/400.; o=ph.mean(0); y=(ph-o)/400.
    n=len(x); w=np.ones(n)
    T1=np.array([[1/400,0,-C[0]/400],[0,1/400,-C[1]/400],[0,0,1]]); T2=np.array([[1/400,0,-o[0]/400],[0,1/400,-o[1]/400],[0,0,1]])
    P=T2@M@np.linalg.inv(T1); P/=P[2,2]
    for _ in range(it):
        # parametre: a,b,c,d (A=[[a,-b],[b,a]]+[[c,d],[d,-c]]), t, g ; payda bir onceki adimdan
        den=1+P[2,0]*x[:,0]+P[2,1]*x[:,1]
        X,Y=x[:,0],x[:,1]; z=np.zeros(n); e=np.ones(n)
        r1=np.stack([X,-Y,X,Y,e,z,-y[:,0]*X,-y[:,0]*Y],1)/den[:,None]; r2=np.stack([Y,X,-Y,X,z,e,-y[:,1]*X,-y[:,1]*Y],1)/den[:,None]
        W=np.sqrt(np.concatenate([w,w])); Z=np.concatenate([r1,r2])*W[:,None]; q=np.concatenate([y[:,0]/den,y[:,1]/den])*W
        L=np.diag([0,0,lam_a,lam_a,0,0,lam_p,lam_p])
        s=np.linalg.solve(Z.T@Z+L+1e-9*np.eye(8),Z.T@q)
        P=np.array([[s[0]+s[2],-s[1]+s[3],s[4]],[s[1]+s[3],s[0]-s[2],s[5]],[s[6],s[7],1]])
        M2=np.linalg.inv(T2)@P@T1
        d=np.linalg.norm(cv2.perspectiveTransform((ps)[:,None],M2)[:,0]-ph,axis=1)
        w=np.clip(1-(d/(2*c))**2,0,None)**2
        if w.sum()<8: return M
    return M2
Y={"simdiki H":lambda s,h,i,M:M,
 "H en kucuk kare":lambda s,h,i,M:cv2.findHomography(s[i],h[i],0)[0],
 "afin":lambda s,h,i,M:np.vstack([np.linalg.lstsq(np.c_[s[i],np.ones(i.sum())],h[i],rcond=None)[0].T,[0,0,1]])}
for lp,la in ((0,0),(.3,.3),(1,1),(3,3),(10,10),(30,30),(100,100),(10,1),(30,3),(100,10)):
    Y[f"cezali p{lp} a{la}"]=(lambda lp,la:lambda s,h,i,M:lsq(s[dene(s,h,M)<12],h[dene(s,h,M)<12],lp,la,M))(lp,la)
SN={}
for ad,f in Y.items():
    er=[]; oy=[]
    for (st,d,g,s,h,A,inl,olc,kab,Ht) in R:
        if Ht is None or inl<60: continue
        s=s.astype(np.float64); h=h.astype(np.float64); M=Ht@np.linalg.inv(A); i=dene(s,h,M)<4
        M2=f(s,h,i,M); er.append(np.linalg.norm(mer(M2)*.5-g)); oy.append((dene(s,h,M2)<4).sum())
    er=np.array(er); SN[ad]=er
    print(f"{ad:22s} n={len(er)} ort {er.mean():.2f} med {np.median(er):.2f} p95 {np.percentile(er,95):.2f} max {er.max():.1f} | >5m {(er>5).sum()} >10m {(er>10).sum()} >20m {(er>20).sum()} | oy med {np.median(oy):.0f} <60 {(np.array(oy)<60).sum()}")
o=[r for r in R if r[9] is not None and r[6]>=60]
e=SN["simdiki H"]
for j in np.argsort(-e)[:14]: print(o[j][0],o[j][1],"oy",o[j][6],"olcek",round(o[j][7],3),{k:round(float(v[j]),1) for k,v in SN.items() if k in("simdiki H","afin","cezali p3 a3","cezali p30 a30")})
