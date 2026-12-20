import sys,time,statistics as st; sys.path.insert(0,"/home/gemstone/yonelme")
from servo import Servo
s=Servo(); m=s.m; hat=[]; jir=[]
assert 4.5<=s.guc[1]<=8.6, s.guc
for mesaj,us in ((125,40000),(27,40000)): m.mav.command_long_send(m.target_system,m.target_component,511,0,mesaj,us,0,0,0,0,0)
eski=m.recv_match
def dinle(*a,**k):
    x=eski(*a,**k)
    if x is not None:
        if x.get_type()=="POWER_STATUS": hat.append((time.time(),x.Vservo/1000))
        elif x.get_type()=="RAW_IMU": jir.append((time.time(),x.xgyro,x.ygyro,x.zgyro))
    return x
m.recv_match=dinle
def tit(a,b):
    q=[j for j in jir if a<=j[0]<b]
    return sum(st.pstdev(v) for v in list(zip(*q))[1:]) if len(q)>3 else -1
def tut(x,y,sure):
    hat.clear(); jir.clear(); t0=time.time()
    while time.time()-t0<sure:
        s.gonder(x,y); time.sleep(.02)
        if len(hat)>=8 and max(v[1] for v in hat[-8:])<4.5: raise SystemExit("DURDU: servo hatti surekli dusuk %s"%hat[-1][1])
    b=[v[1] for v in hat if v[0]-t0>=.9]
    return min(v[1] for v in hat), sum(b)/max(1,len(b)), tit(t0,t0+.7), tit(t0+.9,t0+sure)
try:
    for i in range(3):
        a=tut(0,0,1.8); print("hareketsiz: hat en dusuk %.3f ort %.3f V | titresim %.1f / %.1f"%a,"| ornek",len(hat),len(jir),flush=True)
    for g in (250,400):
        s.genlik=g
        for ad,x,y in (("SAG",1,0),("SOL",-1,0),("YUKARI",0,-1),("ASAGI",0,1)):
            h=tut(x,y,1.8); c=list(s.cikis); tut(0,0,1.0)
            print(f"{g} us {ad:7} 1:{c[0]} 5:{c[4]} 2:{c[1]} 4:{c[3]} motor:{c[2]} | hat en dusuk {h[0]:.3f} tutarken {h[1]:.3f} V | titresim hareket {h[2]:.1f} tutarken {h[3]:.1f}",flush=True)
finally: s.birak()
print("bitti, arm",bool(m.motors_armed()),"cikis",s.cikis)
