import sys; sys.path.insert(0,"/home/gemstone/yonelme")
from servo import Servo
s=Servo(); print("guc",s.guc,"mod",s.m.flightmode,"arm",bool(s.m.motors_armed()),"cikis",s.cikis)
for p in ["RC1_MIN","RC1_MAX","RC1_DZ","RC2_MIN","RC2_MAX","RC2_DZ","RC1_REVERSED","RC2_REVERSED","MIXING_GAIN","MAN_EXPO_ROLL","MAN_EXPO_PITCH"]+[f"SERVO{i}_{k}" for i in (1,5,2,4) for k in ("MIN","TRIM","MAX","REVERSED")]:
    try: print(p,s.param(p),end=" | ")
    except RuntimeError as e: print(e,end=" | ")
