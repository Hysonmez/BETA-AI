#!/usr/bin/env python3
"""Hedefin goruntudeki yerine gore Cube'a yonelme komutu (yalniz YER gosterimi).
Yalniz kanatcik (kanal 1) ve irtifa (kanal 2) oynar; motora (kanal 3) asla komut gitmez."""
import glob, os, sys, time
os.environ["MAVLINK20"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
from pymavlink import mavutil

ELLEME = 65535          # bu kanala karisma
X_YON, Y_YON = 1, -1    # Y: 19 Aralik denemesinde kuyruk ters gitti, cevrildi. Yuzey ters giderse isareti degistirin


class Servo:
    def __init__(self, genlik=500):
        port = glob.glob("/dev/serial/by-id/*CubeOrange*if00")
        if not port: raise RuntimeError("Cube bulunamadi, USB kablosuna bakin")
        self.m = mavutil.mavlink_connection(port[0], baud=115200, source_system=255)
        if not self.m.wait_heartbeat(timeout=10): raise RuntimeError("Cube cevap vermiyor")
        self.genlik, self.cikis, self.guc = genlik, None, None
        for mesaj, us in ((36, 100000), (125, 500000)):   # SERVO_OUTPUT_RAW, POWER_STATUS
            self.m.mav.command_long_send(self.m.target_system, self.m.target_component, 511, 0, mesaj, us, 0, 0, 0, 0, 0)
        self.orta = [self.param("RC1_TRIM"), self.param("RC2_TRIM")]
        self.dinle(1.5)
        self.denetle()

    def param(self, ad):
        for _ in range(3):
            self.m.mav.param_request_read_send(self.m.target_system, self.m.target_component, ad.encode(), -1)
            son = time.time() + 1
            while time.time() < son:
                x = self.m.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.3)
                if x and x.param_id == ad: return int(x.param_value)
        raise RuntimeError(ad + " okunamadi")

    def dinle(self, sure=0):
        son = time.time() + sure
        while True:
            x = self.m.recv_match(blocking=sure > 0, timeout=0.05)
            if x is not None:
                if x.get_type() == "SERVO_OUTPUT_RAW": self.cikis = [getattr(x, f"servo{i}_raw") for i in range(1, 6)]
                elif x.get_type() == "POWER_STATUS": self.guc = (x.Vcc / 1000, x.Vservo / 1000)
            if time.time() >= son and (sure > 0 or x is None): return

    def denetle(self):
        if self.m.motors_armed(): raise RuntimeError("MOTOR KILIDI ACIK, komut gonderilmiyor")
        if self.m.flightmode != "MANUAL": raise RuntimeError("mod MANUAL degil: " + self.m.flightmode)

    def gonder(self, x, y):
        """x: -1 sol .. +1 sag,  y: -1 yukari .. +1 asagi (goruntudeki yer)"""
        self.dinle(); self.denetle()
        x, y = (max(-1, min(1, v)) for v in (x, y))
        self.m.mav.rc_channels_override_send(self.m.target_system, self.m.target_component,
            int(self.orta[0] + X_YON * self.genlik * x), int(self.orta[1] + Y_YON * self.genlik * y), *[ELLEME] * 6)

    def birak(self):
        self.m.mav.rc_channels_override_send(self.m.target_system, self.m.target_component, 0, 0, *[ELLEME] * 6)


if __name__ == "__main__":
    s = Servo()
    print(f"Cube {s.guc[0]:.2f} V | servo hatti {s.guc[1]:.2f} V | orta {s.orta} | cikis {s.cikis}", flush=True)
    if not 4.5 <= s.guc[1] <= 8.6: sys.exit("SERVO HATTINDA UYGUN GERILIM YOK, hareket denenmedi")
    try:
        for ad, x, y in (("ORTA", 0, 0), ("SAG", 1, 0), ("ORTA", 0, 0), ("SOL", -1, 0), ("ORTA", 0, 0),
                         ("YUKARI", 0, -1), ("ORTA", 0, 0), ("ASAGI", 0, 1), ("ORTA", 0, 0)):
            for _ in range(20): s.gonder(x, y); time.sleep(0.1)
            print(f"{ad:7} 1:{s.cikis[0]} 5:{s.cikis[4]} (kanatcik)  2:{s.cikis[1]} 4:{s.cikis[3]} (V kuyruk)  3:{s.cikis[2]} (motor)", flush=True)
    finally:
        s.birak()
