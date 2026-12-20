"""Donanım kontrolü: I2C hattını tarar, Deneyap modüllerini bulur ve birer kez okur/röleyi tıklatır.

    python3 i2c_tara.py          # ayarlar.yaml'daki bus
    python3 i2c_tara.py --bus 2
"""
import argparse
import time
from pathlib import Path

import yaml

ADLAR = {0x44: "sıcaklık-nem (SHT4x)", 0x45: "sıcaklık-nem (SHT4x, B)", 0x0F: "toprak nemi",
         0x0C: "röle", 0x3C: "OLED", 0x3D: "OLED", 0x6F: "Deneyap saat (gerek yok)"}

a = argparse.ArgumentParser()
a.add_argument("--bus", type=int)
arg = a.parse_args()
ayar = yaml.safe_load((Path(__file__).resolve().parent / "ayarlar.yaml").read_text(encoding="utf-8"))
if arg.bus is not None:
    ayar["i2c"]["bus"] = arg.bus

from smbus2 import SMBus  # noqa: E402
bus = int(ayar["i2c"]["bus"])
with SMBus(bus) as b:
    bulunan = []
    # 0x08-0x0F arası Deneyap mikrodenetleyicili modüller (toprak 0x0F, röle 0x0C): çıplak okuma
    # hattı kilitliyor, onları atla ve aşağıda komut yazarak yokla.
    from smbus2 import i2c_msg as _m
    for adr in range(0x03, 0x78):
        if 0x08 <= adr <= 0x0F:
            continue
        try:
            b.read_byte(adr)
            bulunan.append(adr)
        except OSError:
            pass
    for adr in (0x0C, 0x0F):
        try:
            b.i2c_rdwr(_m.write(adr, [0x00]))
            bulunan.append(adr)
        except OSError:
            pass
    # SHT4x salt okumaya cevap vermez; seri numarası komutu yazarak ayrıca yokla.
    from smbus2 import i2c_msg
    for adr in (0x44, 0x45):
        if adr in bulunan:
            continue
        try:
            b.i2c_rdwr(i2c_msg.write(adr, [0x89]))
            time.sleep(0.01)
            b.i2c_rdwr(i2c_msg.read(adr, 6))
            bulunan.append(adr)
        except OSError:
            pass
    bulunan.sort()
print(f"/dev/i2c-{bus}: " + (", ".join(f"0x{x:02X} {ADLAR.get(x, '?')}" for x in bulunan) or "hiç cihaz yok"))
if not bulunan:
    print("Kabloları ve bus numarasını kontrol edin:  ls /dev/i2c-*  ve  sudo i2cdetect -y -r <N>")
    raise SystemExit(1)

import sensorler  # noqa: E402
d = sensorler.Donanim(ayar)
print("Ölçüm:", d.olc())
if d.role_var:
    print("Röle 2 saniye açılıyor (tık sesi duymalısınız)...")
    d.role(True); time.sleep(2); d.role(False)
    print("Röle kapandı.")
else:
    print("Röle bulunamadı.")
