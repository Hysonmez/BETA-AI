#!/usr/bin/env python3
"""oxipilot simülatörü için rastgele görev uçuşu senaryoları üretir.

Her senaryo: kalkış, 3-6 rastgele waypoint, rastgele seyir hızı, rüzgâr ve
irtifa; ardından eve dönüş. Senaryolar oxipilot `sim-runner --scenario` ile
uçurulur ve giriş-tam log (`.oxl`) yazılır; bu loglar `veri_hazirla.py` ile
pencerelere bölünür.

    python senaryo_uret.py --cikti senaryolar --adet 120 --tohum 1000
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

SABLON = """# oxiguard: rastgele görev uçuşu (otomatik üretildi)
[scenario]
name = "{ad}"
description = "OxiGuard egitim/test ucusu"
vehicle = "quad_x_2kg"
duration_s = {sure:.1f}
seed = {tohum}
wind_ned_mps = [{rn:.2f}, {re:.2f}, 0.0]

[[events]]
t_s = 0.0
kind = "rc"
sticks = [1500, 1500, 1000, 1500]

[[events]]
t_s = 4.0
kind = "mission"
items = [
  {{ item = "takeoff", alt_m = {irtifa:.1f} }},
  {{ item = "change_speed", speed_mps = {hiz:.1f} }},
{waypointler}
]

[[events]]
t_s = 5.0
kind = "command"
command = "arm"

[[events]]
t_s = 5.5
kind = "command"
command = "mission_start"

[[assert]]
check = "events"
event = "CommandRejected"
max = 0
"""


def senaryo(ad: str, tohum: int, rng: random.Random) -> str:
    hiz = rng.uniform(3.0, 11.0)
    irtifa = rng.uniform(8.0, 40.0)
    n, e = 0.0, 0.0
    satirlar = []
    toplam = 0.0
    for _ in range(rng.randint(3, 6)):
        aci = rng.uniform(0, 2 * math.pi)
        mesafe = rng.uniform(25.0, 120.0)
        n2, e2 = n + mesafe * math.cos(aci), e + mesafe * math.sin(aci)
        # 400 m'lik kutunun içinde kal (geofence varsayılanlarına takılmamak için).
        n2, e2 = max(-180.0, min(180.0, n2)), max(-180.0, min(180.0, e2))
        toplam += math.hypot(n2 - n, e2 - e)
        n, e = n2, e2
        alt = max(5.0, irtifa + rng.uniform(-6.0, 6.0))
        satirlar.append(
            f'  {{ item = "waypoint", north_m = {n:.1f}, east_m = {e:.1f}, alt_m = {alt:.1f}, accept_radius_m = 2.0 }},'
        )
    satirlar.append('  { item = "return" },')
    toplam += math.hypot(n, e)
    sure = min(400.0, 15.0 + irtifa / 2.0 + toplam / hiz * 1.4 + 20.0)
    ruzgar = rng.uniform(0.0, 7.0)
    yon = rng.uniform(0, 2 * math.pi)
    return SABLON.format(
        ad=ad, sure=sure, tohum=tohum, rn=ruzgar * math.cos(yon), re=ruzgar * math.sin(yon),
        irtifa=irtifa, hiz=hiz, waypointler="\n".join(satirlar),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--adet", type=int, default=100)
    p.add_argument("--tohum", type=int, default=1000)
    a = p.parse_args()
    a.cikti.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.tohum)
    for i in range(a.adet):
        tohum = a.tohum + i
        ad = f"oxiguard_{tohum}"
        (a.cikti / f"{ad}.toml").write_text(senaryo(ad, tohum, rng), encoding="utf-8")
    print(f"{a.adet} senaryo yazıldı: {a.cikti}")


if __name__ == "__main__":
    main()
