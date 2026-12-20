"""katman_olc.py çıktısından doğrulama katmanlarının kararlarını hesaplar (kartın canlı kipindeki kuralla aynı).

Katmanlar (kilitli hedef için, her kare):
  1 tespit      izleyici kilitli (başlatma 0,3 / takip 0,1)                           (zaten var)
  2 görünüm     izin son PENCERE karesindeki p(drone) ortalaması ≥ P_ESIK
  3 süreklilik  iz yaşı ≥ YAS_SN ve son YAS_SN içinde karelerin ≥ DOLULUK'unda görüldü
  4 yörünge     kutu en/boy oranının kareden kareye oynaması (kanat çırpma) ≤ OYNAMA_ESIK

Kullanım: .venv/bin/python araclar/katman_karar.py egitim/cikti/katman/halmstad_val.json [--ozellik]
"""

from __future__ import annotations

import argparse
import json
import math
from collections import deque
from pathlib import Path

# 04.12.2026: oynama eşiği 0,06 → 0,08 (Halmstad val + Anti-UAV300 val ayarı; bkz. drone_spark-dogrulama.ads)
VARSAYILAN = {"pencere": 15, "p_esik": 0.3, "yas_sn": 0.5, "doluluk": 0.7, "oynama_esik": 0.08, "oynama_pencere": 30}


def tur(ad: str) -> str:
    a = ad.upper()
    if "BIRD" in a or "VID_2026" in a:
        return "kus"
    if "DRONE" in a or "HALMSTAD" in a:
        return "drone"
    return "?"


def kararlar(video: dict, a: dict):
    """Her kare için (kilit, onay, katman bayrakları, özellikler)."""
    fps = video["fps"]
    cikti = []
    p_son: deque = deque(maxlen=a["pencere"])
    oran_son: deque = deque(maxlen=a["oynama_pencere"])
    gorulme: deque = deque()  # izin son kareleri: (t, kilitli)
    iz_bas = None
    for f in video["kareler"]:
        t = f["t"]
        if f["kilit"] and (f.get("yeni") or iz_bas is None):
            iz_bas = t
            p_son.clear(); oran_son.clear(); gorulme.clear()
        if not f["kilit"]:
            # kilit yoksa iz sürmüyor sayılır (kart izleyicisi 0,6 sn tolerans tanır; burada kilitsiz kare = görülmedi)
            gorulme.append((t, False))
            while gorulme and t - gorulme[0][0] > a["yas_sn"]:
                gorulme.popleft()
            if gorulme and not any(g[1] for g in gorulme):
                iz_bas = None
            cikti.append({"kilit": False, "onay": False})
            continue
        x1, y1, x2, y2 = f["kutu"]
        p_son.append(f["p"])
        oran_son.append(math.log(max(x2 - x1, 1) / max(y2 - y1, 1)))
        gorulme.append((t, True))
        while gorulme and t - gorulme[0][0] > a["yas_sn"]:
            gorulme.popleft()
        p_ort = sum(p_son) / len(p_son)
        yas = t - iz_bas
        dolu = sum(1 for g in gorulme if g[1]) / len(gorulme)  # kart: Drone_Spark.Dogrulama ile aynı
        if len(oran_son) >= 3:
            fark = [abs(oran_son[i] - oran_son[i - 1]) for i in range(1, len(oran_son))]
            oynama = sum(fark) / len(fark)
        else:
            oynama = 0.0
        k2 = p_ort >= a["p_esik"]
        k3 = yas >= a["yas_sn"] and dolu >= a["doluluk"]
        k4 = oynama <= a["oynama_esik"]
        cikti.append({"kilit": True, "onay": k2 and k3 and k4, "k2": k2, "k3": k3, "k4": k4,
                      "p_ort": p_ort, "yas": yas, "dolu": dolu, "oynama": oynama, "s": f["s"]})
    return cikti


def ozet(veri: dict, a: dict, ayrinti: bool = False):
    top = {"kus": [0, 0, 0], "drone": [0, 0, 0]}  # kare, kilitli, onaylı
    for ad, v in veri.items():
        tr = tur(ad)
        if tr not in top:
            continue
        k = kararlar(v, a)
        n, kl, on = len(k), sum(x["kilit"] for x in k), sum(x["onay"] for x in k)
        top[tr][0] += n; top[tr][1] += kl; top[tr][2] += on
        if ayrinti:
            red = {f"k{i}": sum(1 for x in k if x["kilit"] and not x[f"k{i}"]) for i in (2, 3, 4)}
            print(f"  {ad:28s} {tr:5s} kare {n:5d}  kilitli %{100 * kl / n:5.1f}  onaylı %{100 * on / n:5.1f}  "
                  f"ret {red}")
    for tr, (n, kl, on) in top.items():
        if n:
            print(f"{tr:5s}: kare {n:6d}  kilitli %{100 * kl / n:5.1f}  onaylı drone %{100 * on / n:5.1f}")
    return top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json", type=Path, nargs="+")
    ap.add_argument("--ozellik", action="store_true", help="kuş/drone kilitli karelerde özellik dağılımları")
    for k, v in VARSAYILAN.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    g = ap.parse_args()
    a = {k: getattr(g, k) for k in VARSAYILAN}
    veri = {}
    for j in g.json:
        veri.update(json.loads(j.read_text()))
    print("ayar:", a)
    ozet(veri, a, ayrinti=True)
    if g.ozellik:
        import numpy as np
        for oz in ("p_ort", "oynama", "dolu", "s"):
            for tr in ("kus", "drone"):
                d = [x[oz] for ad, v in veri.items() if tur(ad) == tr for x in kararlar(v, a) if x["kilit"]]
                if d:
                    q = np.percentile(d, [5, 25, 50, 75, 95])
                    print(f"  {oz:7s} {tr:5s} n {len(d):5d}  y5/25/50/75/95: " + " ".join(f"{x:.3f}" for x in q))


if __name__ == "__main__":
    main()
