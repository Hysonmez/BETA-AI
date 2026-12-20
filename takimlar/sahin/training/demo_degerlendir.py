"""demo.py kaydini (demo_kayit.csv) sahte ucusun gercegiyle (gercek.csv) karsilastirir.
Kullanim: python3 deney/demo_degerlendir.py veri/demo_sim deney/sonuclar/demo_sim/cpu [...]"""
import csv, math, statistics, sys

sim = sys.argv[1]
g = {s["ad"]: s for s in csv.DictReader(open(f"{sim}/gercek.csv"))}
for kayit in sys.argv[2:]:
    k = list(csv.DictReader(open(f"{kayit}/demo_kayit.csv")))
    gruplar = {"kagitta (>=%90)": [], "yarim (%10-90)": [], "disarida (<%10)": []}
    yon_hata = []
    for s in k:
        r = g[s["ad"]]
        o = float(r["kagitta_oran"])
        grup = "kagitta (>=%90)" if o >= 0.9 else ("yarim (%10-90)" if o >= 0.1 else "disarida (<%10)")
        hata = math.hypot(float(s["x_m"]) - float(r["x_m"]), float(s["y_m"]) - float(r["y_m"])) if s["kabul"] == "1" else None
        gruplar[grup].append((s, hata))
        fark = (float(s["yon_derece"]) - float(r["yon_derece"]) + 180) % 360 - 180
        yon_hata.append(abs(fark))
    print(f"== {kayit}: {len(k)} kare")
    for ad, l in gruplar.items():
        if not l:
            continue
        kabul = [h for _, h in l if h is not None]
        dogru = sum(1 for h in kabul if h < 10)
        yanlis = sum(1 for h in kabul if h >= 20)
        med = f"{statistics.median(kabul):.1f} m" if kabul else "-"
        print(f"  {ad:16s} n={len(l):3d} | kabul {len(kabul):3d} | <10 m {dogru:3d} (%{100 * dogru / len(l):.0f}) | "
              f"yanlis-ama-emin (>=20 m) {yanlis} | medyan hata {med}")
    sure = [float(s["sure_ms"]) for s in k]
    print(f"  yon ipucunun gercekten sapmasi: medyan {statistics.median(yon_hata):.1f}, en cok {max(yon_hata):.1f} derece | "
          f"kare suresi medyan {statistics.median(sure):.0f} ms, en cok {max(sure):.0f} ms")
    kac = [s for s in k if s["kabul"] == "1"]
    if kac:
        izler = [float(s["yer_izi_m"]) for s in k]
        print(f"  yer izi ipucu: {min(izler):.0f}-{max(izler):.0f} m (gercek "
              f"{min(float(r['yer_izi_m']) for r in g.values()):.0f}-{max(float(r['yer_izi_m']) for r in g.values()):.0f} m)")
