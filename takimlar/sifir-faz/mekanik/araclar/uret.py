"""Basit tıklatma kafası: STL + PNG üretimi ve kabul kontrolleri -> kabul_raporu.md

    python araclar/uret.py            # her şey
    python araclar/uret.py --kontrol  # yalnızca kontroller

Gerekenler: OpenSCAD 2021.01+, pip install numpy trimesh manifold3d
"""
import argparse
import itertools
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import trimesh

K = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STL, PNG, CACHE = (os.path.join(K, d) for d in ("stl", "onizleme", ".kontrol"))
HAC_TOL = 0.5   # mm³ altı kesişim = yüzey teması


def openscad_exe():
    for p in [shutil.which("openscad"), r"C:\Program Files\OpenSCAD\openscad.com", "/usr/bin/openscad",
              "/Applications/OpenSCAD.app/Contents/MacOS/OpenSCAD"]:
        if p and os.path.exists(p):
            return p
    sys.exit("OpenSCAD bulunamadı")


OS = openscad_exe()


def scad(src, out, defs=(), extra=()):
    cmd = [OS, "-o", out, *extra]
    for k, v in defs:
        cmd += ["-D", f"{k}={v}"]
    r = subprocess.run(cmd + [src], capture_output=True, text=True, cwd=K)
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError(f"{out}: OpenSCAD hatası\n{(r.stdout + r.stderr)[-2000:]}")


PRINT = [  # (STL, scad, tanımlar, adet)
    ("kafa", "parcalar/kafa.scad", [], 1),
    ("vurucu_kol_t12", "parcalar/vurucu_kol.scad", [("ft", "1.2")], 1),
    ("vurucu_kol_t16", "parcalar/vurucu_kol.scad", [("ft", "1.6")], 1),
    ("vurucu_kol_t20", "parcalar/vurucu_kol.scad", [("ft", "2.0")], 1),
    ("temas_basligi_x6", "parcalar/temas_basligi.scad", [], 1),
]
OBJ = [("kafa", 0), ("kol", 0), ("kol", 1), ("bilye", 0), ("bilye", 1), ("servo", 0), ("kart", 0), ("baslik", 0),
       ("ayak", 0), ("somun", 0), ("panel", 0)]
IZIN = {frozenset(["kol", "bilye"]): "bilye sıkı geçme"}


def params():
    pv = {}
    for l in open(os.path.join(K, "params.scad"), encoding="utf-8"):
        m = re.match(r"^(\w+)\s*=\s*(-?[\d.]+)\s*;", l)
        if m:
            pv[m.group(1)] = float(m.group(2))
    m = re.search(r"foot_xy\s*=\s*\[([-\d.]+),\s*([-\d.]+)\]", open(os.path.join(K, "params.scad"), encoding="utf-8").read())
    pv["foot_x"], pv["foot_y"] = float(m.group(1)), float(m.group(2))
    return pv


def inter_vol(a, b):
    lo, hi = np.maximum(a.bounds[0], b.bounds[0]), np.minimum(a.bounds[1], b.bounds[1])
    if np.any(hi - lo <= 1e-6):
        return 0.0
    r = trimesh.boolean.intersection([a, b], engine="manifold")
    return float(abs(r.volume)) if r is not None and len(r.faces) else 0.0


def literal_scan():
    allowed = {"0", "1", "2", "90", "180", "360"}
    bad = []
    files = [os.path.join(K, f) for f in ("lib.scad", "assembly.scad")] + \
            [os.path.join(K, "araclar", f) for f in os.listdir(os.path.join(K, "araclar")) if f.endswith(".scad")] + \
            [os.path.join(K, "parcalar", f) for f in os.listdir(os.path.join(K, "parcalar")) if f.endswith(".scad")]
    for f in files:
        for i, line in enumerate(open(f, encoding="utf-8"), 1):
            code = re.sub(r'"[^"]*"', "", line.split("//")[0])
            bad += [f"{os.path.relpath(f, K)}:{i}: {m.group(1)}" for m in re.finditer(r"(?<![\w.])(\d+\.?\d*)(?![\w.])", code)
                    if m.group(1) not in allowed]
    meas = [l.strip() for l in open(os.path.join(K, "params.scad"), encoding="utf-8") if "[ÖLÇ]" in l and "=" in l]
    return bad, meas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kontrol", action="store_true")
    a = ap.parse_args()
    for d in (STL, PNG, CACHE):
        os.makedirs(d, exist_ok=True)
    if not a.kontrol:
        print("STL'ler, önizlemeler…", flush=True)
        jobs = [(p[1], os.path.join(STL, p[0] + ".stl"), p[2], ()) for p in PRINT]
        img = ["--imgsize=1500,1100", "--viewall", "--autocenter", "--colorscheme=Tomorrow"]
        jobs += [("assembly.scad", os.path.join(PNG, "montaj_izometrik.png"), [("hammer", '"rest"')], img + ["--camera=0,0,0,55,0,25,0"]),
                 ("assembly.scad", os.path.join(PNG, "montaj_ust.png"), [], img + ["--camera=0,0,0,0,0,0,0", "--projection=o"]),
                 ("assembly.scad", os.path.join(PNG, "kose_A1.png"), [("cell", "[0,0]"), ("hammer", '"strike"')], img + ["--camera=0,0,0,55,0,25,0"]),
                 ("araclar/kafa_yakin.scad", os.path.join(PNG, "kafa_yakin.png"), [], img + ["--camera=0,0,0,55,0,20,0"]),
                 ("araclar/kafa_yakin.scad", os.path.join(PNG, "kafa_on.png"), [], img + ["--camera=0,0,0,90,0,0,0", "--projection=o"])]
        jobs += [("araclar/kontrol_parca.scad", os.path.join(CACHE, f"{o}_{k}.stl"), [("obj", f'"{o}"'), ("k", str(k))], ()) for o, k in OBJ]
        with ThreadPoolExecutor(os.cpu_count() or 4) as ex:
            list(ex.map(lambda j: scad(*j), jobs))

    pv = params()
    M = {o: trimesh.load(os.path.join(CACHE, f"{o[0]}_{o[1]}.stl"), force="mesh") for o in OBJ}
    rapor = ["# Kabul kontrolleri raporu", "", "`python araclar/uret.py` ile üretilir.", ""]
    sonuc = []

    # 1. Baskı alanı + filament
    rapor += ["## 1. Baskı parçaları ve filament", "", "| STL | Adet | X × Y × Z (mm) | Dolu hacim (cm³) | Tahmini filament (g) |", "|---|---|---|---|---|"]
    ok, top = True, 0.0
    for p in PRINT:
        m = trimesh.load(os.path.join(STL, p[0] + ".stl"), force="mesh")
        e = m.bounds[1] - m.bounds[0]
        ok &= bool(np.all(e <= [220, 220, 200]) and abs(m.bounds[0][2]) < 1e-3)
        g = m.volume / 1000 * pv["pla_density"] * pv["infill_factor"]
        if p[0] in ("kafa", "vurucu_kol_t16", "temas_basligi_x6"):
            top += g
        rapor.append(f"| `{p[0]}.stl` | {p[3]} | {e[0]:.0f} × {e[1]:.0f} × {e[2]:.0f} | {m.volume / 1000:.1f} | {g:.1f} |")
    rapor += ["", f"Kafa + bir kol + başlıklar: **≈ {top:.0f} g PLA** (3 duvar, %25 dolulukla kabaca; dolu hacmin "
              f"%{pv['infill_factor'] * 100:.0f}'i). Üç kol sürümünü birden basarsanız birkaç gram eklenir.", ""]
    sonuc.append(("STL'ler 220 × 220 × 200'e sığıyor", ok))

    # 2. Çakışma
    bad, izinli = [], set()
    for k, durum in ((0, "vuruş anı"), (1, "dinlenme")):
        objs = [o for o in OBJ if o[0] not in ("kol", "bilye") or o[1] == k]
        for x, y in itertools.combinations(objs, 2):
            v = inter_vol(M[x], M[y])
            if v > HAC_TOL:
                if frozenset([x[0], y[0]]) in IZIN:
                    izinli.add(IZIN[frozenset([x[0], y[0]])])
                else:
                    bad.append(f"{durum}: `{x[0]}` × `{y[0]}` = {v:.2f} mm³")
    rapor += ["## 2. Çakışma (kafa parçaları, servo, kart, bilye, panel)", "",
              "✅ Çakışma yok (vuruş anında ve dinlenmede)." if not bad else "❌ " + "; ".join(bad),
              f"Bilerek bırakılan: {', '.join(sorted(izinli))}." if izinli else "", ""]
    sonuc.append(("Çakışma yok", not bad))

    # 3. Vuruş noktası, temas ucu, kenar hücreler
    b0, t0 = M[("bilye", 0)], M[("baslik", 0)]
    bc = (b0.bounds[0] + b0.bounds[1]) / 2
    tc = (t0.bounds[0] + t0.bounds[1]) / 2
    half, n, pitch = pv["panel_size"] / 2, int(pv["grid_n"]), pv["pitch"]
    edge = (n - 1) / 2 * pitch
    fr = pv["foot_d"] / 2
    pts = [(-pv["foot_x"], pv["foot_y"], fr), (pv["foot_x"], pv["foot_y"], fr), (tc[0], tc[1], pv["dome_tip_r"])]
    inside = all(abs(x) + edge + r <= half and abs(y) + edge + r <= half for x, y, r in [(px, py, pr) for px, py, pr in pts])
    ok3 = abs(bc[0]) < 0.05 and abs(bc[1]) < 0.05 and abs(b0.bounds[0][2]) < 0.05 and abs(t0.bounds[0][2]) < 0.05 and inside
    rapor += ["## 3. Vuruş noktası ve kenar hücreler", "",
              f"{'✅' if ok3 else '❌'} Vuruş anında bilyenin alt noktası kafa orijininde ({bc[0]:+.3f}, {bc[1]:+.3f}, {b0.bounds[0][2]:+.3f}) mm. "
              f"Temas ucu +Y {tc[1]:.1f} mm'de panele değiyor. Kafa en kenar hücrede (merkez ±{edge:.0f}) dururken iki ayak ve "
              f"temas ucu panelin içinde kalıyor (panel ±{half:.0f}).", ""]
    sonuc.append(("Vuruş noktası, ayaklar her hücrede panelde", ok3))

    # 4. Dinlenme ve plaka yüksekliği
    b1 = M[("bilye", 1)].bounds[0][2]
    pz = M[("kafa", 0)].bounds[0][2]
    ok4 = b1 >= 6 and pz >= 3 - 1e-6
    rapor += ["## 4. Yükseklikler", "", f"{'✅' if ok4 else '❌'} Dinlenmede bilye panelden {b1:.1f} mm yukarıda. "
              f"Plakanın altı panelden {pz:.1f} mm yukarıda (yalnızca ayaklar, temas ucu ve bilye panele değer).", ""]
    sonuc.append(("Dinlenmede bilye ≥ 6 mm, plaka panele değmiyor", ok4))

    # 5. Denge: 3 nokta (2 ayak + uç) üzerindeki yükler
    kut = []   # (kütle g, ağırlık merkezi)
    for o, kg in ((("kafa", 0), None), (("kol", 1), None), (("servo", 0), pv["sg90_mass"]), (("kart", 0), pv["board_mass"]),
                  (("bilye", 1), pv["ball_mass"]), (("somun", 0), pv["nut_mass"] * pv["nut_count"])):
        m = M[o]
        mass = kg if kg is not None else m.volume / 1000 * pv["pla_density"] * pv["infill_factor"]
        kut.append((mass, m.center_mass if m.is_watertight else m.bounds.mean(0)))
    W = sum(k for k, _ in kut)
    cx, cy = (sum(k * c[0] for k, c in kut) / W, sum(k * c[1] for k, c in kut) / W)
    P = np.array([[1, 1, 1], [-pv["foot_x"], pv["foot_x"], tc[0]], [pv["foot_y"], pv["foot_y"], tc[1]]])
    F = np.linalg.solve(P, [W, W * cx, W * cy])
    ok5 = bool(np.all(F > 0.1 * W / 3))
    rapor += ["## 5. Denge ve temas ucundaki yük", "",
              f"{'✅' if ok5 else '❌'} Toplam ≈ {W:.0f} g ({pv['nut_count']:.0f} M8 somun dahil), ağırlık merkezi "
              f"(x, y) = ({cx:+.1f}, {cy:+.1f}) mm. Yük dağılımı: sol ayak {F[0]:.1f} g, sağ ayak {F[1]:.1f} g, "
              f"**temas ucu {F[2]:.1f} g** (≈ {F[2] * 9.81e-3:.2f} N). Üç yük de pozitif: kafa devrilmez. "
              f"Somun sayısı `nut_count` ile değişir; uçtaki yük ağırlık merkezine göre değişir.", ""]
    sonuc.append(("Kafa dengede, temas ucu yüklü", ok5))

    # 6. Sabitler
    lit, meas = literal_scan()
    rapor += ["## 6. Bütün sabit sayılar params.scad'da", "",
              "✅ Diğer .scad dosyalarında sayı sabiti yok (0, 1, 2 ve dik açılar hariç)." if not lit else "❌ " + ", ".join(lit),
              "", f"[ÖLÇ] işaretli, parça gelince ölçülecek {len(meas)} değer:", ""] + [f"- `{m}`" for m in meas]
    sonuc.append(("Sabitler params.scad'da", not lit))

    r_ = subprocess.run([OS, "-o", os.path.join(CACHE, "deger.echo"), "-D", 'obj="echo"', "araclar/kontrol_parca.scad"], capture_output=True, text=True, cwd=K)
    ef = os.path.join(CACHE, "deger.echo")
    vals = re.findall(r'DEGER (.*)"', r_.stdout + r_.stderr + (open(ef, encoding="utf-8").read() if os.path.exists(ef) else ""))
    rapor += ["", "## Hesaplanan değerler", "", "```", *vals, "```", ""]
    rapor[4:4] = ["| Kontrol | Sonuç |", "|---|---|"] + [f"| {x} | {'✅' if y else '❌'} |" for x, y in sonuc] + [""]
    open(os.path.join(K, "kabul_raporu.md"), "w", encoding="utf-8").write("\n".join(rapor))
    for x, y in sonuc:
        print(("OK   " if y else "HATA ") + x)
    for b in bad + lit:
        print("  ", b)


if __name__ == "__main__":
    main()
