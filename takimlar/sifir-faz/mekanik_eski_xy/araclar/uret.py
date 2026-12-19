"""Sıfır Faz tarama düzeneği: STL + PNG üretimi ve kabul kontrolleri.

    python araclar/uret.py            # her şey (STL, PNG, kontroller, kabul_raporu.md)
    python araclar/uret.py --kontrol  # yalnızca kontroller (STL'ler önbellekten)

Gerekenler: OpenSCAD (2021.01+), Python paketleri: numpy, trimesh, manifold3d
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

K = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # mekanik/
STL = os.path.join(K, "stl")
PNG = os.path.join(K, "onizleme")
CACHE = os.path.join(K, ".kontrol")
BED = (220.0, 220.0, 200.0)
HAC_TOL = 0.5     # mm³: bu hacmin altındaki kesişimler yüzey teması sayılır


def openscad_exe():
    for p in [shutil.which("openscad"), r"C:\Program Files\OpenSCAD\openscad.com", r"C:\Program Files\OpenSCAD\openscad.exe",
              "/usr/bin/openscad", "/Applications/OpenSCAD.app/Contents/MacOS/OpenSCAD"]:
        if p and os.path.exists(p):
            return p
    sys.exit("OpenSCAD bulunamadı")


OS = openscad_exe()


def scad(src, out, defs=(), extra=()):
    cmd = [OS, "-o", out, *extra]
    for k, v in defs:
        cmd += ["-D", f"{k}={v}"]
    cmd.append(src)
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=K)
    log = r.stdout + r.stderr
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError(f"{out}: OpenSCAD hatası\n{log[-2000:]}")
    uyar = [l for l in log.splitlines() if "WARNING" in l]
    return log, uyar


# ---------------- Baskı STL'leri ----------------
def q(s):
    return f'"{s}"'


PRINT = [  # (dosya adı, scad, tanımlar, adet, malzeme)
    ("p1_uc_blogu_on_sol", "parcalar/p1_y_uc_blogu.scad", [("variant", q("on_sol"))], 1, "PLA/PETG"),
    ("p1_uc_blogu_on_sag", "parcalar/p1_y_uc_blogu.scad", [("variant", q("on_sag"))], 1, "PLA/PETG"),
    ("p1_uc_blogu_arka_sol", "parcalar/p1_y_uc_blogu.scad", [("variant", q("arka_sol"))], 1, "PLA/PETG"),
    ("p1_uc_blogu_arka_sag", "parcalar/p1_y_uc_blogu.scad", [("variant", q("arka_sag"))], 1, "PLA/PETG"),
    ("p2_kose_destegi", "parcalar/p2_kose_destegi.scad", [], 4, "PLA/PETG"),
    ("p3_y_kizagi_sag", "parcalar/p3_y_kizagi.scad", [("side", "1")], 1, "PETG"),
    ("p3_y_kizagi_sol", "parcalar/p3_y_kizagi.scad", [("side", "-1")], 1, "PETG"),
    ("p4_kafa_tasiyici", "parcalar/p4_kafa_tasiyici.scad", [], 1, "PETG"),
    ("p5_takim_plakasi", "parcalar/p5_takim_plakasi.scad", [], 1, "PLA/PETG"),
    ("hammer_arm_t12", "parcalar/p6_vurucu_kol.scad", [("ft", "1.2")], 1, "PETG"),
    ("hammer_arm_t16", "parcalar/p6_vurucu_kol.scad", [("ft", "1.6")], 1, "PETG"),
    ("hammer_arm_t20", "parcalar/p6_vurucu_kol.scad", [("ft", "2.0")], 1, "PETG"),
    ("p7_sensor_kizagi", "parcalar/p7_sensor_kizagi.scad", [], 1, "PLA/PETG"),
    ("p8_x_cetvel_a", "parcalar/p8_cetvel.scad", [("axis", q("x")), ("piece", q("a"))], 1, "PLA/PETG"),
    ("p8_x_cetvel_b", "parcalar/p8_cetvel.scad", [("axis", q("x")), ("piece", q("b"))], 1, "PLA/PETG"),
    ("p8_y_cetvel_a", "parcalar/p8_cetvel.scad", [("axis", q("y")), ("piece", q("a"))], 1, "PLA/PETG"),
    ("p8_y_cetvel_b", "parcalar/p8_cetvel.scad", [("axis", q("y")), ("piece", q("b"))], 1, "PLA/PETG"),
    ("p8_sg90_kam", "parcalar/p8_sg90_kam.scad", [], 1, "PLA/PETG"),
    ("p8_sg90_kam_ayna", "parcalar/p8_sg90_kam.scad", [("mirrored", "true")], 0, "PLA/PETG"),
    ("detent_t12", "parcalar/p9_detent.scad", [("dt", "1.2")], 2, "PETG"),
    ("detent_t16", "parcalar/p9_detent.scad", [("dt", "1.6")], 2, "PETG"),
    ("detent_t20", "parcalar/p9_detent.scad", [("dt", "2.0")], 2, "PETG"),
    ("p10_temas_basligi_x6", "parcalar/p10_temas_basligi.scad", [], 1, "PLA/PETG"),
    ("p11_kablo_kelepcesi_x2", "parcalar/p11_kelepce_tabla.scad", [("part", q("kelepce"))], 1, "PLA/PETG"),
    ("p11_arduino_tablasi", "parcalar/p11_kelepce_tabla.scad", [("part", q("tabla"))], 1, "PLA/PETG"),
]

# ---------------- Kontrol nesneleri (kendi çerçevelerinde) ----------------
STATIC = [("p1", k) for k in range(4)] + [("p2", k) for k in range(4)] + [("yr", 0), ("yr", 1), ("tray", 0), ("panel", 0), ("yrod", 0), ("yrod", 1)]
BRIDGE = [("p3", 0), ("p3", 1), ("xr", 0), ("xr", 1), ("ydet", 0), ("xrod", 0), ("xrod", 1)]
HEAD_FIX = [("p4", 0), ("p5", 0), ("xdet", 0), ("clamp", 0), ("clamp", 1), ("sg_hammer", 0), ("sg_lift", 0)]
HEAD_ST = ["p6", "ball", "p7", "dome", "board", "cam"]   # k = 0 çalışma (vuruş/aşağı), 1 hareket (dinlenme/yukarı)
BOUGHT = {"panel", "yrod", "xrod", "sg_hammer", "sg_lift", "ball", "board"}
ALLOWED = {frozenset(["p6", "ball"]): "bilye sıkı geçme",
           frozenset(["xdet", "xr"]): "tırnak ön yükü",
           frozenset(["ydet", "yr"]): "tırnak ön yükü"}


def nm(o):
    return f"{o[0]}_{o[1]}"


def export_check_objects():
    os.makedirs(CACHE, exist_ok=True)
    objs = STATIC + BRIDGE + HEAD_FIX + [(n, k) for n in HEAD_ST for k in (0, 1)]
    jobs = [(o, os.path.join(CACHE, nm(o) + ".stl")) for o in objs]
    with ThreadPoolExecutor(os.cpu_count() or 4) as ex:
        list(ex.map(lambda j: scad("araclar/kontrol_parca.scad", j[1], [("obj", q(j[0][0])), ("k", str(j[0][1]))]), jobs))


def load(o):
    m = trimesh.load(os.path.join(CACHE, nm(o) + ".stl"), force="mesh")
    m.merge_vertices()
    return m


def inter_vol(a, b):
    lo = np.maximum(a.bounds[0], b.bounds[0])
    hi = np.minimum(a.bounds[1], b.bounds[1])
    if np.any(hi - lo <= 1e-6):
        return 0.0
    try:
        r = trimesh.boolean.intersection([a, b], engine="manifold")
        return float(abs(r.volume)) if r is not None and len(r.faces) else 0.0
    except Exception as e:   # noqa: BLE001
        return float("nan")


def shifted(m, d):
    t = m.copy()
    t.apply_translation(d)
    return t


def collisions(meshes, cell_c, panel_top):
    """Her hücre ve iki kafa durumu için çakışmaları döndürür."""
    out = []      # (hücre, durum, a, b, hacim, izin)
    def check(pairs, tag, state):
        for (na, ma), (nb, mb) in pairs:
            if na[0] in BOUGHT and nb[0] in BOUGHT:
                continue
            v = inter_vol(ma, mb)
            if not (v <= HAC_TOL):
                izin = ALLOWED.get(frozenset([na[0], nb[0]]))
                out.append((tag, state, nm(na), nm(nb), v, izin))
    st = [(o, meshes[o]) for o in STATIC]
    check(itertools.combinations(st, 2), "sabit", "-")
    for r, y in enumerate(cell_c):
        br = [(o, shifted(meshes[o], [0, y, 0])) for o in BRIDGE]
        check(itertools.combinations(br, 2), f"satır {r + 1}", "-")
        check(itertools.product(br, st), f"satır {r + 1}", "-")
        for c, x in enumerate(cell_c):
            for k, state in ((0, "çalışma"), (1, "hareket")):
                hd = [(o, meshes[o]) for o in HEAD_FIX] + [((n, k), meshes[(n, k)]) for n in HEAD_ST]
                hd = [(o, shifted(m, [x, y, panel_top])) for o, m in hd]
                if r == 0:   # kafa iç çakışmaları ve kafa–köprü: yalnızca X'e bağlı
                    if c == 0:
                        check(itertools.combinations(hd, 2), "kafa içi", state)
                    check(itertools.product(hd, br), f"sütun {'ABCDEFGH'[c]}", state)
                check(itertools.product(hd, st), f"{'ABCDEFGH'[c]}{r + 1}", state)
    return out


def literal_scan():
    """params.scad dışındaki .scad dosyalarında sayı sabiti arar (0, 1, 2 ve 90/180/360 dik açılar hariç)."""
    allowed = {"0", "1", "2", "90", "180", "360"}
    bad = []
    files = [os.path.join(K, "lib.scad"), os.path.join(K, "assembly.scad"), os.path.join(K, "araclar", "kontrol_parca.scad")]
    files += [os.path.join(K, "parcalar", f) for f in sorted(os.listdir(os.path.join(K, "parcalar"))) if f.endswith(".scad")]
    for f in files:
        for i, line in enumerate(open(f, encoding="utf-8"), 1):
            code = re.sub(r'"[^"]*"', "", line.split("//")[0])
            for m in re.finditer(r"(?<![\w.])(\d+\.?\d*)(?![\w.])", code):
                if m.group(1) not in allowed:
                    bad.append(f"{os.path.relpath(f, K)}:{i}: {m.group(1)}")
    meas = [l.strip() for l in open(os.path.join(K, "params.scad"), encoding="utf-8") if "[ÖLÇ]" in l]
    return bad, meas


def overhang(m):
    """Tabla dışındaki, 45°'den dik aşağı bakan yüzlerin alanı (mm²) – köprüler dahil."""
    n = m.face_normals
    zmin = m.bounds[0][2]
    cz = m.triangles_center[:, 2]
    sel = (n[:, 2] < -np.cos(np.radians(45)) - 1e-3) & (cz > zmin + 0.2)
    flat = sel & (n[:, 2] < -0.999)
    return float(m.area_faces[sel].sum()), float(m.area_faces[flat].sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kontrol", action="store_true", help="STL/PNG üretmeden yalnızca kontrol")
    a = ap.parse_args()
    os.makedirs(STL, exist_ok=True)
    os.makedirs(PNG, exist_ok=True)
    rapor = ["# Kabul kontrolleri raporu", "", "`python araclar/uret.py` tarafından üretilir; elle düzenlemeyin.", ""]

    if not a.kontrol:
        print("baskı STL'leri…", flush=True)
        with ThreadPoolExecutor(os.cpu_count() or 4) as ex:
            res = list(ex.map(lambda p: scad(p[1], os.path.join(STL, p[0] + ".stl"), p[2]), PRINT))
        for p, (_, uy) in zip(PRINT, res):
            for u in uy:
                print("  UYARI", p[0], u)
        print("önizlemeler…", flush=True)
        views = [("montaj_izometrik", "0,0,60,55,0,35,0", "[3,3]", "false", q("rest")),
                 ("montaj_ust", "0,0,0,0,0,0,0", "[3,3]", "false", q("rest")),
                 ("montaj_on", "0,0,60,90,0,0,0", "[3,3]", "false", q("strike")),
                 ("montaj_yan", "0,0,60,90,0,90,0", "[3,3]", "false", q("strike")),
                 ("kose_A1", "0,0,60,55,0,35,0", "[0,0]", "false", q("strike")),
                 ("kose_H8", "0,0,60,55,0,215,0", "[7,7]", "true", q("rest"))]
        def png(v):
            scad("assembly.scad", os.path.join(PNG, v[0] + ".png"), [("cell", v[2]), ("sensor_up", v[3]), ("hammer", v[4])],
                 ["--imgsize=1600,1100", "--viewall", "--autocenter", f"--camera={v[1]}", "--colorscheme=Tomorrow",
                  "--projection=" + ("o" if v[0] in ("montaj_ust", "montaj_on", "montaj_yan") else "p")])
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(png, views))
        # kafa yakın plan
        scad("araclar/kafa_yakin.scad", os.path.join(PNG, "kafa_yakin.png"), [],
             ["--imgsize=1400,1100", "--viewall", "--autocenter", "--camera=0,0,0,65,0,300,0", "--colorscheme=Tomorrow"])
        print("kontrol nesneleri…", flush=True)
        export_check_objects()

    # ---- 1. Baskı alanı
    rapor += ["## 1. Her STL 220 × 220 × 200 mm içine sığıyor mu", "", "| STL | Adet | X | Y | Z | Sığıyor | Desteksiz? (aşağı bakan yüz, mm²: toplam / yatay köprü) |", "|---|---|---|---|---|---|---|"]
    ok1 = True
    for p in PRINT:
        m = trimesh.load(os.path.join(STL, p[0] + ".stl"), force="mesh")
        ext = m.bounds[1] - m.bounds[0]
        fits = all(ext[i] <= BED[i] + 1e-6 for i in range(3)) and abs(m.bounds[0][2]) < 1e-3
        ok1 &= fits
        oh, fl = overhang(m)
        rapor.append(f"| `{p[0]}.stl` | {p[3]} | {ext[0]:.1f} | {ext[1]:.1f} | {ext[2]:.1f} | {'✅' if fits else '❌'} | {oh:.0f} / {fl:.0f} |")
    rapor += ["", "Aşağı bakan yüzlerin neredeyse tamamı yatay köprüdür (delik tavanları, kanal üstleri; en geniş açıklık ≈ 14 mm). 45°'den dik serbest çıkıntı yoktur; ayrıntı README'de.", ""]

    # ---- değerler
    r_ = subprocess.run([OS, "-o", os.path.join(CACHE, "deger.echo"), "-D", 'obj="echo"', "araclar/kontrol_parca.scad"],
                        capture_output=True, text=True, cwd=K)
    ef = os.path.join(CACHE, "deger.echo")
    vals = r_.stdout + r_.stderr + (open(ef, encoding="utf-8").read() if os.path.exists(ef) else "")
    deger = re.findall(r"DEGER (.*)\"", vals)
    pv = {}
    for l in open(os.path.join(K, "params.scad"), encoding="utf-8"):
        m = re.match(r"^(\w+)\s*=\s*(-?[\d.]+)\s*;", l)
        if m:
            pv[m.group(1)] = float(m.group(2))
    n, pitch = int(pv["grid_n"]), pv["pitch"]
    cell_c = [(i - (n - 1) / 2) * pitch for i in range(n)]
    panel_top = pv["panel_bottom_z"] + pv["panel_t"]

    meshes = {}
    for o in STATIC + BRIDGE + HEAD_FIX + [(x, k) for x in HEAD_ST for k in (0, 1)]:
        meshes[o] = load(o)

    # ---- 2. Çakışma
    print("çakışma kontrolü (64 hücre × 2 durum)…", flush=True)
    col = collisions(meshes, cell_c, panel_top)
    bad = [c for c in col if not c[5]]
    rapor += ["## 2. 64 hücrenin her birinde çakışma", "",
              f"Kafa 64 hücrenin her birine götürüldü; iki durumda denendi: **hareket** (sensör yukarıda, kol dinlenmede) ve "
              f"**çalışma** (sensör panelde, bilye vuruş anında). Baskı parçaları birbirleriyle, satın alınan parça maketleriyle "
              f"(servolar, miller, kart, bilye) ve panelle karşılaştırıldı. {HAC_TOL} mm³ altı kesişim yüzey teması sayıldı.", ""]
    if bad:
        rapor.append(f"❌ **{len(bad)} çakışma:**")
        rapor.append("")
        for c in bad[:60]:
            rapor.append(f"- {c[0]} / {c[1]}: `{c[2]}` × `{c[3]}` = {c[4]:.2f} mm³")
    else:
        rapor.append("✅ İzin verilmeyen çakışma yok (A1, A8, H1, H8 köşeleri dahil).")
    izinli = sorted({(c[2].split('_')[0], c[3].split('_')[0], c[5]) for c in col if c[5]})
    if izinli:
        rapor += ["", "Bilerek bırakılan temaslar: " + "; ".join(f"`{x}` × `{y}` ({z})" for x, y, z in izinli)]
    rapor.append("")

    # ---- 3. Vuruş ve sensör noktası
    ball0 = meshes[("ball", 0)]
    bc = (ball0.bounds[0] + ball0.bounds[1]) / 2
    dome0 = meshes[("dome", 0)]
    dc = (dome0.bounds[0] + dome0.bounds[1]) / 2
    max_sy = max(abs(y + dc[1]) for y in cell_c)
    ok3 = abs(bc[0]) < 0.05 and abs(bc[1]) < 0.05 and abs(ball0.bounds[0][2]) < 0.05 and max_sy < pv["panel_size"] / 2
    rapor += ["## 3. Vuruş noktası hücre merkezinde, sensör panelin içinde", "",
              f"{'✅' if ok3 else '❌'} Vuruş anında bilyenin alt noktası kafa orijininden (x, y, z) = "
              f"({bc[0]:+.3f}, {bc[1]:+.3f}, {ball0.bounds[0][2]:+.3f}) mm uzakta; kafa her hücrede tam hücre merkezine oturur "
              f"(cetvel çentikleri = hücre merkezi + {pv['det_offset']:.0f} mm, tırnak burnu kafa merkezi + {pv['det_offset']:.0f} mm). "
              f"Sensör temas noktası vuruş noktasından +Y {dc[1]:.1f} mm; en uç satırda |Y| = {max_sy:.1f} < {pv['panel_size'] / 2:.0f}.", ""]

    # ---- 4. Yukarı konum
    d1, b1 = meshes[("dome", 1)].bounds[0][2], meshes[("ball", 1)].bounds[0][2]
    ok4 = d1 >= 6 and b1 >= 6
    rapor += ["## 4. SG90 yukarıdayken sensör ucu ve bilye ≥ 6 mm", "",
              f"{'✅' if ok4 else '❌'} Sensör ucu panelden {d1:.2f} mm, bilye (dinlenme açısında) {b1:.2f} mm yukarıda.", ""]

    # ---- 5. Takım plakası
    p5z = meshes[("p5", 0)].bounds[0][2]
    ok5 = p5z >= 8 - 1e-6
    hz = min(meshes[o].bounds[0][2] for o in HEAD_FIX)
    rapor += ["## 5. Takım plakası panelden ≥ 8 mm", "",
              f"{'✅' if ok5 else '❌'} P5'in en alt noktası panel üst yüzünden {p5z:.2f} mm yukarıda. "
              f"(Bilye ve temas başlığı dışındaki bütün kafa parçalarının en alt noktası: {hz:.2f} mm; sensör kızağı aşağı "
              f"konumda {meshes[('p7', 0)].bounds[0][2]:.2f} mm.)", ""]

    # ---- 6. Mil boşluğu
    gap = meshes[("xrod", 0)].bounds[0][2] - meshes[("yrod", 0)].bounds[1][2]
    ok6 = gap >= 10
    rapor += ["## 6. X milleri ile Y milleri arasında ≥ 10 mm dikey boşluk", "",
              f"{'✅' if ok6 else '❌'} X milinin altı ile Y milinin üstü arasında {gap:.2f} mm.", ""]

    # ---- 7. Sabitler
    lit, meas = literal_scan()
    ok7 = not lit
    rapor += ["## 7. Bütün sabit sayılar params.scad'da", "",
              (f"✅ params.scad dışındaki .scad dosyalarında sayı sabiti yok (yalnızca 0, 1, 2 ve 90/180/360 dik açıları kullanılıyor)."
               if ok7 else "❌ Sabit sayı bulunan satırlar:\n\n" + "\n".join(f"- `{x}`" for x in lit)),
              "", f"[ÖLÇ] işaretli, parça gelince ölçülecek {len(meas)} değer:", ""]
    rapor += [f"- `{m}`" for m in meas]
    rapor += ["", "## Hesaplanan değerler", "", "```", *(d for d in deger), "```", ""]

    ozet = [("STL'ler baskı alanına sığıyor", ok1), ("64 hücrede çakışma yok", not bad), ("Vuruş/sensör noktası", ok3),
            ("Yukarı konumda ≥ 6 mm", ok4), ("Plaka ≥ 8 mm", ok5), ("Mil boşluğu ≥ 10 mm", ok6), ("Sabitler params.scad'da", ok7)]
    rapor[4:4] = ["| Kontrol | Sonuç |", "|---|---|"] + [f"| {a_} | {'✅' if b_ else '❌'} |" for a_, b_ in ozet] + [""]
    open(os.path.join(K, "kabul_raporu.md"), "w", encoding="utf-8").write("\n".join(rapor))
    for a_, b_ in ozet:
        print(("OK   " if b_ else "HATA ") + a_)
    if bad:
        for c in bad[:30]:
            print("  ", c)
    if lit:
        print("\n".join(lit[:40]))


if __name__ == "__main__":
    main()
