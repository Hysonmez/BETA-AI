"""Masa demosunun BILGISAYARDA provasi: basili kagidin (SWISSIMAGE 2024, 1:2500) ustunde elle gezdirilen kamerayi taklit eder.

Uretilen kareler (gercek kamera degil, TAKLIT):
  - kagit: 2024 haritasi, baski gibi soluk (doygunluk -%20, karsitlik -%10, hafif bulanik), 14 mm beyaz kenar
  - masa: kagidin disi ahsap renkli, puruzlu doku
  - kamera: yer izi ~350 m (+-%8 yavas degisir), yon +-12 derece yavas salinir, %2 kose oynatma (eli egik tutmak),
    lamba isigi egimi + kenar kararmasi, gurultu, bulaniklik, bazen hareket bulanikligi, JPEG
  - rota: basili alanin icinde sekiz cizen bir tur + DOGUYA kagidin disina cikip geri donus ("bilmiyorum" demeli)
Cikti: <cikti>/kareler/kare_NNNN.jpg + gercek.csv (ad, x_m, y_m, yon, yer_izi_m, kagitta_oran).
Kullanim: .venv/bin/python deney/demo_simule.py [--cikti veri/demo_sim] [--adim 30] [--tohum 5]
"""
import argparse, csv, json, math, pathlib
import cv2
import numpy as np

KOK = pathlib.Path(__file__).resolve().parent.parent
an = argparse.ArgumentParser()
an.add_argument("--cikti", default=str(KOK / "veri/demo_sim"))
an.add_argument("--adim", type=float, default=30.0, help="kareler arasi yol (arazi m) = hiz x kare arasi sure")
an.add_argument("--yer-izi", type=float, default=350.0)
an.add_argument("--tohum", type=int, default=5)
a = an.parse_args()

GSD = 0.25
W, H = 640, 480
bilgi = json.loads((KOK / "demo/demo_harita.json").read_text())
PX0, PY0, PGEN, PYUK = bilgi["x0_m"], bilgi["y0_m"], bilgi["gen_m"], bilgi["yuk_m"]
KENAR = 14 * bilgi["olcek"] / 1000        # 14 mm beyaz kenar = 35 m
DIS = 420.0                                # kagidin cevresinde masa
XA, YA = PX0 - KENAR - DIS, PY0 - KENAR - DIS
rng = np.random.default_rng(a.tohum)


def dunya():
    """Masa + kagit, 0,25 m/piksel. Koordinat: piksel (u, v) = ((x - XA)/GSD, (y - YA)/GSD)."""
    gen_px = int((PGEN + 2 * (KENAR + DIS)) / GSD)
    yuk_px = int((PYUK + 2 * (KENAR + DIS)) / GSD)
    # masa: ahsap rengi + iri ve ince puruz
    kaba = cv2.resize(rng.normal(0, 1, (yuk_px // 64, gen_px // 64, 1)).astype(np.float32), (gen_px, yuk_px))[..., None]
    ince = cv2.GaussianBlur(rng.normal(0, 1, (yuk_px, gen_px)).astype(np.float32), (0, 0), 3)[..., None]
    masa = np.array([60, 95, 135], np.float32) + 12 * kaba + 10 * ince
    d = masa
    # kagit (beyaz kenarli)
    ku, kv = int(DIS / GSD), int(DIS / GSD)
    kw, kh = int((PGEN + 2 * KENAR) / GSD), int((PYUK + 2 * KENAR) / GSD)
    d[kv:kv + kh, ku:ku + kw] = (235, 238, 240)
    harita = cv2.imread(str(KOK / f"veri/harita/swissimage_{bilgi['yil']}_x2595-2596_y1196-1197_0.25m.jpg"))
    parca = harita[int(PY0 / GSD):int((PY0 + PYUK) / GSD), int(PX0 / GSD):int((PX0 + PGEN) / GSD)].astype(np.float32)
    del harita
    # baski etkisi: soluk renk, dusuk karsitlik, hafif bulanik, kagit beyazi tavan
    gri = parca.mean(2, keepdims=True)
    parca = gri + 0.8 * (parca - gri)
    parca = 128 + 0.9 * (parca - 128) + 8
    parca = cv2.GaussianBlur(parca, (0, 0), 0.6)
    u0, v0 = int((PX0 - XA) / GSD), int((PY0 - YA) / GSD)
    d[v0:v0 + parca.shape[0], u0:u0 + parca.shape[1]] = np.clip(parca, 0, 240)
    return np.clip(d, 0, 255).astype(np.uint8)


def rota():
    """(x, y, yon, yer_izi) dizisi; adimlar arasi yol ~ --adim metre."""
    cx, cy = PX0 + PGEN / 2, PY0 + PYUK / 2
    yari_x = PGEN / 2 - a.yer_izi / 2 - 15
    yari_y = PYUK / 2 - a.yer_izi * 3 / 8 - 15
    ince = np.linspace(0, 1, 20000)
    yol = np.stack([cx + yari_x * np.sin(2 * np.pi * ince), cy + yari_y * np.sin(4 * np.pi * ince)], 1)
    # kagidin disina dogu kacisi ve donus (merkez x: dogu kenarina kadar + 1 yer izi)
    dogu = np.linspace(cx, PX0 + PGEN + KENAR + a.yer_izi * 0.7, 4000)
    kacis = np.concatenate([dogu, dogu[::-1]])
    yol = np.concatenate([yol, np.stack([kacis, np.full_like(kacis, cy)], 1)])
    uz = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(yol, axis=0), axis=1))])
    s = np.arange(0, uz[-1], a.adim)
    x, y = np.interp(s, uz, yol[:, 0]), np.interp(s, uz, yol[:, 1])
    t = s / uz[-1]
    yon = (12 * np.sin(2 * np.pi * 1.5 * t) + rng.normal(0, 1, len(t))) % 360
    iz = a.yer_izi * (1 + 0.08 * np.sin(2 * np.pi * 2 * t + 1.0))
    return x, y, yon, iz


def kare(d, x, y, yon, iz, lamba):
    w, h = iz / 2, iz * 3 / 8
    c, s = math.cos(math.radians(yon)), math.sin(math.radians(yon))
    R = np.array([[c, -s], [s, c]])
    zemin = (np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) @ R.T) + [x, y]
    zemin += rng.normal(0, 0.02 * iz, zemin.shape)
    src = ((zemin - [XA, YA]) / GSD).astype(np.float32)
    M = cv2.getPerspectiveTransform(src, np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    img = cv2.warpPerspective(d, M, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    # isik: lamba egimi + kenar kararmasi
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    egim = 1 + lamba[0] * ((xx - W / 2) / W * math.cos(lamba[1]) + (yy - H / 2) / H * math.sin(lamba[1]))
    kenar = 1 - 0.25 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / 2
    img *= (egim * kenar)[..., None]
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.6, 1.3))
    if rng.uniform() < 0.15:                               # elin titremesi: hareket bulanikligi
        L = int(rng.integers(5, 11))
        k = np.zeros((L, L), np.float32); k[L // 2] = 1 / L
        k = cv2.warpAffine(k, cv2.getRotationMatrix2D((L / 2 - 0.5, L / 2 - 0.5), rng.uniform(0, 180), 1), (L, L))
        img = cv2.filter2D(img, -1, k / max(k.sum(), 1e-6))
    img += rng.normal(0, 4, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    merkez = cv2.perspectiveTransform(np.float32([[[W / 2, H / 2]]]), np.linalg.inv(M))[0, 0] * GSD + [XA, YA]
    # kagitta oran: karenin haritali kismi (beyaz kenar ve masa haric)
    gy, gx = np.mgrid[0:H:40j, 0:W:40j]
    p = cv2.perspectiveTransform(np.stack([gx, gy], -1).reshape(-1, 1, 2).astype(np.float32), np.linalg.inv(M))[:, 0]
    p = p * GSD + [XA, YA]
    ic = (p[:, 0] >= PX0) & (p[:, 0] <= PX0 + PGEN) & (p[:, 1] >= PY0) & (p[:, 1] <= PY0 + PYUK)
    return img, merkez, ic.mean()


def main():
    cikti = pathlib.Path(a.cikti)
    (cikti / "kareler").mkdir(parents=True, exist_ok=True)
    d = dunya()
    x, y, yon, iz = rota()
    lamba = (0.25, rng.uniform(0, 2 * math.pi))
    with open(cikti / "gercek.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["ad", "x_m", "y_m", "yon_derece", "yer_izi_m", "kagitta_oran"])
        for i in range(len(x)):
            img, m, oran = kare(d, x[i], y[i], yon[i], iz[i], lamba)
            ad = f"kare_{i:04d}.jpg"
            cv2.imwrite(str(cikti / "kareler" / ad), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            wr.writerow([ad, f"{m[0]:.2f}", f"{m[1]:.2f}", f"{yon[i]:.2f}", f"{iz[i]:.1f}", f"{oran:.2f}"])
    (cikti / "ayar.json").write_text(json.dumps(vars(a), indent=1))
    print(f"YAZILDI {cikti}: {len(x)} kare")


if __name__ == "__main__":
    main()
