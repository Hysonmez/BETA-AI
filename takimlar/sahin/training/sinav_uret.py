"""Sinav karelerini (yapay kamera goruntuleri) DOSYAYA yazar: ornekler/*.jpg + etiketler.csv + meta.json.

Kareler konum_olcum.py'nin hafizada urettigi karelerle BIREBIR aynidir (ayni tohum, ayni rastgele sayi sirasi;
dosyanin sonunda karsilastirilarak kanitlanir). Boylece eski sinav sonuclari yeni (numpy/8 bit) hatla kiyaslanabilir.

etiketler.csv sutunlari (metre, haritanin sol-ust kosesinden; x dogu, y guney):
  dosya_adi, x_m, y_m                      -> GERCEK kare merkezi (cevap anahtari)
  yon_tahmin_derece, yer_izi_tahmin_m      -> pusula (IMU) ve barometreden gelecek GURULTULU tahminler
  onceki_x_m, onceki_y_m                   -> onceki konum tahmini (+-75 m hatali), arama penceresinin merkezi
Kullanim: .venv/bin/python deney/sinav_uret.py --kamera 2018 --yer-izi 300 500 --n 150
"""
import argparse, csv, json, math, pathlib, sys
import cv2
import numpy as np

KOK = pathlib.Path(__file__).resolve().parent.parent
an = argparse.ArgumentParser()
an.add_argument("--harita", default="2021")
an.add_argument("--kamera", default="2018")
an.add_argument("--yer-izi", type=float, nargs=2, default=[300, 500])
an.add_argument("--n", type=int, default=150)
an.add_argument("--tohum", type=int, default=1)
an.add_argument("--sapma", type=float, default=75.0)
an.add_argument("--yon-hata", type=float, default=10.0)
an.add_argument("--olcek-hata", type=float, default=0.10)
an.add_argument("--cikti", default=None)
a = an.parse_args()

# konum_olcum.py'nin kendi fonksiyonlari (argumanlari import aninda okudugu icin sys.argv ayarlanir)
sys.argv = ["konum_olcum.py", "--harita", a.harita, "--kamera", a.kamera, "--n", str(a.n), "--tohum", str(a.tohum),
            "--yer-izi", str(a.yer_izi[0]), str(a.yer_izi[1])]
sys.path.insert(0, str(KOK / "deney"))
import konum_olcum as K  # noqa: E402

IMG_W, IMG_H, GSD = K.IMG_W, K.IMG_H, K.KAYNAK_GSD


def sorgu_uret_bayt(kaynak, rng):
    """K.sorgu_uret ile ayni adimlar ve ayni rastgele sayi sirasi; ek olarak JPEG baytlarini da dondurur."""
    H_m, W_m = kaynak.shape[0] * GSD, kaynak.shape[1] * GSD
    yer_izi = rng.uniform(*a.yer_izi)
    yaw = rng.uniform(0, 360)
    kenar = 0.75 * a.yer_izi[1]
    cx, cy = rng.uniform(kenar, W_m - kenar), rng.uniform(kenar, H_m - kenar)
    w, h = yer_izi / 2, yer_izi * 3 / 8
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    R = np.array([[c, -s], [s, c]])
    zemin = (np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) @ R.T) + [cx, cy]
    zemin += rng.normal(0, 0.02 * yer_izi, zemin.shape)
    src = (zemin / GSD).astype(np.float32)
    dst = np.float32([[0, 0], [IMG_W, 0], [IMG_W, IMG_H], [0, IMG_H]])
    M = cv2.getPerspectiveTransform(src, dst)
    img = cv2.warpPerspective(kaynak, M, (IMG_W, IMG_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    img = np.clip(img.astype(np.float32) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    merkez = cv2.perspectiveTransform(np.float32([[[IMG_W / 2, IMG_H / 2]]]), np.linalg.inv(M))[0, 0] * GSD
    return buf, dict(yaw=yaw, yer_izi=yer_izi, merkez_m=merkez.tolist())


def main():
    cikti = pathlib.Path(a.cikti or KOK / f"veri/sinav/{a.harita}_{a.kamera}_iz{a.yer_izi[0]:g}-{a.yer_izi[1]:g}_n{a.n}")
    (cikti / "ornekler").mkdir(parents=True, exist_ok=True)
    kaynak = cv2.GaussianBlur(K.oku(a.kamera), (0, 0), 0.8)
    rng = np.random.default_rng(a.tohum)
    rng_kontrol = np.random.default_rng(a.tohum)
    satirlar, meta = [], []
    for i in range(a.n):
        buf, g = sorgu_uret_bayt(kaynak, rng)
        yaw_t = g["yaw"] + rng.uniform(-a.yon_hata, a.yon_hata)
        iz_t = g["yer_izi"] * (1 + rng.uniform(-a.olcek_hata, a.olcek_hata))
        aci = rng.uniform(0, 2 * math.pi); r = a.sapma * math.sqrt(rng.uniform())
        onceki = [g["merkez_m"][0] + r * math.cos(aci), g["merkez_m"][1] + r * math.sin(aci)]
        ad = f"kare_{i:04d}.jpg"
        (cikti / "ornekler" / ad).write_bytes(buf.tobytes())
        satirlar.append([ad, f"{g['merkez_m'][0]:.3f}", f"{g['merkez_m'][1]:.3f}", f"{yaw_t:.3f}", f"{iz_t:.3f}",
                         f"{onceki[0]:.3f}", f"{onceki[1]:.3f}"])
        meta.append(dict(dosya_adi=ad, gercek_yon=g["yaw"], gercek_yer_izi=g["yer_izi"]))
        # KANIT: konum_olcum.py'nin kendi ureticisi ayni kareyi veriyor mu (ilk 5 kare)
        if i < 5:
            img_k, g_k = K.sorgu_uret(kaynak, rng_kontrol)
            for _ in range(4):
                rng_kontrol.uniform()
            ayni = np.array_equal(cv2.imdecode(buf, cv2.IMREAD_COLOR), img_k) and np.allclose(g_k["merkez_m"], g["merkez_m"])
            print(f"kare {i}: konum_olcum.py ile birebir ayni mi -> {ayni}")
            if not ayni:
                sys.exit("HATA: kareler eski sinavla ayni degil")
    with open(cikti / "etiketler.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dosya_adi", "x_m", "y_m", "yon_tahmin_derece", "yer_izi_tahmin_m", "onceki_x_m", "onceki_y_m"])
        w.writerows(satirlar)
    (cikti / "meta.json").write_text(json.dumps(dict(ayar=vars(a), kareler=meta), indent=1))
    boyut = sum(p.stat().st_size for p in (cikti / "ornekler").iterdir()) / 1e6
    print(f"YAZILDI {cikti}: {a.n} kare, {boyut:.1f} MB")


if __name__ == "__main__":
    main()
