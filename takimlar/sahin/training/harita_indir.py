"""SWISSIMAGE 10 cm karolarini indirir, istenen cozunurluge kucultur, birlestirir, ham dosyayi siler.

Kullanim:
  python deney/harita_indir.py --yil 2021 --x 2595 2596 --y 1196 1197 --m-piksel 0.25 --cikti veri/harita

Cikti: <cikti>/swissimage_<yil>_x<xmin>-<xmax>_y<ymin>-<ymax>_<m>m.jpg  + ayni adla .json (konum bilgisi)
Koordinat: LV95 (EPSG:2056). Karo adi x-y = sol-alt kosenin km degeri; y kuzeye artar.
Lisans: swisstopo acik veri, "© swisstopo" yazmak zorunlu.
"""
import argparse, json, os, pathlib, time, urllib.request

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np

AN = argparse.ArgumentParser()
AN.add_argument("--yil", required=True)
AN.add_argument("--x", type=int, nargs=2, required=True, help="km, ilk ve son karo")
AN.add_argument("--y", type=int, nargs=2, required=True)
AN.add_argument("--m-piksel", type=float, default=0.25)
AN.add_argument("--cikti", default="veri/harita")
A = AN.parse_args()

KAYNAK = "https://data.geo.admin.ch/ch.swisstopo.swissimage-dop10"
UA = {"User-Agent": "Mozilla/5.0 (research-client)"}
cikti = pathlib.Path(A.cikti); cikti.mkdir(parents=True, exist_ok=True)
gecici = cikti / "_ham"; gecici.mkdir(exist_ok=True)

kenar = round(1000 / A.m_piksel)  # bir karonun kucultulmus kenari (piksel)
xs = list(range(A.x[0], A.x[1] + 1)); ys = list(range(A.y[0], A.y[1] + 1))
mozaik = np.zeros((kenar * len(ys), kenar * len(xs), 3), np.uint8)

for x in xs:
    for y in ys:
        ad = f"swissimage-dop10_{A.yil}_{x}-{y}_0.1_2056.tif"
        yol = gecici / ad
        t0 = time.time()
        istek = urllib.request.Request(f"{KAYNAK}/swissimage-dop10_{A.yil}_{x}-{y}/{ad}", headers=UA)
        with urllib.request.urlopen(istek, timeout=120) as r, open(yol, "wb") as f:
            while True:
                parca = r.read(1 << 20)
                if not parca:
                    break
                f.write(parca)
        boyut = yol.stat().st_size / 1e6
        img = cv2.imread(str(yol), cv2.IMREAD_COLOR)
        if img is None:
            raise SystemExit(f"HATA: okunamadi {ad}")
        if img.shape[:2] != (10000, 10000):
            print(f"UYARI: {ad} beklenmeyen boyut {img.shape}")
        kucuk = cv2.resize(img, (kenar, kenar), interpolation=cv2.INTER_AREA)
        # y kuzeye artar, resimde satir asagi artar -> en kuzeydeki karo en ustte
        j = (ys[-1] - y); i = (x - xs[0])
        mozaik[j*kenar:(j+1)*kenar, i*kenar:(i+1)*kenar] = kucuk
        yol.unlink()
        print(f"{ad}: {boyut:.0f} MB, {time.time()-t0:.1f} sn, kucultuldu {kenar}px, ham silindi", flush=True)

ad = f"swissimage_{A.yil}_x{xs[0]}-{xs[-1]}_y{ys[0]}-{ys[-1]}_{A.m_piksel:g}m"
cv2.imwrite(str(cikti / f"{ad}.jpg"), mozaik, [cv2.IMWRITE_JPEG_QUALITY, 92])
bilgi = {
    "yil": A.yil, "m_piksel": A.m_piksel,
    "sol_ust_lv95": [xs[0] * 1000.0, (ys[-1] + 1) * 1000.0],  # piksel (0,0)'in sol-ust kosesi
    "genislik_px": mozaik.shape[1], "yukseklik_px": mozaik.shape[0],
    "kaynak": "SWISSIMAGE 10 cm, swisstopo (acik veri)", "atif": "© swisstopo",
}
(cikti / f"{ad}.json").write_text(json.dumps(bilgi, indent=1, ensure_ascii=False))
gecici.rmdir()
print("YAZILDI", cikti / f"{ad}.jpg", f"{(cikti / f'{ad}.jpg').stat().st_size/1e6:.1f} MB")
