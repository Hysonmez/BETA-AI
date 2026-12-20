"""iz_kaydet.py çıktısını hat haritasıyla birlikte çizer (PNG): hat, direkler, aracın izi, asılı kalınan yerler.

  python3 sitl/iz_ciz.py --iz iz.csv --hat sitl/hat.txt --cikti docs/hat_takibi_iz.png
"""
import argparse
import csv
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from hat_takip import HatHaritasi, enlem_boylamdan_ne, hat_dosyasi_oku  # noqa: E402

GUIDED = 15  # ArduPlane GUIDED özel modu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iz", default="iz.csv")
    ap.add_argument("--hat", default=str(Path(__file__).resolve().parent / "hat.txt"))
    ap.add_argument("--cikti", default="hat_takibi_iz.png")
    a = ap.parse_args()

    harita = HatHaritasi(hat_dosyasi_oku(a.hat))
    satirlar = [r for r in csv.DictReader(open(a.iz, encoding="utf-8")) if r["ev_enlem"] not in ("None", "")]
    ev = (float(satirlar[0]["ev_enlem"]), float(satirlar[0]["ev_boylam"]))
    iz = [(enlem_boylamdan_ne(*ev, float(r["enlem"]), float(r["boylam"])), int(r["mod"]), float(r["hiz_mps"]))
          for r in satirlar]

    tum = [p for p, _, _ in iz] + harita.direkler + [(0.0, 0.0)]
    kmin, kmax = min(p[0] for p in tum) - 30, max(p[0] for p in tum) + 30
    dmin, dmax = min(p[1] for p in tum) - 30, max(p[1] for p in tum) + 30
    W = 900
    olcek = W / (dmax - dmin)
    H = int((kmax - kmin) * olcek)

    def px(k, d):  # kuzey yukarı, doğu sağa
        return (d - dmin) * olcek, (kmax - k) * olcek

    img = Image.new("RGB", (W, H + 60), (250, 250, 247))
    g = ImageDraw.Draw(img)
    try:
        yazi = ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        yazi = ImageFont.load_default()
    g.line([px(*p) for p in harita.direkler], fill=(40, 40, 40), width=3)
    for i, p in enumerate(harita.direkler):
        x, y = px(*p)
        g.rectangle([x - 5, y - 5, x + 5, y + 5], fill=(40, 40, 40))
        g.text((x - 32, y - 8), str(i + 1), fill=(40, 40, 40), font=yazi)
    yol = [px(*p) for p, m, _ in iz if m == GUIDED]
    if len(yol) > 1:
        g.line(yol, fill=(220, 80, 30), width=3)
    for p, m, v in iz:
        if m == GUIDED and v < 0.5:
            x, y = px(*p)
            g.ellipse([x - 4, y - 4, x + 4, y + 4], outline=(30, 120, 200), width=2)
    ex, ey = px(0.0, 0.0)
    g.ellipse([ex - 6, ey - 6, ex + 6, ey + 6], outline=(0, 150, 0), width=3)
    g.text((ex + 10, ey - 8), "ev", fill=(0, 150, 0), font=yazi)
    g.text((10, H + 8), "siyah: hat ve direkler   turuncu: GUIDED'da yapay zekanin yonettigi iz   "
                        "mavi: asili kalinan noktalar", fill=(40, 40, 40), font=yazi)
    g.text((10, H + 32), f"olcek: {W / olcek:.0f} m genislik", fill=(90, 90, 90), font=yazi)
    img.save(a.cikti)
    print(f"çizildi: {a.cikti} ({len(iz)} nokta)")


if __name__ == "__main__":
    main()
