#!/usr/bin/env python3
"""docs/duzenek.png bağlantı şemasını çizer (Pillow + DejaVu Sans).

  python docs/duzenek_ciz.py
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
KALIN = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
W, H = 1800, 780
METIN, IKINCIL, CIZGI = (32, 33, 36), (95, 99, 104), (120, 124, 130)
ZEMIN, KUTU, VURGU, VURGU_ZEMIN = (255, 255, 255), (246, 247, 249), (26, 92, 170), (232, 241, 252)


def f(boyut, kalin=False):
    return ImageFont.truetype(KALIN if kalin else FONT, boyut)


def kutu(d, x1, y1, x2, y2, baslik, satirlar=(), dolgu=KUTU, kenar=CIZGI, baslik_renk=METIN, kalinlik=2):
    d.rounded_rectangle((x1, y1, x2, y2), radius=14, fill=dolgu, outline=kenar, width=kalinlik)
    d.text((x1 + 20, y1 + 16), baslik, font=f(24, True), fill=baslik_renk)
    for i, s in enumerate(satirlar):
        d.text((x1 + 20, y1 + 54 + i * 28), s, font=f(19), fill=IKINCIL)


def ok(d, x1, y1, x2, y2, etiket=None, ust=True):
    d.line((x1, y1, x2, y2), fill=CIZGI, width=3)
    import math

    a = math.atan2(y2 - y1, x2 - x1)
    for s in (2.6, -2.6):
        d.line((x2, y2, x2 + 16 * math.cos(a + s), y2 + 16 * math.sin(a + s)), fill=CIZGI, width=3)
    if etiket:
        tw = d.textlength(etiket, font=f(18))
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        d.text((mx - tw / 2, my - 30 if ust else my + 8), etiket, font=f(18), fill=IKINCIL)


def main():
    img = Image.new("RGB", (W, H), ZEMIN)
    d = ImageDraw.Draw(img)
    d.text((40, 28), "VİRA Edge: bağlantı şeması (uzaktan erişim düzeneği)", font=f(30, True), fill=METIN)

    kutu(d, 40, 130, 360, 270, "Telefon kamerası", ["MJPEG yayını (Wi-Fi)", "ya da USB kamera / video"])
    kutu(d, 40, 420, 360, 640, "Dizüstü bilgisayar", ["SSH tünelleri", "Tarayıcı: canlı izleme", "ve araç tipi sayaçları"])
    ok(d, 200, 270, 200, 420)
    d.text((215, 330), "MJPEG", font=f(18), fill=IKINCIL)

    # O1 kartı
    d.rounded_rectangle((720, 110, 1760, 700), radius=18, fill=ZEMIN, outline=METIN, width=3)
    d.text((750, 128), "T3-GEM-O1  ·  TI AM67A  ·  çevrimdışı çıkarım", font=f(26, True), fill=METIN)
    kutu(d, 760, 190, 1720, 290, "Cortex-A53 (CPU): kare alma ve ön işleme",
         ["en son kare (gecikme birikmez) · letterbox 640×640 · RGB, 0–1 ölçek"])
    kutu(d, 760, 330, 1720, 440, "C7x/MMA hızlandırıcı: YOLO26m araç tipi modeli (TIDL, INT8)",
         ["386/386 düğüm tek alt çizgede · çıkış: 3 ölçekte kutu (DFL) ve sınıf haritaları"],
         dolgu=VURGU_ZEMIN, kenar=VURGU, baslik_renk=VURGU, kalinlik=3)
    kutu(d, 760, 480, 1720, 660, "Cortex-A53 (CPU): son işleme ve uygulama",
         ["DFL çözme + NMS · IoU izleyici (her araç bir kez sayılır)",
          "7 sınıf için sayım · olaylar.jsonl",
          ":8080 MJPEG izleme akışı · /durum (JSON)"])
    ok(d, 1240, 290, 1240, 330)
    ok(d, 1240, 440, 1240, 480)

    ok(d, 360, 470, 715, 470, "ssh -R 9000: kamera akışı")
    ok(d, 715, 590, 360, 590, "ssh -L 8080: izleme ve sayımlar")

    d.text((40, 735), "Sınıflar: hatchback · kamyon · minibüs · panelvan · pikap · sedan · SUV",
           font=f(19), fill=IKINCIL)
    hedef = Path(__file__).resolve().parent / "duzenek.png"
    img.save(hedef, optimize=True)
    print(hedef)


if __name__ == "__main__":
    main()
