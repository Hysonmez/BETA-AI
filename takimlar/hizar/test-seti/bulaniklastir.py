"""Test setindeki kalan kisisel veri bolgelerini bulaniklastirir.
Kullanim (test-seti klasorunden):  python3 bulaniklastir.py
- klip1/klip2: reklam panosundaki kisi yuzu (pano tamamen bulanik)
- klip2: otobus on plakasi (okunabilir kalmisti)
Bolgeler bulaniklastir_alanlar.json dosyasinda: {dosya: [[x,y,genislik,yukseklik],...]}"""
import json, sys
from pathlib import Path
import cv2
kok = Path(__file__).resolve().parent
alan = json.loads((kok / "bulaniklastir_alanlar.json").read_text())
for ad, kutular in sorted(alan.items()):
    yol = kok / "goruntuler" / ad
    im = cv2.imread(str(yol))
    if im is None:
        sys.exit(f"HATA: {yol} okunamadi")
    for x, y, w, h in kutular:
        k = max(15, (min(w, h) // 3) | 1)
        im[y:y+h, x:x+w] = cv2.GaussianBlur(im[y:y+h, x:x+w], (k, k), 0)
    cv2.imwrite(str(yol), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
print(f"TAMAM: {len(alan)} kare islendi")
