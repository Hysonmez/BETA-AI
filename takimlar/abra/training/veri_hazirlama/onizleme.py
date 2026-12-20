"""Rastgele örneklerden görüntü | maske bindirmesi | derinlik önizleme kolajı yapar."""
import json, os, random, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from siniflar import RENKLER, SINIFLAR
CIKTI, OUT, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
kaynak = sys.argv[4] if len(sys.argv) > 4 else None
pal = np.zeros((256, 3), np.uint8); pal[:len(RENKLER)] = RENKLER
K = [json.loads(l) for f in os.listdir(f"{CIKTI}/meta") if f.startswith("kayitlar_") for l in open(f"{CIKTI}/meta/{f}")]
if kaynak: K = [k for k in K if k["kaynak"] == kaynak]
random.seed(int(os.environ.get("TOHUM", 0))); K = random.sample(K, min(N, len(K)))
satirlar = []
for k in K:
    img = cv2.imread(f"{CIKTI}/images/{k['bolum']}/{k['ad']}.jpg")
    m = cv2.imread(f"{CIKTI}/masks/{k['bolum']}/{k['ad']}.png", 0)
    renk = cv2.cvtColor(pal[m], cv2.COLOR_RGB2BGR)
    bind = cv2.addWeighted(img, 0.45, renk, 0.55, 0)
    if k["derinlik_var"]:
        d = cv2.imread(f"{CIKTI}/depth/{k['bolum']}/{k['ad']}.png", -1).astype(np.float32) / 256
        dv = cv2.applyColorMap(np.uint8(np.clip(d / 20, 0, 1) * 255), cv2.COLORMAP_TURBO); dv[d == 0] = 0
    else:
        dv = np.zeros_like(img)
    row = np.hstack([img, bind, dv])
    row = cv2.resize(row, (1440, int(row.shape[0] * 1440 / row.shape[1])))
    cv2.putText(row, k["ad"][:60], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    satirlar.append(row)
lej = np.zeros((40, 1440, 3), np.uint8)
for i, (ad, c) in enumerate(zip(SINIFLAR, RENKLER)):
    x = i * (1440 // len(SINIFLAR)); cv2.rectangle(lej, (x + 4, 8), (x + 28, 32), c[::-1], -1)
    cv2.putText(lej, f"{i} {ad[:14]}", (x + 32, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
cv2.imwrite(OUT, np.vstack([lej] + satirlar), [cv2.IMWRITE_JPEG_QUALITY, 85])
print(OUT)
