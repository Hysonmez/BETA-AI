"""Halmstad YOLO setlerinde (test-seti / dogrulama-seti) etiketleri düzeltir: mcos_decoder bir kare kaymış okuyordu.
Görüntüler ve kare numaraları (dosya adındaki kNNNN) AYNI kalır; yalnız dron kutusu o karenin doğru satırından yazılır
(Aracı B'nin scipy okuyucusu etiket_oku, b/halmstad-etiket). Kullanım: etiket_duzelt.py <Video_V> <set_klasörü>..."""
import sys, re
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent)); from halmstad_hazirla_bugra import etiket_oku, kutu
V = Path(sys.argv[1]); onbellek = {}
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); k = ix * iy
    return k / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - k + 1e-9)
for d in map(Path, sys.argv[2:]):
    ious, bos, deg, cok = [], 0, 0, 0
    for g in sorted((d / "goruntuler").iterdir()):
        m = re.match(r"v_drone_(\d+)_k(\d+)", g.stem)
        if not m: continue
        ad, k = f"V_DRONE_{m.group(1)}", int(m.group(2)); e = onbellek.setdefault(ad, etiket_oku(V / f"{ad}_LABELS.mat"))
        W, H = Image.open(g).size; et = d / "etiketler" / (g.stem + ".txt"); eski = et.read_text().split()
        if k >= len(e) or e[k] is None: bos += 1; et.write_text(""); continue
        kutular = []
        for satir in e[k]:  # bazı karelerde birden çok dron var (ör. DRONE 108: Phantom + F450)
            x, y, w, h = kutu(satir, W, H); kutular.append([(x + w / 2) / W, (y + h / 2) / H, w / W, h / H])
        yeni = kutular[0]
        if eski:
            cx, cy, ww, hh = map(float, eski[1:5]); A = (cx-ww/2, cy-hh/2, cx+ww/2, cy+hh/2); B = (yeni[0]-yeni[2]/2, yeni[1]-yeni[3]/2, yeni[0]+yeni[2]/2, yeni[1]+yeni[3]/2)
            ious.append(iou(A, B))
        et.write_text("".join("0 " + " ".join(f"{v:.6f}" for v in kk) + "\n" for kk in kutular)); deg += 1; cok += len(kutular) > 1
    a = np.array(ious); print(f"{d.name}: {deg} dron karesi yazıldı ({cok} karede birden çok dron), {bos} kare artık etiketsiz | eski↔yeni IoU ort {a.mean():.3f} medyan {np.median(a):.3f}, <0,5: {(a<0.5).mean()*100:.1f}%, =1: {(a>0.999).mean()*100:.1f}%")
