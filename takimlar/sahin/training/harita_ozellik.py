"""Haritanin noktalarini + tanimlarini BIR KEZ, bilgisayarda (tam hassas, torch) cikarip dosyaya yazar.
Kart haritayi isletmez; bu dosyayi hazir yukler ve yalniz kamera karesini kendi hizlandiricisinda isler.

Cikti .npz: nokta (N,2) float32 harita pikseli (x,y); tanim (N,64) float16 birim vektor; puan (N,) float32;
gsd (m/px); boy (H,W). Kullanim: .venv/bin/python deney/harita_ozellik.py --yil 2021 --gsd 0.5
"""
import argparse, pathlib, sys, time
import cv2
import numpy as np
import torch

KOK = pathlib.Path(__file__).resolve().parent.parent
an = argparse.ArgumentParser()
an.add_argument("--yil", default="2021")
an.add_argument("--alan", default="x2595-2596_y1196-1197")
an.add_argument("--gsd", type=float, default=0.5)
an.add_argument("--top-k", type=int, default=400000)
an.add_argument("--cihaz", default="cuda")
a = an.parse_args()

sys.path.insert(0, str(KOK / "harici/accelerated_features"))
from modules.xfeat import XFeat  # noqa: E402

im = cv2.imread(str(KOK / f"veri/harita/swissimage_{a.yil}_{a.alan}_0.25m.jpg"))
if im is None:
    sys.exit("HATA: harita okunamadi")
oran = 0.25 / a.gsd
gri = cv2.cvtColor(cv2.resize(im, None, fx=oran, fy=oran, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
xf = XFeat(top_k=a.top_k); xf.dev = torch.device(a.cihaz); xf.net = xf.net.to(a.cihaz)
t0 = time.time()
with torch.no_grad():
    o = xf.detectAndCompute(torch.from_numpy(gri)[None, None].float(), top_k=a.top_k)[0]
kp, d, p = o["keypoints"].cpu().numpy(), o["descriptors"].cpu().numpy(), o["scores"].cpu().numpy()
cikti = KOK / f"veri/harita_ozellik/{a.yil}_g{a.gsd:g}.npz"
cikti.parent.mkdir(parents=True, exist_ok=True)
np.savez(cikti, nokta=kp.astype(np.float32), tanim=d.astype(np.float16), puan=p.astype(np.float32),
         gsd=np.float32(a.gsd), boy=np.array(gri.shape))
print(f"{len(kp)} nokta, {time.time() - t0:.1f} sn, {gri.shape[1]}x{gri.shape[0]} px -> {cikti} "
      f"({cikti.stat().st_size / 1e6:.1f} MB); float16'ya cevirmenin en buyuk hatasi "
      f"{np.abs(d - d.astype(np.float16).astype(np.float32)).max():.1e}")
