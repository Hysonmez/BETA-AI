"""AOT test parçalarında (veri/aot/test, drone yok) nesne üstü yanlış alarm oranı: kuş / uçak / helikopter.

Kullanım: python araclar/aot_yanlis_alarm.py <model_adı> [<model_adı> ...]
Bir parçada, gerçek nesnenin (12 px pay ile) üstüne düşen bir tespit varsa o parça "alarm" sayılır.
"""
import collections
import csv
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "araclar"))
modeller, sys.argv = sys.argv[1:], [sys.argv[0]]

import cv2  # noqa: E402
import torch  # noqa: E402
from ekran_dene import model_yukle  # noqa: E402
from yolox.data import ValTransform  # noqa: E402
from yolox.utils import postprocess  # noqa: E402

TEST = KOK / "veri" / "aot" / "test"
satirlar = list(csv.DictReader(open(TEST / "parcalar.csv")))
kutu = collections.defaultdict(list)
for r in satirlar:
    kutu[r["dosya"]].append((r["sinif"], *[float(r[k]) for k in ("x1", "y1", "x2", "y2")]))
tf = ValTransform(legacy=False)


def ust(a, b, pay=12):
    return not (a[2] < b[0] - pay or a[0] > b[2] + pay or a[3] < b[1] - pay or a[1] > b[3] + pay)


for ad in modeller:
    m = model_yukle(ad, torch.device("cpu"))
    say, topl = collections.Counter(), collections.Counter()
    with torch.no_grad():
        for dosya, ks in kutu.items():
            im = cv2.imread(str(TEST / "goruntuler" / dosya))
            x, _ = tf(im, None, (640, 640))
            out = postprocess(m(torch.from_numpy(x)[None].float()), 1, 0.3, 0.65)[0]
            det = [] if out is None else [(float(o[4] * o[5]), o[:4].tolist()) for o in out.numpy()]
            ana = ks[0][0]
            topl[ana] += 1
            for esik in (0.3, 0.5):
                if any(ust(b, k[1:]) for s, b in det if s >= esik for k in ks):
                    say[(ana, esik)] += 1
    print(f"{ad:26s}", "  ".join(f"{s}: %{100 * say[(s, 0.3)] / max(topl[s], 1):.0f} / %{100 * say[(s, 0.5)] / max(topl[s], 1):.0f}"
                                  for s in ["Bird", "Airplane", "Helicopter"]), "(eşik 0,3 / 0,5)", flush=True)
