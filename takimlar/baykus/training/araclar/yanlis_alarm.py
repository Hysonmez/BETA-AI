"""Drone'suz videolarda (kuş, gökyüzü, ağaç) modellerin yanlış alarmlarını sayar.

Videolarda drone olmadığı varsayılır: her tespit yanlış alarmdır. Her N karede bir kare alınır, her model
için güven eşiğinin üstünde tespiti olan kare oranı ve dakikadaki yanlış alarm sayısı yazılır. En yüksek
güvenli tespitlerin kutulu örnekleri <çıktı>/<model>/ altına kaydedilir (gözle bakmak için).

Kullanım:
  .venv/bin/python araclar/yanlis_alarm.py veri/kendi/kuslar --model hepsi_v1 --model dut_halmstad_v1 \
      --adim 5 --esik 0.3 --cikti egitim/cikti/yanlis_alarm
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2  # noqa: E402
import torch  # noqa: E402

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "egitim"))
from model import model_agirliktan, yolox_lite, yolox_nano_lite  # noqa: E402

from yolox.data import ValTransform  # noqa: E402
from yolox.utils import postprocess  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("klasor", type=Path)
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--adim", type=int, default=5)
    ap.add_argument("--esik", type=float, default=0.3)
    ap.add_argument("--boyut", type=int, default=640)
    ap.add_argument("--cikti", type=Path, default=KOK / "egitim" / "cikti" / "yanlis_alarm")
    ap.add_argument("--cihaz", default="cpu", help="eğitim GPU'yu kullanırken cpu (varsayılan)")
    a = ap.parse_args()

    cihaz = torch.device(a.cihaz)
    tf = ValTransform(legacy=False)
    modeller = {}
    for ad in a.model:
        m = model_agirliktan(torch.load(KOK / "egitim" / "cikti" / ad / "en_iyi.pth", map_location="cpu",
                                     weights_only=False)["model"])
        modeller[ad] = m.to(cihaz).eval()

    videolar = sorted(p for p in a.klasor.iterdir() if p.suffix.lower() in (".mp4", ".mov"))
    rapor = {}
    for ad in modeller:
        rapor[ad] = {"kare": 0, "alarmli_kare": 0, "tespit": 0, "sure_sn": 0.0, "video": {}, "ornek": []}
    for v in videolar:
        cap = cv2.VideoCapture(str(v))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        i = 0
        vs = {ad: {"kare": 0, "alarmli_kare": 0, "tespit": 0} for ad in modeller}
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if i % a.adim == 0:
                x, _ = tf(img, None, (a.boyut, a.boyut))
                t = torch.from_numpy(x)[None].float().to(cihaz)
                r = min(a.boyut / img.shape[0], a.boyut / img.shape[1])
                for ad, m in modeller.items():
                    out = postprocess(m(t).cpu(), 1, a.esik, 0.65)[0]
                    vs[ad]["kare"] += 1
                    if out is None or len(out) == 0:
                        continue
                    kutular = [(float(o[4] * o[5]), [float(c) / r for c in o[:4]]) for o in out.numpy()]
                    kutular = [k for k in kutular if k[0] >= a.esik]
                    if not kutular:
                        continue
                    vs[ad]["alarmli_kare"] += 1
                    vs[ad]["tespit"] += len(kutular)
                    en = max(kutular)
                    o = rapor[ad]["ornek"]
                    if len(o) < 12 or en[0] > o[-1][0]:
                        o.append((en[0], v.name, i, en[1], img.copy()))
                        o.sort(key=lambda z: -z[0])
                        del o[12:]
            i += 1
        cap.release()
        sure = i / fps
        for ad in modeller:
            for k in ("kare", "alarmli_kare", "tespit"):
                rapor[ad][k] += vs[ad][k]
            rapor[ad]["sure_sn"] += sure
            rapor[ad]["video"][v.name] = {**vs[ad], "sure_sn": round(sure, 1)}

    a.cikti.mkdir(parents=True, exist_ok=True)
    ozet = {}
    for ad, r in rapor.items():
        d = a.cikti / ad
        d.mkdir(exist_ok=True)
        orn = sorted((o for o in r["ornek"] if o[4] is not None), key=lambda o: -o[0])[:12]
        for s, vad, kare, (x1, y1, x2, y2), img in orn:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 3)
            cv2.putText(img, f"{s:.2f}", (int(x1), max(30, int(y1) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            cv2.imwrite(str(d / f"{s:.2f}_{Path(vad).stem}_{kare:05d}.jpg"), img)
        dk = r["sure_sn"] / 60 * (r["kare"] and 1)
        ozet[ad] = {"kare": r["kare"], "alarmli_kare": r["alarmli_kare"],
                    "alarmli_kare_orani": round(r["alarmli_kare"] / max(1, r["kare"]), 4),
                    "tespit": r["tespit"], "dakikada_alarmli_kare": round(r["alarmli_kare"] / max(dk, 1e-9), 1),
                    "video": r["video"]}
        print(f"{ad:20s} kare {r['kare']:5d}  alarmlı kare {r['alarmli_kare']:4d} "
              f"(%{100 * ozet[ad]['alarmli_kare_orani']:.1f})  tespit {r['tespit']}", flush=True)
    (a.cikti / f"ozet_esik{a.esik}_adim{a.adim}.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
