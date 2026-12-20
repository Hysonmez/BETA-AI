import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plakaoku.dataset import loadSamples, pixelBoxes
from plakaoku.metrics import evaluate, precisionRecallF1
from plakaoku.pipeline import PlateRead


def perImage(samples, predictions):
    rows = []
    for sample, plates in zip(samples, predictions):
        report, _ = evaluate([sample], [plates])
        rows.append((report["dogru_okunan_plaka"], report["yanlis_bildirilen_plaka"], report["plaka_sayisi"]))
    return np.array(rows, dtype=np.float64)


def bootstrapF1(rows, rounds=10000, seed=0):
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(rows), size=(rounds, len(rows)))
    tp, fp, total = (rows[picks, k].sum(1) for k in range(3))
    f1 = np.where(total + tp + fp > 0, 2 * tp / np.maximum(total + tp + fp, 1), 0.0)
    return f1


def main(argv=None):
    parser = argparse.ArgumentParser(description="degerlendir.py'nin tahminler.json'ından uçtan uca F1 için görüntü düzeyinde bootstrap güven aralığı hesaplar")
    parser.add_argument("tahminler", help="degerlendir.py çıktısındaki tahminler.json")
    parser.add_argument("--test-seti", default=str(Path(__file__).resolve().parents[1] / "test-seti"))
    parser.add_argument("--tur", type=int, default=10000, help="yeniden örnekleme sayısı")
    parser.add_argument("--tohum", type=int, default=0)
    args = parser.parse_args(argv)
    samples = loadSamples(args.test_seti)
    byName = {item["goruntu"]: item["plakalar"] for item in json.loads(Path(args.tahminler).read_text(encoding="utf-8"))}
    predictions = []
    for sample in samples:
        height, width = cv2.imread(str(sample["path"])).shape[:2]
        sample["boxes"] = pixelBoxes(sample["norm"], width, height)
        predictions.append([PlateRead(p["kutu"], p["tespit_guveni"], p["ham_okuma"], p["plaka"], p["okuma_guveni"], p["okundu"]) for p in byName[sample["name"]]])
    rows = perImage(samples, predictions)
    tp, fp, total = rows.sum(0)
    _, _, f1 = precisionRecallF1(int(tp), int(fp), int(total - tp))
    spread = bootstrapF1(rows, args.tur, args.tohum)
    low, high = np.percentile(spread, [2.5, 97.5])
    print(json.dumps({"uctan_uca_f1": round(f1, 4), "guven_araligi_95": [round(float(low), 4), round(float(high), 4)], "goruntu": len(samples),
                      "plaka": int(total), "tur": args.tur}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
