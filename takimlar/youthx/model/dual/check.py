"""Run the demo network on the repository's offline classification fixtures."""
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parent
TEAM = ROOT.parents[1]
sys.path.insert(0, str(TEAM / "src"))
from youthx.evaluate import images
from youthx.pair import classify


def main():
    thresholds = json.loads((ROOT / "pair.json").read_text())["thresholds"]
    session = ort.InferenceSession(str(ROOT / "pair-int8.onnx"), providers=["CPUExecutionProvider"])
    counts = {"temiz": 0, "kusurlu": 0, "belirsiz": 0}
    for path, _ in images(TEAM / "test-seti"):
        with Image.open(path) as image:
            rgb = image.convert("RGB").resize((196, 196), Image.Resampling.BICUBIC)
        batch = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1)[None]
        logits = session.run(None, {"rgb": batch})[0]
        decision = classify(None, logits, thresholds, (0, 0, 196, 196), generic=True)
        label = "kusurlu" if decision.hits else "temiz"
        counts["belirsiz" if decision.error else label] += 1
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    main()
