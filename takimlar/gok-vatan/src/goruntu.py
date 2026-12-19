import argparse
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plakaoku.camera import imageSuffixes
from plakaoku.overlay import draw
from plakaoku.pipeline import PlatePipeline, modelDir


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tek görüntüde ya da bir klasördeki görüntülerde plaka tespiti ve okuma; sonucu JSON olarak yazar, "
                                                 "--cikti verilirse kutuları ve okunan metni çizilmiş görüntüleri de kaydeder")
    parser.add_argument("girdi", help="görüntü dosyası ya da klasörü")
    parser.add_argument("--cikti", default="", help="çizilmiş görüntülerin yazılacağı klasör")
    parser.add_argument("--model", default=str(modelDir))
    parser.add_argument("--motor", default="auto", choices=("auto", "tidl", "cpu"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    source = Path(args.girdi)
    paths = sorted(p for p in source.iterdir() if p.suffix.lower() in imageSuffixes) if source.is_dir() else [source]
    pipeline = PlatePipeline(args.model, args.motor)
    if args.cikti: Path(args.cikti).mkdir(parents=True, exist_ok=True)
    found = []
    for path in paths:
        frame = cv2.imread(str(path))
        if frame is None: raise ValueError(f"{path}: görüntü okunamadı")
        plates, timing = pipeline.process(frame)
        found.append({"goruntu": path.name, "sure_ms": round(timing["toplamMs"], 2), "plakalar": [p.asDict() for p in plates]})
        if args.cikti:
            tracks = [SimpleNamespace(box=p.box, plate=p.plate, lastRaw=p.raw, score=p.score) for p in plates]
            cv2.imwrite(str(Path(args.cikti) / path.name), draw(frame, tracks, status=f"{pipeline.label}  {timing['toplamMs']:.1f} ms"))
    pipeline.close()
    print(json.dumps({"motor": pipeline.label, "sonuclar": found}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
