import time
from dataclasses import dataclass
from pathlib import Path

from plakaoku.detector import PlateDetector
from plakaoku.ocr import PlateReader, cropPlate

modelDir = Path(__file__).resolve().parents[2] / "model"


@dataclass
class PlateRead:
    box: list
    score: float
    raw: str = ""
    plate: str = ""
    conf: float = 0.0
    read: bool = False

    def asDict(self):
        return {"kutu": [round(v, 1) for v in self.box], "tespit_guveni": round(self.score, 4), "ham_okuma": self.raw, "plaka": self.plate,
                "okuma_guveni": round(self.conf, 4), "okundu": self.read}


class PlatePipeline:
    def __init__(self, models=modelDir, engine="auto", conf=0.25, nms=0.45, minOcrBoxW=60.0, roiPad=0.10, detCore=1, ocrCore=2, threads=4):
        models = Path(models)
        self.detector = PlateDetector(models / "tespit", engine, detCore, conf, nms, threads=threads)
        self.reader = PlateReader(models / "okuma", engine, ocrCore, threads)
        self.minOcrBoxW, self.roiPad = minOcrBoxW, roiPad

    @property
    def accelerated(self):
        return self.detector.backend == "tidl" and self.reader.backend == "tidl"

    @property
    def label(self):
        return f"tespit {self.detector.label}, okuma {self.reader.label}"

    def readBox(self, frame, box, score=1.0, minWidth=None):
        found = PlateRead([float(v) for v in box[:4]], float(score))
        if box[2] - box[0] < (self.minOcrBoxW if minWidth is None else minWidth): return found
        roi = cropPlate(frame, box, self.roiPad)
        if roi is None: return found
        found.raw, found.plate, found.conf = self.reader.read(roi)
        found.read = True
        return found

    def process(self, frame):
        start = time.perf_counter()
        boxes = self.detector.infer(frame)
        detected = time.perf_counter()
        plates = [self.readBox(frame, b, b[4]) for b in boxes]
        done = time.perf_counter()
        return plates, {"tespitMs": (detected - start) * 1000.0, "okumaMs": (done - detected) * 1000.0, "toplamMs": (done - start) * 1000.0,
                        "okunan": sum(p.read for p in plates)}

    def close(self):
        self.detector.close()
        self.reader.close()
