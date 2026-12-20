import argparse
import json
import logging
import os
import statistics
import sys
import threading
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))

from degerlendir import runPipeline, summarize
from plakaoku.dataset import loadSamples
from plakaoku.detector import PlateDetector
from plakaoku.ocr import PlateReader, cropPlate, ocrBlob
from plakaoku.pipeline import PlatePipeline, modelDir
from plakaoku.runtime import compiled, tidlAvailable


def medianMs(sess, name, blob, rounds):
    for _ in range(5): sess.run(None, {name: blob})
    times = []
    for _ in range(rounds):
        start = time.perf_counter()
        sess.run(None, {name: blob})
        times.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(times)


def inferenceTimes(models, frame, engine, rounds):
    detector = PlateDetector(models / "tespit", engine)
    blob, _ = detector.blob(frame)
    detMs = medianMs(detector.sess, detector.inName, blob, rounds)
    detector.close()
    reader = PlateReader(models / "okuma", engine)
    roi = cropPlate(frame, [frame.shape[1] * 0.3, frame.shape[0] * 0.4, frame.shape[1] * 0.6, frame.shape[0] * 0.55], 0.1)
    ocrMs = medianMs(reader.sess, reader.inName, ocrBlob(roi, reader.height, reader.width), rounds)
    reader.close()
    return detMs, ocrMs


def dualCoreThroughput(models, frames, seconds):
    detectors = [PlateDetector(models / "tespit", "tidl", core) for core in (1, 2)]
    counts, stop = [0, 0], time.perf_counter() + seconds

    def work(slot):
        index = slot
        while time.perf_counter() < stop:
            detectors[slot].infer(frames[index % len(frames)])
            counts[slot] += 1
            index += 2

    start = time.perf_counter()
    workers = [threading.Thread(target=work, args=(slot,)) for slot in (0, 1)]
    for w in workers: w.start()
    for w in workers: w.join()
    elapsed = time.perf_counter() - start
    for d in detectors: d.close()
    return sum(counts) / elapsed


def merge(path, extra):
    result = json.loads(path.read_text(encoding="utf-8"))
    result["ek_metrikler"] = {**result.get("ek_metrikler", {}), **{k: round(float(v), 4) for k, v in extra.items()}}
    partial = path.with_suffix(".json.part")
    partial.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, path)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Hızlandırıcı (C7x) ile işlemci (A53) karşılaştırması ve çift C7x verimi; bulguları var olan sonuc.json'ın "
                                                 "ek_metrikler alanına ekler. Ana değerlendirmeden ayrı süreçte koşar; yarıda kalırsa ana sonuç bozulmaz")
    parser.add_argument("--test-seti", default=str(Path(__file__).resolve().parents[1] / "test-seti"))
    parser.add_argument("--cikti", default="cikti", help="sonuc.json'ın bulunduğu klasör")
    parser.add_argument("--model", default=str(modelDir))
    parser.add_argument("--tur", type=int, default=100, help="saf çıkarım süresi ölçümünde tekrar sayısı")
    parser.add_argument("--verim-sn", type=float, default=6.0, help="çift C7x verim ölçümünün süresi")
    parser.add_argument("--cpu-sinir", type=int, default=0, help="işlemci karşılaştırmasında kullanılacak görüntü sayısı (0 = hepsi)")
    parser.add_argument("--motor", default="auto", choices=("auto", "tidl", "cpu"), help="cpu verilirse C7x ölçümleri atlanır")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    models, target = Path(args.model), Path(args.cikti) / "sonuc.json"
    samples = loadSamples(args.test_seti)
    frames = [cv2.imread(str(s["path"])) for s in samples[:16]]
    accelerated = args.motor != "cpu" and tidlAvailable() and compiled(models / "tespit") and compiled(models / "okuma")
    if accelerated:
        detMs, ocrMs = inferenceTimes(models, frames[0], "tidl", args.tur)
        merge(target, {"c7x_tespit_cikarim_ms": detMs, "c7x_okuma_cikarim_ms": ocrMs})
        print(f"C7x saf çıkarım: tespit {detMs:.2f} ms, okuma {ocrMs:.2f} ms", flush=True)
        fps = dualCoreThroughput(models, frames, args.verim_sn)
        merge(target, {"cift_c7x_tespit_fps": fps})
        print(f"çift C7x tespit verimi: {fps:.1f} kare/sn", flush=True)
    cpuDet, cpuOcr = inferenceTimes(models, frames[0], "cpu", max(10, args.tur // 5))
    extra = {"cpu_tespit_cikarim_ms": cpuDet, "cpu_okuma_cikarim_ms": cpuOcr}
    if accelerated: extra.update({"tespit_hizlanma_kati": cpuDet / detMs, "okuma_hizlanma_kati": cpuOcr / ocrMs})
    merge(target, extra)
    print(f"A53 saf çıkarım: tespit {cpuDet:.2f} ms, okuma {cpuOcr:.2f} ms", flush=True)
    subset = samples[:args.cpu_sinir] if args.cpu_sinir else samples
    pipeline = PlatePipeline(models, "cpu")
    predictions, run = runPipeline(pipeline, subset, 2)
    cpuResult, _ = summarize(subset, predictions, run, False)
    pipeline.close()
    extra = {"cpu_uctan_uca_f1": cpuResult["metrik_degeri"], "cpu_gecikme_ort_ms": cpuResult["gecikme_ort_ms"], "cpu_ornek_sayisi": len(subset)}
    measured = json.loads(target.read_text(encoding="utf-8"))
    if accelerated: extra["uctan_uca_hizlanma_kati"] = cpuResult["gecikme_ort_ms"] / measured["gecikme_ort_ms"]
    print(json.dumps(merge(target, extra)["ek_metrikler"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
