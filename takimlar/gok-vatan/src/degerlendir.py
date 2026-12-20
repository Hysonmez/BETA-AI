import argparse
import json
import logging
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plakaoku.dataset import loadSamples, pixelBoxes
from plakaoku.metrics import charAccuracy, evaluate, percentile
from plakaoku.pipeline import PlatePipeline, modelDir

metricName = "uçtan uca plaka okuma F1 (IoU>=0.5 ve tam metin eşleşmesi)"


def rounded(values, digits=4):
    return {k: round(float(v), digits) for k, v in values.items()}


def runPipeline(pipeline, samples, warmup=5):
    first = cv2.imread(str(samples[0]["path"]))
    if first is None: raise ValueError(f"{samples[0]['path']}: görüntü okunamadı")
    for _ in range(warmup): pipeline.process(first)
    predictions, latencies, detMs, ocrMs, readCount, truthReads = [], [], [], 0.0, 0, []
    for sample in samples:
        frame = cv2.imread(str(sample["path"]))
        if frame is None: raise ValueError(f"{sample['path']}: görüntü okunamadı")
        sample["boxes"] = pixelBoxes(sample["norm"], frame.shape[1], frame.shape[0])
        plates, timing = pipeline.process(frame)
        predictions.append(plates)
        latencies.append(timing["toplamMs"])
        detMs.append(timing["tespitMs"])
        ocrMs += timing["okumaMs"]
        readCount += timing["okunan"]
        truthReads += [(text, pipeline.readBox(frame, box, minWidth=0)) for box, text in zip(sample["boxes"], sample["texts"])]
    return predictions, {"latencies": latencies, "detMs": detMs, "ocrMsPerRead": ocrMs / readCount if readCount else 0.0, "truthReads": truthReads}


def summarize(samples, predictions, run, accelerated):
    report, records = evaluate(samples, predictions)
    truthReads, latencies = run["truthReads"], run["latencies"]
    report.update({"okuma_tam_eslesme_gercek_kutu": sum(got.plate == text for text, got in truthReads) / len(truthReads) if truthReads else 0.0,
                   "okuma_karakter_dogrulugu_gercek_kutu": charAccuracy([(text, got.raw) for text, got in truthReads]),
                   "tespit_ms_ort": sum(run["detMs"]) / len(run["detMs"]), "okuma_ms_ort": run["ocrMsPerRead"], "hizlandirici_c7x": 1.0 if accelerated else 0.0})
    mean = sum(latencies) / len(latencies)
    result = {"metrik_adi": metricName, "metrik_degeri": round(report.pop("uctan_uca_f1"), 4), "fps": round(1000.0 / mean, 2), "gecikme_ort_ms": round(mean, 2),
              "gecikme_p95_ms": round(percentile(latencies, 95), 2), "ornek_sayisi": len(samples), "ek_metrikler": rounded(report)}
    return result, records


def main(argv=None):
    parser = argparse.ArgumentParser(description="Plaka tespit + okuma hattını test-seti/ üzerinde çalıştırır; sonuc.json (jüri biçimi), tahminler.json ve "
                                                 "hatalar.json yazar. Kartta C7x (TIDL) kullanılır; TIDL yoksa işlemciye düşer ve bunu sonuçta bildirir")
    parser.add_argument("--test-seti", default=str(Path(__file__).resolve().parents[1] / "test-seti"), help="test seti kökü (goruntuler/, etiketler/, metinler/)")
    parser.add_argument("--cikti", default="cikti", help="sonuc.json ve ek dosyaların yazılacağı klasör")
    parser.add_argument("--model", default=str(modelDir), help="model klasörü (tespit/ ve okuma/)")
    parser.add_argument("--motor", default="auto", choices=("auto", "tidl", "cpu"), help="auto: C7x varsa TIDL, yoksa işlemci")
    parser.add_argument("--sinir", type=int, default=0, help="yalnız ilk N görüntü (0 = hepsi)")
    parser.add_argument("--isinma", type=int, default=5, help="süre ölçümünden önce atılan ısınma çıkarımı sayısı")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    out = Path(args.cikti)
    out.mkdir(parents=True, exist_ok=True)
    samples = loadSamples(args.test_seti, args.sinir)
    pipeline = PlatePipeline(args.model, args.motor)
    print(f"motor: {pipeline.label}; görüntü: {len(samples)}", flush=True)
    start = time.perf_counter()
    predictions, run = runPipeline(pipeline, samples, args.isinma)
    result, records = summarize(samples, predictions, run, pipeline.accelerated)
    pipeline.close()
    (out / "tahminler.json").write_text(json.dumps([{"goruntu": s["name"], "plakalar": [p.asDict() for p in plates]} for s, plates in zip(samples, predictions)],
                                                   ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / "hatalar.json").write_text(json.dumps(records, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / "sonuc.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"süre: {time.perf_counter() - start:.1f} sn; hatalı ya da kaçan plaka: {len(records)} (hatalar.json)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
