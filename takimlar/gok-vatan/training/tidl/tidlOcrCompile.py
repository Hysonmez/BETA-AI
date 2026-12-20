import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import cv2
import numpy as np

from plakaoku.ocr import PlateReader, ocrBlob, upscaleIfSmall
from plakaoku.plates import isValidTrPlate
from plakaoku.runtime import compiled, modelInfo

charNames = list("0123456789ABCDEFGHIJKLMNOPRSTUVYZ")
roiPad, minRoiW, upscale = 0.10, 80, 1.5


def labelOf(path):
    rows = [list(map(float, line.split())) for line in open(path) if line.strip()]
    if not rows: return ""
    ys, hs = [r[2] for r in rows], [r[4] for r in rows]
    if max(ys) - min(ys) > 0.6 * float(np.median(hs)):
        mid = (max(ys) + min(ys)) / 2
        rows = sorted((r for r in rows if r[2] < mid), key=lambda r: r[1]) + sorted((r for r in rows if r[2] >= mid), key=lambda r: r[1])
    else:
        rows = sorted(rows, key=lambda r: r[1])
    return "".join(charNames[int(r[0])] for r in rows)


def labelledCrops(folder, splits):
    for split in splits:
        for path in sorted((Path(folder) / split / "images").glob("*.jpg")):
            label = labelOf(Path(folder) / split / "labels" / (path.stem + ".txt"))
            if isValidTrPlate(label): yield path, label


def runtimeRoi(img):
    px, py = int(img.shape[1] * roiPad), int(img.shape[0] * roiPad)
    return upscaleIfSmall(cv2.copyMakeBorder(img, py, py, px, px, cv2.BORDER_REPLICATE), minRoiW, upscale)


def spread(items, count):
    items = list(items)
    return items if count >= len(items) else [items[int(i * len(items) / count)] for i in range(count)]


def nodeNamesFrom(modelFile, start=None, picked=()):
    import onnx
    names = []
    for i, n in enumerate(onnx.load(str(modelFile)).graph.node):
        if (start is None or i < start) and n.name not in picked and n.output[0] not in picked: continue
        names += [x for x in (n.name, n.output[0]) if x and x not in names]
    return names


def compileOptions(artifacts, frames, iterations, bits, toolsPath, c7xFirmware=None, sixteenBit=None, deny=None, accuracy=0, denyNames=None):
    opts = {"tidl_tools_path": toolsPath, "artifacts_folder": str(artifacts), "tensor_bits": bits, "accuracy_level": accuracy, "debug_level": 0,
            "advanced_options:calibration_frames": frames, "advanced_options:calibration_iterations": iterations,
            "advanced_options:quantization_scale_type": 0}
    if sixteenBit: opts["advanced_options:output_feature_16bit_names_list"] = ",".join(sixteenBit)
    if c7xFirmware: opts["advanced_options:c7x_firmware_version"] = c7xFirmware
    if deny: opts["deny_list:layer_type"] = ",".join(deny)
    if denyNames: opts["deny_list:layer_name"] = ",".join(denyNames)
    return opts


def evaluate(engines, crops):
    stats = {name: {"exact": 0, "ms": 0.0} for name in engines}
    agree, misses = 0, []
    for path, label in crops:
        roi, out = runtimeRoi(cv2.imread(str(path))), {}
        for name, engine in engines.items():
            start = time.perf_counter()
            out[name] = engine.read(roi)
            stats[name]["ms"] += (time.perf_counter() - start) * 1000.0
            stats[name]["exact"] += out[name][1] == label
        plates = {r[1] for r in out.values()}
        agree += len(plates) == 1
        if len(plates) > 1 or any(r[1] != label for r in out.values()):
            misses.append({"file": path.name, "label": label, **{name: [r[1], round(r[2], 3)] for name, r in out.items()}})
    total = len(crops)
    return {"crops": total, "agree": agree, "agreeRate": round(agree / total, 4) if total else 0.0,
            "engines": {name: {"exact": s["exact"], "accuracy": round(s["exact"] / total, 4) if total else 0.0, "msPerCrop": round(s["ms"] / max(total, 1), 2)}
                        for name, s in stats.items()}, "misses": misses[:40]}


def accepted(report, maxDrop=0.005, minAgree=0.98):
    e = report["engines"]
    return e["tidl"]["accuracy"] >= e["cpu"]["accuracy"] - maxDrop and report["agreeRate"] >= minAgree


def main(argv=None):
    parser = argparse.ArgumentParser(description="OCR modelini TIDL'e derler. YALNIZ TI edgeai-tidl-tools 11_00_06_00 ortamında çalışır (x86_64 Ubuntu 22.04, Python 3.10, "
                                                 "SOC=am67a): tidlOcrPrep çıktısını etiketli plaka kırpımlarıyla kalibre eder, sonra TI öykünmesini kayan noktalı modelle "
                                                 "aynı kırpımlarda karşılaştırır (çalışma zamanıyla aynı pay ve büyütme)")
    parser.add_argument("folder", help="tidlOcrPrep çıktısı (model.onnx + hazirlik.json); artifacts/ buraya yazılır")
    parser.add_argument("--dataset", required=True, help="karakter etiketli plaka kırpımı kümesi (train/ ve valid/ altında images + labels, YOLO biçimi)")
    parser.add_argument("--bits", type=int, default=16, choices=(8, 16), help="tensör bit genişliği")
    parser.add_argument("--mixed", default="", help="8 bitte 16 bit kalacak katman çıktı adları, virgülle")
    parser.add_argument("--deny", default="", help="C7x'e verilmeyecek ONNX işlem türleri, virgülle")
    parser.add_argument("--cpu-from", type=int, default=0, help="bu düğüm sırasından sonrası işlemcide koşar (0 = hepsi C7x'te)")
    parser.add_argument("--cpu-nodes", default="", help="işlemcide koşacak düğümler (düğüm ya da çıkış adı, virgülle)")
    parser.add_argument("--frames", type=int, default=50, help="kalibrasyon kırpım sayısı (train bölümünden eşit aralıklı)")
    parser.add_argument("--iterations", type=int, default=1, help="kalibrasyon turu (16 bitte 1 yeterli)")
    parser.add_argument("--accuracy", type=int, default=0, choices=(0, 1, 2), help="TIDL accuracy_level")
    parser.add_argument("--verify-splits", default="valid", help="doğrulama bölümleri, virgülle")
    parser.add_argument("--limit", type=int, default=0, help="doğrulamada en çok bu kadar kırpım (0 = hepsi)")
    parser.add_argument("--c7x-fw", default="11_00_00_00", help="kartın C7x firmware sürümü (t3-edgeai-firmware 11.0.x = 11_00_00_00)")
    parser.add_argument("--ort-opt", default="all", choices=("disable", "all"), help="ONNX Runtime grafik eniyilemesi; seçim artifacts/ortOptions.json'a yazılır, "
                                                                                      "çıkarımda aynısı kullanılır")
    parser.add_argument("--report", help="doğrulama raporunun yazılacağı JSON yolu")
    step = parser.add_mutually_exclusive_group()
    step.add_argument("--compile-only", action="store_true", help="yalnız derle")
    step.add_argument("--verify-only", action="store_true", help="derlemeden var olan artefaktı doğrula")
    args = parser.parse_args(argv)
    import onnxruntime as ort
    if "TIDLCompilationProvider" not in ort.get_available_providers() or not os.environ.get("TIDL_TOOLS_PATH"):
        print("DURDU: TIDLCompilationProvider / TIDL_TOOLS_PATH yok; bu araç TI edgeai-tidl-tools ortamında çalışır (training/README.md)", file=sys.stderr)
        return 2
    folder, toolsPath = Path(args.folder), os.environ["TIDL_TOOLS_PATH"]
    info = modelInfo(folder)
    artifacts = folder / "artifacts"
    denyNames = nodeNamesFrom(folder / "model.onnx", args.cpu_from or None, [n for n in args.cpu_nodes.split(",") if n]) if args.cpu_from or args.cpu_nodes else None
    opts = compileOptions(artifacts, args.frames, args.iterations, args.bits, toolsPath, args.c7x_fw, [n for n in args.mixed.split(",") if n],
                          [n for n in args.deny.split(",") if n], args.accuracy, denyNames)
    if not args.verify_only:
        if artifacts.exists(): shutil.rmtree(artifacts)
        artifacts.mkdir()
        crops = spread(labelledCrops(args.dataset, ("train",)), args.frames)
        if not crops: raise ValueError(f"{args.dataset}: kalibrasyon kırpımı yok")
        options = ort.SessionOptions()
        if args.ort_opt == "disable": options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess = ort.InferenceSession(str(folder / "model.onnx"), providers=["TIDLCompilationProvider", "CPUExecutionProvider"], provider_options=[opts, {}], sess_options=options)
        name = sess.get_inputs()[0].name
        for path, _ in crops: sess.run(None, {name: ocrBlob(runtimeRoi(cv2.imread(str(path))), *info["size"])})
        del sess
        (artifacts / "ortOptions.json").write_text(json.dumps({"graphOptimization": args.ort_opt}), encoding="utf-8", newline="\n")
    if not compiled(folder):
        print(f"DURDU: {artifacts} içinde derlenmiş ağ (*_tidl_net.bin) yok; derleme günlüğüne bakın", file=sys.stderr)
        return 1
    files = sorted(p.name for p in artifacts.iterdir())
    if args.compile_only:
        print(json.dumps({"artifacts": str(artifacts), "files": files, "options": opts}, indent=1, ensure_ascii=False))
        return 0
    crops = list(labelledCrops(args.dataset, [s for s in args.verify_splits.split(",") if s]))
    report = evaluate({"cpu": PlateReader(folder, "cpu"), "tidl": PlateReader(folder, "tidl")}, spread(crops, args.limit) if args.limit else crops)
    report.update({"ok": accepted(report), "artifacts": str(artifacts), "files": files, "options": opts})
    text = json.dumps(report, indent=1, ensure_ascii=False)
    if args.report: Path(args.report).write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text, flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
