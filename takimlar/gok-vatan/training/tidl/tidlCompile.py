import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2

from plakaoku.detector import PlateDetector
from plakaoku.metrics import iou, matchBoxes
from plakaoku.runtime import compiled, modelInfo
from tidlPrep import tidlBlob

imageSuffixes = {".jpg", ".jpeg", ".png", ".bmp"}


def compileOptions(artifacts, frames, iterations, bits, toolsPath, sixteenBit=None, c7xFirmware=None):
    opts = {"tidl_tools_path": toolsPath, "artifacts_folder": str(artifacts), "tensor_bits": bits, "accuracy_level": 1, "debug_level": 0,
            "advanced_options:calibration_frames": frames, "advanced_options:calibration_iterations": iterations,
            "advanced_options:quantization_scale_type": 0}
    if sixteenBit: opts["advanced_options:output_feature_16bit_names_list"] = ",".join(sixteenBit)
    if c7xFirmware: opts["advanced_options:c7x_firmware_version"] = c7xFirmware
    return opts


def imagePaths(folder):
    folder = Path(folder)
    paths = sorted(p for p in folder.glob("*") if p.suffix.lower() in imageSuffixes) if folder.is_dir() else []
    if not paths: raise ValueError(f"{folder}: görüntü yok")
    return paths


def calibrationFrames(folder, size, count, raw=False):
    paths = imagePaths(folder)
    for i in range(count): yield tidlBlob(cv2.imread(str(paths[i % len(paths)])), size, raw)[0]


def agreement(pairs, minReference=5, minRecall=0.9, minPrecision=0.8):
    matched, ious, reference, found = 0, [], 0, 0
    for ref, got in pairs:
        hits = matchBoxes(got, [r[:4] for r in ref])
        matched, ious = matched + len(hits), ious + [iou(got[g], ref[r]) for g, r in hits.items()]
        reference, found = reference + len(ref), found + len(got)
    recall, precision = matched / reference if reference else 0.0, matched / found if found else 0.0
    return {"frames": len(pairs), "reference": reference, "found": found, "matched": matched, "recall": round(recall, 3),
            "precision": round(precision, 3), "meanIou": round(sum(ious) / len(ious), 3) if ious else 0.0,
            "ok": reference >= minReference and recall >= minRecall and precision >= minPrecision}


def verifyArtifacts(folder, images, count=30):
    npu, cpu = PlateDetector(folder, "tidl"), PlateDetector(folder, "cpu")
    frames = [cv2.imread(str(p)) for p in imagePaths(images)[:count]]
    report = agreement([(cpu.infer(f), npu.infer(f)) for f in frames]) | {"backend": npu.label}
    return report, npu


def main(argv=None):
    parser = argparse.ArgumentParser(description="Plaka dedektörünü TIDL'e derler. YALNIZ TI edgeai-tidl-tools 11_00_06_00 ortamında çalışır (x86_64 Ubuntu 22.04, "
                                                 "Python 3.10, SOC=am67a, source ./setup_env.sh): tidlPrep çıktısını kalibrasyon kareleriyle nicemler, sonra artefaktı TI "
                                                 "öykünmesinde kayan noktalı modelle karşılaştırır")
    parser.add_argument("folder", help="tidlPrep çıktısı (model.onnx + hazirlik.json); artifacts/ buraya yazılır")
    parser.add_argument("images", help="kalibrasyon görüntüleri (kameradan gerçek sahneler)")
    parser.add_argument("--frames", type=int, default=30, help="kalibrasyon kare sayısı")
    parser.add_argument("--iterations", type=int, default=15, help="kalibrasyon yineleme sayısı")
    parser.add_argument("--bits", type=int, default=8, choices=(8, 16), help="tensör bit genişliği; ReLU'lu model 8 bitte doğru ve hızlı, SiLU'lu model 8 bitte C7x'i kilitler")
    parser.add_argument("--mixed", action="store_true", help="giriş ve 6 baş çıkışı 16 bit (8 bit doğruluğu düşerse)")
    parser.add_argument("--verify", help="doğrulama görüntüleri (plakalı sahneler; boşsa kalibrasyon görüntüleri)")
    parser.add_argument("--verify-frames", type=int, default=30)
    parser.add_argument("--c7x-fw", default="", help="kartın C7x firmware sürümü (ör. 11_00_00_00); boşsa araç varsayılanı")
    step = parser.add_mutually_exclusive_group()
    step.add_argument("--compile-only", action="store_true", help="yalnız derle (TIDL oturum kapanışında segfault verebiliyor; doğrulamayı ayrı süreçte koşun)")
    step.add_argument("--verify-only", action="store_true", help="derlemeden, var olan artefaktı doğrula")
    args = parser.parse_args(argv)
    import onnxruntime as ort
    if "TIDLCompilationProvider" not in ort.get_available_providers() or not os.environ.get("TIDL_TOOLS_PATH"):
        print("DURDU: TIDLCompilationProvider / TIDL_TOOLS_PATH yok; bu araç TI edgeai-tidl-tools ortamında çalışır (training/README.md)", file=sys.stderr)
        return 2
    folder, toolsPath = Path(args.folder), os.environ["TIDL_TOOLS_PATH"]
    info = modelInfo(folder)
    artifacts = folder / "artifacts"
    opts = compileOptions(artifacts, args.frames, args.iterations, args.bits, toolsPath, ["images"] + info["cls"] + info["box"] if args.mixed else None, args.c7x_fw)
    if not args.verify_only:
        if artifacts.exists(): shutil.rmtree(artifacts)
        artifacts.mkdir()
        sess = ort.InferenceSession(str(folder / "model.onnx"), providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                    provider_options=[opts, {}], sess_options=ort.SessionOptions())
        name = sess.get_inputs()[0].name
        for blob in calibrationFrames(args.images, info["size"], args.frames, info.get("uint8", False)): sess.run(None, {name: blob})
        del sess
    if not compiled(folder):
        print(f"DURDU: {artifacts} içinde derlenmiş ağ (*_tidl_net.bin) yok; derleme günlüğüne bakın", file=sys.stderr)
        return 1
    files = sorted(p.name for p in artifacts.iterdir())
    if args.compile_only:
        print(json.dumps({"artifacts": str(artifacts), "files": files, "options": opts}, indent=1, ensure_ascii=False))
        return 0
    report, npu = verifyArtifacts(folder, args.verify or args.images, args.verify_frames)
    print(json.dumps({"artifacts": str(artifacts), "files": files, "verify": report, "options": opts}, indent=1, ensure_ascii=False), flush=True)
    npu.close()
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
