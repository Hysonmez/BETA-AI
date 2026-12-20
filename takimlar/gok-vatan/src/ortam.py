import hashlib
import importlib
import json
import os
import platform
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sumsFile = root / "model" / "SHA256SUMS"


def digest(path):
    found = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""): found.update(block)
    return found.hexdigest()


def modelFiles():
    return sorted(p for p in (root / "model").rglob("*") if p.is_file() and p.name not in ("SHA256SUMS", "README.md"))


def writeSums():
    sumsFile.write_text("".join(f"{digest(p)}  {p.relative_to(root / 'model').as_posix()}\n" for p in modelFiles()), encoding="utf-8", newline="\n")
    return len(modelFiles())


def brokenFiles():
    expected = dict(reversed(line.split("  ", 1)) for line in sumsFile.read_text(encoding="utf-8").splitlines() if line.strip())
    return [name for name, value in expected.items() if not (root / "model" / name).is_file() or digest(root / "model" / name) != value]


def versions():
    found = {"python": platform.python_version(), "makine": platform.machine(), "edgeai_sdk": os.environ.get("EDGEAI_SDK_VERSION", ""), "soc": os.environ.get("SOC", "")}
    for name in ("numpy", "cv2", "onnxruntime"):
        found[name] = getattr(importlib.import_module(name), "__version__", "?")
    import onnxruntime as ort
    found["saglayicilar"] = ort.get_available_providers()
    return found


def probeAccelerator():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from plakaoku.detector import PlateDetector
    from plakaoku.ocr import PlateReader
    from plakaoku.runtime import compiled, tidlAvailable
    if not tidlAvailable() or not all(compiled(root / "model" / name) for name in ("tespit", "okuma")):
        print("C7x (TIDL) yok; denenecek bir şey yok")
        return 0
    detector, reader = PlateDetector(root / "model" / "tespit", "tidl", 1), PlateReader(root / "model" / "okuma", "tidl", 2)
    print(f"C7x (TIDL) çalışıyor: tespit {detector.label}, okuma {reader.label}")
    detector.close()
    reader.close()
    return 0


def main(argv=None):
    if (argv or sys.argv[1:]) == ["--yaz"]:
        print(f"{writeSums()} model dosyasının özeti yazıldı: {sumsFile}")
        return 0
    if (argv or sys.argv[1:]) == ["--c7x"]: return probeAccelerator()
    info = versions()
    print(json.dumps(info, ensure_ascii=False, indent=1))
    broken = brokenFiles()
    if broken:
        print(f"HATA: model dosyaları eksik ya da bozuk: {', '.join(broken)}", file=sys.stderr)
        return 1
    print("model dosyaları tam (SHA256 doğrulandı)")
    if "TIDLExecutionProvider" not in info["saglayicilar"]:
        print("UYARI: TIDLExecutionProvider yok; değerlendirme işlemcide (CPU) koşacak. Kartta t3-gem-o1-edgeai kurulu ve /opt/t3-edgeai-env yüklü olmalı", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
