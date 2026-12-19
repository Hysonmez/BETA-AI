"""Compile ONNX -> TIDL artifacts for AM67A (tidl container, edgeai-tidl-tools 11_00_06_00).

    export SOC=am67a; source ./setup_env.sh $SOC
    python3 /repo/takimlar/devregoz/training/compile_tidl.py --onnx /veri/export-v1/model.onnx \
        --prototxt /veri/export-v1/model.prototxt --manifest /repo/takimlar/devregoz/model/manifest.json \
        --liste /veri/calib-v1.txt --kok /veri/coco-v1 --cikti /veri/export-v1/artifacts

Fails (non-zero) unless: SOC=am67a, TIDLCompilationProvider is active, prototxt thresholds equal
the manifest, the list holds exactly --kare (default 20) distinct readable 720x720 frames with matching SHA256,
the output folder is new, and *_tidl_net.bin + *_tidl_io_*.bin exist afterwards.
Preprocessing is devregoz.preprocess (same code as the board). Writes compile_info.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import prototxt  # noqa: E402
from _common import TEAM_ROOT, fail, sha256_bytes

CALIB_FRAMES = 20


def names_16bit(graph, head_inputs: list) -> list:
    """First convolution and every box/score output of the head. In 8 bit the box sizes collapse to a few values.

    Same choice as TI's config for yolox_tiny_lite. head_inputs: the concat names of the prototxt.
    """
    made = {o: n for n in graph.node for o in n.output}
    first = next(n for n in graph.node if n.op_type == "Conv")
    heads = [i for name in head_inputs for i in made[name].input]
    if len(heads) != 3 * len(head_inputs) or any(made[i].op_type != "Conv" for i in heads):
        fail(f"beklenmeyen çıkış yapısı: {heads}")
    return [first.output[0], *heads]


def options(art: Path, proto: Path, man: dict, frames: int = CALIB_FRAMES, wide: tuple = ()) -> dict:
    return {
        "tidl_tools_path": os.environ.get("TIDL_TOOLS_PATH", ""),
        "artifacts_folder": str(art),
        "platform": "J7",
        "tensor_bits": 8,
        "accuracy_level": 1,
        "debug_level": 0,
        "max_num_subgraphs": 16,
        "model_type": "od",
        "object_detection:meta_arch_type": 6,
        "object_detection:meta_layers_names_list": str(proto),
        "advanced_options:calibration_frames": frames,
        "advanced_options:calibration_iterations": frames,
        "advanced_options:output_feature_16bit_names_list": ", ".join(wide),
        "advanced_options:c7x_firmware_version": man["tidl"]["c7x_firmware_version"],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--prototxt", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--liste", type=Path, required=True)
    ap.add_argument("--kok", type=Path, required=True, help="folder the list paths are relative to")
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--kare", type=int, default=CALIB_FRAMES, help="calibration frames and iterations")
    a = ap.parse_args(argv)
    if os.environ.get("SOC") != "am67a":
        fail("SOC=am67a değil; setup_env.sh am67a çalıştırıldı mı?")
    if not os.environ.get("TIDL_TOOLS_PATH"):
        fail("TIDL_TOOLS_PATH tanımlı değil")
    if a.cikti.exists() and any(a.cikti.iterdir()):
        fail(f"{a.cikti} boş değil; eski çıktı karıştırılmaz")
    man = json.loads(a.manifest.read_text(encoding="utf-8"))
    got = prototxt.read(a.prototxt.read_text(encoding="utf-8"))
    if got != prototxt.expected(man["thresholds"]):
        fail(f"prototxt eşikleri manifestten farklı: {got}")
    lines = [x.split(maxsplit=1) for x in a.liste.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(lines) != a.kare or len({h for h, _ in lines}) != a.kare:
        fail(f"kalibrasyon listesi tam {a.kare} farklı kare olmalı, gelen {len(lines)}")
    import cv2
    import numpy as np
    import onnx
    import onnxruntime as ort

    sys.path.insert(0, str(TEAM_ROOT / "src"))
    from devregoz import preprocess

    tensors = []
    for h, rel in lines:
        p = a.kok / rel
        if not p.is_file() or sha256_bytes(p) != h:
            fail(f"kalibrasyon karesi eksik ya da hash farklı: {rel}")
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None or img.shape != (720, 720, 3):
            fail(f"kalibrasyon karesi 720x720 değil: {rel}")
        inp = man["input"]
        x, _ = preprocess.prepare(img, inp["size"], inp["color"], inp["mean"], inp["scale"], inp["dtype"])
        tensors.append(x)
    if "TIDLCompilationProvider" not in ort.get_available_providers():
        fail(f"TIDLCompilationProvider yok: {ort.get_available_providers()} (standart onnxruntime kurulu olabilir)")
    a.cikti.mkdir(parents=True, exist_ok=True)
    heads = re.findall(r'^\s+input: "([^"]+)"', a.prototxt.read_text(encoding="utf-8"), re.M)
    wide = names_16bit(onnx.load(str(a.onnx)).graph, heads)
    opts = options(a.cikti.resolve(), a.prototxt.resolve(), man, a.kare, tuple(wide))
    so = ort.SessionOptions()
    sess = ort.InferenceSession(str(a.onnx), providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                provider_options=[opts, {}], sess_options=so)
    # ORT 1.15 reports the compilation provider under its execution name; the output files below are the proof.
    if sess.get_providers()[0] not in ("TIDLCompilationProvider", "TIDLExecutionProvider"):
        fail(f"derleme sağlayıcısı etkin değil: {sess.get_providers()}")
    name = sess.get_inputs()[0].name
    for x in tensors:
        sess.run(None, {name: x})
    del sess
    nets = sorted(a.cikti.glob("*_tidl_net.bin"))
    ios = sorted(a.cikti.glob("*_tidl_io_*.bin"))
    if not nets or not ios:
        fail(f"derleme çıktısı eksik: net={len(nets)} io={len(ios)} ({a.cikti})")
    header = f"0x{int.from_bytes(nets[0].read_bytes()[:4], 'little'):08x}"
    try:
        tools = subprocess.run(["git", "-C", os.environ["TIDL_TOOLS_PATH"] + "/..", "describe", "--tags"],
                               capture_output=True, text=True).stdout.strip()
    except OSError:
        tools = ""
    info = {"options": opts, "net_header": header, "subgraphs": [p.name for p in nets],
            "files": {p.name: sha256_bytes(p) for p in sorted(a.cikti.iterdir()) if p.is_file()},
            "onnx_sha256": sha256_bytes(a.onnx), "calib_list_sha256": sha256_bytes(a.liste),
            "tools_describe": tools, "input_name": name, "np": np.__version__}
    (a.cikti.parent / "compile_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps({"net_header": header, "subgraphs": info["subgraphs"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
