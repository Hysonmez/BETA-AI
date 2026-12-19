#!/usr/bin/env python3
"""AM67A için tek girişli bir ONNX modelini INT8 olarak derle."""
import argparse
import os
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


def samples(path, shape, dtype=np.float32):
    files = sorted(path.glob("*.npy")) if path.is_dir() else [path]
    for file in files:
        data = np.load(file, mmap_mode="r", allow_pickle=False)
        # Tek örnek, örnek dizisi veya birim parti ekseni çıkarılmış dizi.
        if data.shape == shape or (shape[0] == 1 and data.shape == shape[1:]):
            data = data.reshape((1, *shape))
        elif shape[0] == 1 and data.shape[1:] == shape[1:]:
            data = data[:, None]
        if data.shape[1:] != shape or data.dtype != dtype:
            raise ValueError(f"{file}: {np.dtype(dtype)} {shape} bekleniyor, gelen {data.dtype} {data.shape}")
        for frame in data:
            if not np.isfinite(frame).all():
                raise ValueError(f"{file}: sonsuz değer veya NaN bulundu.")
            yield frame


def report(folder, nodes):
    # İlk sayı alt grafik sayısıdır. Her grup uzunluk ve düğüm indislerinden oluşur.
    values = iter(map(int, (folder / "allowedNode.txt").read_text().split()))
    groups = next(values)
    offloaded = set()
    for _ in range(groups):
        for _ in range(next(values)):
            offloaded.add(next(values))
    if list(values) or not offloaded.issubset(range(len(nodes))):
        raise ValueError("Geçersiz allowedNode.txt")
    print(f"C7x: {len(offloaded)}/{len(nodes)} düğüm | CPU: {len(nodes)-len(offloaded)}")
    for i, node in enumerate(nodes):
        if i not in offloaded:
            print(f"CPU [{i}] {node.op_type} {node.name or node.output[0]}")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cikti", type=Path, required=True)
    parser.add_argument("--kalibrasyon", type=Path, required=True,
                        help="Model düzeninde float32 veya uint8 .npy dosyası veya bunları içeren dizin")
    parser.add_argument("--bit", type=int, choices=[8], default=8)
    parser.add_argument("--iterasyon", type=int, default=5)
    parser.add_argument("--ek", action="append", default=[], metavar="AD=DEĞER",
                        help="Ek TIDL advanced_options değeri, yinelenebilir")
    args = parser.parse_args()
    folder = args.cikti.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()) or args.iterasyon < 1:
        parser.error("Çıktı dizini boş ve iterasyon sayısı pozitif olmalı.")
    model = onnx.shape_inference.infer_shapes(onnx.load(args.model))
    initializers = {v.name for v in model.graph.initializer}
    inputs = [v for v in model.graph.input if v.name not in initializers]
    types = {onnx.TensorProto.FLOAT: np.float32, onnx.TensorProto.UINT8: np.uint8}
    if len(inputs) != 1 or inputs[0].type.tensor_type.elem_type not in types:
        parser.error("Tek bir float32 veya uint8 girişi gerekiyor.")
    tensor = inputs[0]
    dtype = types[tensor.type.tensor_type.elem_type]
    shape = tuple(d.dim_value for d in tensor.type.tensor_type.shape.dim)
    if not shape or min(shape) < 1:
        parser.error("Giriş boyutları sabit olmalı.")
    count = sum(1 for _ in samples(args.kalibrasyon, shape, dtype))
    if not count:
        parser.error("Kalibrasyon örneği bulunamadı.")
    print(f"Kalibrasyon: {count} örnek, {tensor.name} {shape}, INT{args.bit}, accuracy_level=1")
    options = {
        "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"],
        "artifacts_folder": str(folder),
        "tensor_bits": args.bit,
        "accuracy_level": 1,
        "advanced_options:calibration_frames": count,
        "advanced_options:calibration_iterations": args.iterasyon,
        # Giriş ve çıkış dönüşümlerini ekle. Aksi halde TI 11 bu küçük ağda takılıyor.
        "advanced_options:add_data_convert_ops": 3,
        "debug_level": 0,
    }
    options.update((f"advanced_options:{ad}", deger) for ad, deger in (e.split("=", 1) for e in args.ek))
    so = ort.SessionOptions()
    # Derleme ve çalıştırmada aynı düğüm sırasını koru.
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    provider = "TIDLCompilationProvider"
    session = ort.InferenceSession(model.SerializeToString(), so,
                                   providers=[(provider, options), "CPUExecutionProvider"])
    session.disable_fallback()
    # TI 11 derleme oturumunu da TIDLExecutionProvider adıyla bildirir.
    if session.get_providers()[0] not in (provider, "TIDLExecutionProvider"):
        parser.error("TIDL derleyicisi etkinleştirilemedi.")
    groups = report(folder, model.graph.node)
    if not groups:
        parser.error("C7x için uygun alt grafik yok.")
    for frame in samples(args.kalibrasyon, shape, dtype):
        # Ortalama çıkarma veya ölçekleme yapmadan doğrudan modele ver.
        session.run(None, {tensor.name: np.ascontiguousarray(frame)})
    del session
    for pattern in ("*_tidl_net.bin", "*_tidl_io_*.bin"):
        if sum(p.stat().st_size > 0 for p in folder.glob(pattern)) < groups:
            parser.error(f"Eksik derleme çıktısı: {pattern}")
    print(f"Derleme tamamlandı: {args.cikti}")


if __name__ == "__main__":
    main()
