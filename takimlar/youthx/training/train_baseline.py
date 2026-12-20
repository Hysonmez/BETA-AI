"""Train a reproducible tile classifier and export the same weights to ONNX."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from youthx.model import feature_tensor, read_image, write_pgm


def synthetic(seed, defect):
    rng = np.random.default_rng(seed)
    y, x = np.indices((64, 64))
    cloth = rng.uniform(0.31, 0.72)
    cloth += rng.uniform(0.02, 0.08) * np.sin(x * rng.uniform(1, 3) + rng.uniform(0, 7))
    cloth += rng.uniform(0.02, 0.08) * np.cos(y * rng.uniform(1, 3) + rng.uniform(0, 7))
    cloth += rng.normal(0, rng.uniform(0.006, 0.03), (64, 64))
    cloth += rng.uniform(-0.08, 0.08) * (x - 32) / 32
    if defect:
        cx, cy = rng.integers(7, 57, size=2)
        w, h = rng.uniform(2.5, 5), rng.uniform(2.5, 7)
        sign = rng.choice((-1, 1), p=(0.75, 0.25))
        cloth += sign * rng.uniform(0.25, 0.58) * np.exp(-((x - cx) / w)**2 - ((y - cy) / h)**2)
    return np.clip(cloth, 0, 1).astype(np.float32)


def fit(images):
    targets = np.array([label for _, label in images], dtype=np.float32)
    tensors = np.concatenate([feature_tensor(image) for image, _ in images])
    rng = np.random.default_rng(14)
    weights = rng.normal(0, 0.1, size=3).astype(np.float32)
    bias = np.float32(0)
    for _ in range(900):
        logits = np.einsum("c,ncyx->nyx", weights, tensors).reshape(len(targets), -1) + bias
        hot = np.argmax(logits, axis=1)
        chosen = tensors.reshape(len(targets), 3, -1)[np.arange(len(targets)), :, hot]
        probs = 1 / (1 + np.exp(-np.clip(logits[np.arange(len(targets)), hot], -40, 40)))
        error = probs - targets
        weights -= 1.2 * (np.mean(chosen * error[:, None], axis=0) + 0.0002 * weights)
        bias -= 1.2 * np.mean(error)
    return weights, np.array([bias], dtype=np.float32)


def samples(directory):
    for label, name in enumerate(("temiz", "kusurlu")):
        yield from ((read_image(path), label) for path in sorted((directory / name).iterdir()) if path.is_file())


def export(weight, bias, destination):
    from onnx import TensorProto, checker, helper, numpy_helper, save

    graph = helper.make_graph(
        [helper.make_node("Conv", ["tiles", "weight", "bias"], ["scores"], kernel_shape=[1, 1])],
        "YouthX tile logistic classifier",
        [helper.make_tensor_value_info("tiles", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 1, 8, 8])],
        [numpy_helper.from_array(weight.reshape(1, 3, 1, 1), "weight"),
         numpy_helper.from_array(bias, "bias")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=7)
    checker.check_model(model)
    save(model, destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, help="İki sınıf klasörü içeren bağımsız eğitim seti")
    parser.add_argument("--output", type=Path, default=ROOT / "model")
    parser.add_argument("--generate-demo-test", type=Path)
    args = parser.parse_args()
    images = (list(samples(args.train)) if args.train else
              [(synthetic(seed, seed % 2), seed % 2) for seed in range(400)])
    if set(label for _, label in images) != {0, 1}:
        parser.error("Eğitimde temiz ve kusurlu örnekler gerekli")
    weight, bias = fit(images)
    args.output.mkdir(parents=True, exist_ok=True)
    export(weight, bias, args.output / "baseline.onnx")
    np.savez(args.output / "baseline.npz", weight=weight, bias=bias)
    if args.generate_demo_test:
        for index in range(48):
            label = index % 2
            output = args.generate_demo_test / "goruntuler" / ("kusurlu" if label else "temiz")
            output.mkdir(parents=True, exist_ok=True)
            write_pgm(output / f"ornek_{index:03}.pgm", synthetic(20_000 + index, label))
        (args.generate_demo_test / "siniflar.txt").write_text("temiz\nkusurlu\n")


if __name__ == "__main__":
    main()
