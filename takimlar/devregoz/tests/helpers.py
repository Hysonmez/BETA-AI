"""Shared fixtures for tests: synthetic team folder, test set and a constant-output ONNX model."""
from __future__ import annotations

import copy
import hashlib
import json
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from devregoz.manifest import CLASSES

BASE_MANIFEST: Dict = {
    "schema_version": 2,
    "durum": "taslak",
    "model_id": "test-model",
    "classes": list(CLASSES),
    "input": {"name": "input", "layout": "NCHW", "size": 640, "color": "BGR", "dtype": "float32",
              "mean": [0, 0, 0], "scale": [1, 1, 1]},
    "output": {"format": "ti_dets_labels", "names": ["dets", "labels"], "box_space": "input"},
    "files": {"onnx": "model/model.onnx", "prototxt": None, "artifacts": "model/artifacts",
              "sha256": "model/SHA256SUMS"},
    "tidl": {"tools": "11_00_06_00", "c7x_firmware_version": "11_00_00_00", "core_number": 1,
             "net_header": None},
    "thresholds": {"eval_conf": 0.01, "live_conf": 0.4, "nms_iou": 0.45, "max_det": 200},
    "egitim": {"seed": 42, "epoch": None, "checkpoint_sha256": None, "kalibrasyon_listesi_sha256": None,
               "veri_surumu": None, "pretrained_sha256": None},
    "test_set": {"count": None},
}


def manifest_dict(**changes) -> Dict:
    d = copy.deepcopy(BASE_MANIFEST)
    for dotted, value in changes.items():
        cur = d
        keys = dotted.split("__")
        for k in keys[:-1]:
            cur = cur[k]
        cur[keys[-1]] = value
    return d


def write_jpeg(path: Path, side: int = 720, value: int = 128) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((side, side, 3), value, np.uint8)
    img[10:60, 10:60] = (0, 0, 255)
    assert cv2.imwrite(str(path), img)


def make_testset(root: Path, items: Sequence[tuple], side: int = 720) -> Path:
    """items: (stem, [yolo lines]). Writes siniflar.txt, goruntuler/*.jpg, etiketler/*.txt."""
    (root / "goruntuler").mkdir(parents=True, exist_ok=True)
    (root / "etiketler").mkdir(parents=True, exist_ok=True)
    (root / "siniflar.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
    for stem, lines in items:
        write_jpeg(root / "goruntuler" / f"{stem}.jpg", side)
        (root / "etiketler" / f"{stem}.txt").write_text("".join(x + "\n" for x in lines), encoding="utf-8")
    return root


def constant_onnx(path: Path, dets: np.ndarray, labels: np.ndarray, size: int = 640) -> None:
    """ONNX model with input float32[1,3,size,size] and constant outputs dets[N,5], labels[N]."""
    try:
        import onnx
    except ImportError:  # not a board dependency; the audit environment has it
        raise unittest.SkipTest("onnx missing (audit environment only)") from None
    from onnx import TensorProto, helper, numpy_helper

    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, size, size])
    d_out = helper.make_tensor_value_info("dets", TensorProto.FLOAT, [dets.shape[0], 5])
    l_out = helper.make_tensor_value_info("labels", TensorProto.INT64, [labels.shape[0]])
    nodes = [
        helper.make_node("ReduceMax", ["input"], ["mx"], keepdims=0),
        helper.make_node("Constant", [], ["dc"], value=numpy_helper.from_array(dets.astype(np.float32), "dc")),
        helper.make_node("Constant", [], ["lc"], value=numpy_helper.from_array(labels.astype(np.int64), "lc")),
        helper.make_node("Identity", ["dc"], ["dets"]),
        helper.make_node("Identity", ["lc"], ["labels"]),
    ]
    mx_out = helper.make_tensor_value_info("mx", TensorProto.FLOAT, [])
    graph = helper.make_graph(nodes, "const", [x], [d_out, l_out, mx_out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))


def write_sha256(model_dir: Path, rels: List[str]) -> None:
    lines = [f"{hashlib.sha256((model_dir / r).read_bytes()).hexdigest()}  {r}" for r in rels]
    (model_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_team(root: Path, dets: Optional[np.ndarray] = None, labels: Optional[np.ndarray] = None,
              **changes) -> Path:
    model_dir = root / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    if dets is None:
        dets = np.zeros((0, 5), np.float32)
        labels = np.zeros((0,), np.int64)
    constant_onnx(model_dir / "model.onnx", dets, labels)
    write_sha256(model_dir, ["model.onnx"])
    (model_dir / "manifest.json").write_text(json.dumps(manifest_dict(**changes)), encoding="utf-8")
    return model_dir / "manifest.json"
