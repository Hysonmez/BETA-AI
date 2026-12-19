import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import cv2
import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference

from plakaoku.detector import decodeHeads, letterbox

headPattern = re.compile(r"/model\.\d+/cv([23])\.(\d)/cv[23]\.\d\.2/Conv$")
opset11Ops = {"Conv", "Sigmoid", "Relu", "Mul", "Add", "Concat", "Split", "Resize", "MaxPool", "Constant"}
imageSuffixes = {".jpg", ".jpeg", ".png", ".bmp"}


def heightWidth(size):
    return (int(size), int(size)) if np.isscalar(size) else (int(size[0]), int(size[1]))


def tidlBlob(frame, size, raw=False):
    padded, letter = letterbox(frame, *heightWidth(size))
    planes = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))[None]
    return (planes if raw else planes.astype(np.float32) / 255.0), letter


def attrs(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def headOutputs(model):
    found = {}
    for node in model.graph.node:
        match = headPattern.search(node.name) if node.op_type == "Conv" else None
        if match: found[(match.group(1), int(match.group(2)))] = node.output[0]
    if len(found) != 6: raise ValueError(f"YOLOv8 baş katmanları (cv2/cv3 son Conv) bulunamadı: {len(found)}/6 — Ultralytics YOLOv8 dışa aktarımı gerekli")
    return [found[("3", i)] for i in range(3)], [found[("2", i)] for i in range(3)]


def isFivePool(node):
    a = attrs(node)
    return (node.op_type == "MaxPool" and len(node.output) == 1 and list(a.get("kernel_shape", [])) == [5, 5]
            and list(a.get("strides", [1, 1])) == [1, 1] and list(a.get("pads", [0, 0, 0, 0])) == [2, 2, 2, 2]
            and list(a.get("dilations", [1, 1])) == [1, 1] and not a.get("ceil_mode", 0))


def splitMaxPools(model):
    nodes, count = [], 0
    for node in model.graph.node:
        if not isFivePool(node):
            nodes.append(node)
            continue
        middle = node.output[0] + "_3x3"
        nodes += [helper.make_node("MaxPool", [node.input[0]], [middle], name=node.name + "_a", kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1]),
                  helper.make_node("MaxPool", [middle], [node.output[0]], name=node.name + "_b", kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1])]
        count += 1
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    return count


def constantValue(node):
    a = node.attribute[0]
    return numpy_helper.to_array(a.t) if a.name == "value" else np.asarray(helper.get_attribute_value(a))


def toOpset11(model):
    unknown = sorted({n.op_type for n in model.graph.node} - opset11Ops)
    if unknown: raise ValueError(f"opset 11'e çevrilemeyen işlemler: {unknown} — modeli Ultralytics ile export(format='onnx', opset=11) yeniden dışa aktarın")
    values = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    values.update({n.output[0]: constantValue(n) for n in model.graph.node if n.op_type == "Constant"})
    empty, nodes = "tidl_empty", []
    for node in model.graph.node:
        if node.op_type == "Constant": continue
        if node.op_type == "Split" and len(node.input) > 1 and node.input[1]:
            node = helper.make_node("Split", [node.input[0]], list(node.output), name=node.name, axis=attrs(node).get("axis", 0),
                                    split=[int(v) for v in values[node.input[1]]])
        if node.op_type == "Resize":
            node = helper.make_node("Resize", [i or empty for i in node.input[:3]] + list(node.input[3:]), list(node.output), name=node.name, **attrs(node))
        nodes.append(node)
    used = {i for n in nodes for i in n.input}
    values[empty] = np.zeros(0, np.float32)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.initializer[:]
    model.graph.initializer.extend(numpy_helper.from_array(np.asarray(v), k) for k, v in values.items() if k in used)
    del model.graph.value_info[:]
    del model.opset_import[:]
    model.opset_import.append(helper.make_opsetid("", 11))
    model.ir_version = 6
    return model


def prototxt(cls, box, size, classes, confidence=0.1, nms=0.45, topK=200, keepTopK=100, width=None):
    lines = ['name: "yolo_v8"', "", "caffe_ssd {", '  name: "yolo_v8"', f"  in_width: {width or size}", f"  in_height: {size}", ""]
    lines += [f'  class_input: "{n}"' for n in cls] + [""] + [f'  box_input: "{n}"' for n in box] + [""]
    lines += [f'  head_param {{ input: "{n}" }}' for n in cls + box]
    lines += ["", "  detection_output_param {", f"    num_classes: {classes}", "    share_location: true", "    background_label_id: -1",
              f"    nms_param {{ nms_threshold: {nms} top_k: {topK} }}", "    code_type: CODE_TYPE_DIST2BBOX", f"    keep_top_k: {keepTopK}",
              f"    confidence_threshold: {confidence}", "  }", "  score_converter: SIGMOID", '  output: "detections"', "}"]
    return "\n".join(lines) + "\n"


def loadWithInput(source, height=None, width=None):
    model = onnx.load(str(source))
    dims = model.graph.input[0].type.tensor_type.shape.dim
    if height or width:
        if (height or dims[2].dim_value) % 32 or (width or dims[3].dim_value) % 32: raise ValueError("giriş yüksekliği ve genişliği 32'nin katı olmalı (YOLOv8 adımı)")
        if height: dims[2].dim_value = height
        if width: dims[3].dim_value = width
        del model.graph.value_info[:]
    return shape_inference.infer_shapes(model)


def headsOnly(model, cls, box):
    return onnx.utils.Extractor(model).extract_model([model.graph.input[0].name], cls + box)


def uint8Input(model):
    original = model.graph.input[0]
    floatName = original.name + "_f"
    for node in model.graph.node:
        node.input[:] = [floatName if i == original.name else i for i in node.input]
    model.graph.initializer.extend([numpy_helper.from_array(np.zeros((1, 3, 1, 1), np.float32), "tidl_preproc_bias"),
                                    numpy_helper.from_array(np.full((1, 3, 1, 1), 1.0 / 255.0, np.float32), "tidl_preproc_scale")])
    pre = [helper.make_node("Cast", [original.name], ["tidl_cast_in"], name="tidl_cast_in", to=onnx.TensorProto.FLOAT),
           helper.make_node("Add", ["tidl_cast_in", "tidl_preproc_bias"], ["tidl_scale_in"], name="tidl_preproc_add"),
           helper.make_node("Mul", ["tidl_scale_in", "tidl_preproc_scale"], [floatName], name="tidl_preproc_mul")]
    nodes = pre + list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    original.type.tensor_type.elem_type = onnx.TensorProto.UINT8
    del model.graph.value_info[:]
    return model


def prepare(source, target, height=None, width=None, uint8=False):
    model = loadWithInput(source, height, width)
    cls, box = headOutputs(model)
    dims = model.graph.input[0].type.tensor_type.shape.dim
    h, w = dims[2].dim_value, dims[3].dim_value
    model = headsOnly(model, cls, box)
    pools = splitMaxPools(model)
    model = toOpset11(model)
    if uint8: model = uint8Input(model)
    model = shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    shapes = {o.name: [d.dim_value for d in o.type.tensor_type.shape.dim] for o in model.graph.output}
    classes = shapes[cls[0]][1]
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(target / "model.onnx"))
    (target / "model.prototxt").write_text(prototxt(cls, box, h, classes, width=w), encoding="utf-8", newline="\n")
    info = {"source": Path(source).name, "size": h if h == w else [h, w], "classes": classes, "cls": cls, "box": box, "maxPools": pools, "opset": 11,
            "uint8": bool(uint8)}
    (target / "hazirlik.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return info


def frames(images, count=8):
    paths = sorted(p for p in Path(images).glob("*") if p.suffix.lower() in imageSuffixes)[:count] if images else []
    rng = np.random.default_rng(0)
    return [cv2.imread(str(p)) for p in paths] or [rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8) for _ in range(2)]


def verifyHeads(source, prepared, info, images=None, conf=0.25, nms=0.45):
    import onnxruntime as ort
    h, w = heightWidth(info["size"])
    ref = ort.InferenceSession(headsOnly(loadWithInput(source, h, w), info["cls"], info["box"]).SerializeToString(), providers=["CPUExecutionProvider"])
    got = ort.InferenceSession(str(prepared), providers=["CPUExecutionProvider"])
    refName, gotName = ref.get_inputs()[0].name, got.get_inputs()[0].name
    worst, boxDiff, counts = 0.0, 0.0, []
    for frame in frames(images):
        floatBlob, letter = tidlBlob(frame, (h, w))
        a = ref.run(None, {refName: floatBlob})
        b = got.run(None, {gotName: tidlBlob(frame, (h, w), info.get("uint8", False))[0]})
        worst = max([worst] + [float(np.abs(x - y).max()) for x, y in zip(a, b)])
        da = sorted(decodeHeads(a, h, letter, frame.shape[1], frame.shape[0], conf, nms))
        db = sorted(decodeHeads(b, h, letter, frame.shape[1], frame.shape[0], conf, nms))
        counts.append([len(da), len(db)])
        if len(da) == len(db) and da: boxDiff = max(boxDiff, float(np.abs(np.asarray(da) - np.asarray(db)).max()))
        elif len(da) != len(db): boxDiff = float("inf")
    return {"frames": len(counts), "maxHeadDiff": worst, "maxBoxDiffPx": boxDiff, "boxes": counts, "ok": worst < 1e-3 and boxDiff < 1.0}


def main(argv=None):
    parser = argparse.ArgumentParser(description="YOLOv8 ONNX -> TIDL derleme girdisi (T3 Gemstone O1, C7x): 6 baş çıkışında kes, 5x5 MaxPool -> 2 x 3x3, "
                                                 "opset 11, isteğe bağlı uint8 giriş; ONNX Runtime CPU ile kaynak modele eşdeğerliği doğrular")
    parser.add_argument("source", help="Ultralytics YOLOv8 ONNX (ör. model/kaynak/plaka_relu_yolov8n.onnx)")
    parser.add_argument("target", help="çıktı klasörü (ör. model/tespit)")
    parser.add_argument("--images", help="doğrulama görüntüleri klasörü (boşsa rastgele kareler)")
    parser.add_argument("--height", type=int, help="giriş yüksekliği (32'nin katı; ör. 288: 16:9 kamera için kare girişteki boş dolguyu atar)")
    parser.add_argument("--width", type=int, help="giriş genişliği (32'nin katı; ör. 512)")
    parser.add_argument("--uint8", action="store_true",
                        help="giriş uint8 + Cast/Add/Mul(1/255) (TI model zoo kalıbı): /255 ve float kopyası işlemciden C7x'e geçer")
    args = parser.parse_args(argv)
    info = prepare(Path(args.source), Path(args.target), args.height, args.width, args.uint8)
    info["verify"] = verifyHeads(Path(args.source), Path(args.target) / "model.onnx", info, args.images)
    print(json.dumps(info, indent=1, ensure_ascii=False))
    return 0 if info["verify"]["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
