import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import yaml
from onnx import helper, numpy_helper

teamRoot = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(teamRoot / "src"))
sys.path.insert(0, str(teamRoot / "training" / "test_seti"))

from plakaoku.ocr import decodePlateProbs, ocrBlob, softmax

defaultSource = teamRoot / "model" / "kaynak" / "okuma"


def plateConfig(folder):
    found = sorted(Path(folder).glob("*.yaml"))
    if not found: raise ValueError(f"{folder}: plaka yapılandırması (*.yaml) yok")
    cfg = yaml.safe_load(found[0].read_text(encoding="utf-8"))
    if cfg.get("image_color_mode", "rgb") != "rgb" or cfg.get("keep_aspect_ratio"):
        raise ValueError("yalnız RGB ve en-boy oranı korunmayan (keep_aspect_ratio: false) modeller destekleniyor")
    return {"alphabet": cfg["alphabet"], "pad": cfg["pad_char"], "slots": int(cfg["max_plate_slots"]), "size": [int(cfg["img_height"]), int(cfg["img_width"])]}


def onnxFile(folder):
    found = sorted(Path(folder).glob("*.onnx"))
    if len(found) != 1: raise ValueError(f"{folder}: tek bir .onnx bekleniyordu, {len(found)} var")
    return found[0]


def logitsOutput(model):
    final = next((n for n in model.graph.node if "plate" in n.output), None)
    if final is None or final.op_type != "Softmax": raise ValueError("'plate' çıkışını üreten son katman Softmax değil")
    logits = final.input[0]
    model = onnx.utils.Extractor(onnx.shape_inference.infer_shapes(model)).extract_model([model.graph.input[0].name], [logits])
    model.graph.output[0].name = "logits"
    for node in model.graph.node: node.output[:] = ["logits" if o == logits else o for o in node.output]
    return model


def fixedPlateOnly(model, height, width, slots, classes):
    dims = model.graph.input[0].type.tensor_type.shape.dim
    for dim, value in zip(dims, (1, height, width, 3)):
        dim.ClearField("dim_param")
        dim.dim_value = value
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model)
    model = onnx.utils.Extractor(model).extract_model([model.graph.input[0].name], ["plate"])
    out = model.graph.output[0].type.tensor_type.shape.dim
    for dim, value in zip(out, (1, slots, classes)):
        dim.ClearField("dim_param")
        dim.dim_value = value
    return model


def consumers(model, name):
    return [n for n in model.graph.node if name in n.input]


def chwUint8Input(model):
    graphInput = model.graph.input[0]
    cast = consumers(model, graphInput.name)
    if len(cast) != 1 or cast[0].op_type != "Cast": raise ValueError("girişten sonra tek bir Cast bekleniyordu")
    scale = consumers(model, cast[0].output[0])
    if len(scale) != 1 or scale[0].op_type != "Mul": raise ValueError("Cast'ten sonra ölçekleyen tek bir Mul bekleniyordu")
    inits = {i.name: i for i in model.graph.initializer}
    factor = next((numpy_helper.to_array(inits[i]) for i in scale[0].input if i in inits), None)
    if factor is None or factor.size != 1: raise ValueError("ölçek sabiti tek bir sayı olmalı")
    move = consumers(model, scale[0].output[0])
    if len(move) != 1 or move[0].op_type != "Transpose" or list(helper.get_attribute_value(move[0].attribute[0])) != [0, 3, 1, 2]:
        raise ValueError("ölçekten sonra NHWC→NCHW Transpose bekleniyordu")
    model.graph.initializer.extend([numpy_helper.from_array(np.zeros((1, 3, 1, 1), np.float32), "tidl_preproc_bias"),
                                    numpy_helper.from_array(np.full((1, 3, 1, 1), float(factor.reshape(-1)[0]), np.float32), "tidl_preproc_scale")])
    pre = [helper.make_node("Cast", [graphInput.name], ["tidl_cast_in"], name="tidl_cast_in", to=onnx.TensorProto.FLOAT),
           helper.make_node("Add", ["tidl_cast_in", "tidl_preproc_bias"], ["tidl_scale_in"], name="tidl_preproc_add"),
           helper.make_node("Mul", ["tidl_scale_in", "tidl_preproc_scale"], [move[0].output[0]], name="tidl_preproc_mul")]
    dropped = {id(cast[0]), id(scale[0]), id(move[0])}
    nodes = pre + [n for n in model.graph.node if id(n) not in dropped]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    dims = graphInput.type.tensor_type.shape.dim
    height, width = dims[1].dim_value, dims[2].dim_value
    for dim, value in zip(dims, (1, 3, height, width)): dim.dim_value = value
    del model.graph.value_info[:]
    return model


def attr(node, name, default=None):
    found = next((a for a in node.attribute if a.name == name), None)
    return helper.get_attribute_value(found) if found is not None else default


def isEdgePool(node):
    return (node.op_type == "MaxPool" and list(attr(node, "kernel_shape", [])) == [2, 2] and list(attr(node, "strides", [1, 1])) == [1, 1]
            and list(attr(node, "pads", [0, 0, 0, 0])) == [0, 0, 1, 1] and list(attr(node, "dilations", [1, 1])) == [1, 1]
            and not attr(node, "ceil_mode", 0) and len(node.output) == 1)


def shiftedMax(source, axis, size, prefix, inits):
    for key, value in ((f"{prefix}_body_s", [1]), (f"{prefix}_body_e", [size]), (f"{prefix}_edge_s", [size - 1]), (f"{prefix}_edge_e", [size]),
                       (f"{prefix}_axis", [axis])):
        inits.append(numpy_helper.from_array(np.array(value, np.int64), key))
    inits.append(numpy_helper.from_array(np.array(-1.0, np.float32), f"{prefix}_minus"))
    return [helper.make_node("Slice", [source, f"{prefix}_body_s", f"{prefix}_body_e", f"{prefix}_axis"], [f"{prefix}_body"], name=f"{prefix}_body"),
            helper.make_node("Slice", [source, f"{prefix}_edge_s", f"{prefix}_edge_e", f"{prefix}_axis"], [f"{prefix}_edge"], name=f"{prefix}_edge"),
            helper.make_node("Concat", [f"{prefix}_body", f"{prefix}_edge"], [f"{prefix}_next"], name=f"{prefix}_next", axis=axis - 4),
            helper.make_node("Mul", [source, f"{prefix}_minus"], [f"{prefix}_neg"], name=f"{prefix}_neg"),
            helper.make_node("Add", [f"{prefix}_next", f"{prefix}_neg"], [f"{prefix}_gain"], name=f"{prefix}_gain"),
            helper.make_node("Relu", [f"{prefix}_gain"], [f"{prefix}_up"], name=f"{prefix}_up"),
            helper.make_node("Add", [source, f"{prefix}_up"], [f"{prefix}_max"], name=f"{prefix}_max")]


def edgePoolsToMax(model):
    model = onnx.shape_inference.infer_shapes(model)
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(model.graph.value_info) + list(model.graph.input)}
    nodes, inits, swapped = [], [], 0
    for node in model.graph.node:
        if not isEdgePool(node):
            nodes.append(node)
            continue
        shape = shapes.get(node.input[0])
        if not shape or len(shape) != 4 or min(shape) <= 0: raise ValueError(f"{node.name}: giriş şekli bilinmiyor")
        prefix = f"tidl_pool{swapped}"
        wide = shiftedMax(node.input[0], 3, shape[3], prefix + "_w", inits)
        tall = shiftedMax(wide[-1].output[0], 2, shape[2], prefix + "_h", inits)
        tall[-1].output[0] = node.output[0]
        nodes += wide + tall
        swapped += 1
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend(inits)
    del model.graph.value_info[:]
    return onnx.shape_inference.infer_shapes(model, strict_mode=True), swapped


class GraphView:
    def __init__(self, model):
        self.model = model
        self.inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
        self.producer = {o: n for n in model.graph.node for o in n.output}
        self.users = {}
        for n in model.graph.node:
            for name in n.input: self.users.setdefault(name, []).append(n)

    def made(self, name, op, perm=None):
        n = self.producer.get(name)
        if n is None or n.op_type != op: raise ValueError(f"{name}: {op} bekleniyordu, {n.op_type if n else 'giriş'} var")
        if perm is not None and list(attr(n, "perm", [])) != perm: raise ValueError(f"{n.name}: perm {perm} bekleniyordu")
        return n

    def only(self, name, op, perm=None):
        users = self.users.get(name, [])
        if len(users) != 1 or users[0].op_type != op: raise ValueError(f"{name}: tek {op} tüketicisi bekleniyordu")
        if perm is not None and list(attr(users[0], "perm", [])) != perm: raise ValueError(f"{users[0].name}: perm {perm} bekleniyordu")
        return users[0]

    def constOf(self, node):
        found = [self.inits[i] for i in node.input if i in self.inits]
        if len(found) != 1: raise ValueError(f"{node.name}: tek sabit giriş bekleniyordu")
        return found[0]

    def variableOf(self, node):
        found = [i for i in node.input if i not in self.inits]
        if len(found) != 1: raise ValueError(f"{node.name}: tek değişken giriş bekleniyordu")
        return found[0]

    def headInput(self, transposed):
        add = self.made(self.made(transposed, "Transpose", [0, 2, 1, 3]).input[0], "Add")
        bias = self.constOf(add)
        return self.made(self.variableOf(add), "Reshape").input[0], bias


def splitHeads(prefix, source, bias, heads, width, nodes, inits, scale=None):
    inits.append(numpy_helper.from_array(bias.reshape(-1).astype(np.float32), f"{prefix}_bias"))
    nodes.append(helper.make_node("Add", [source, f"{prefix}_bias"], [f"{prefix}_b"], name=f"{prefix}_b"))
    last = f"{prefix}_b"
    if scale is not None:
        inits.append(numpy_helper.from_array(np.array(scale, np.float32).reshape(()), f"{prefix}_scale"))
        nodes.append(helper.make_node("Mul", [last, f"{prefix}_scale"], [f"{prefix}_s"], name=f"{prefix}_s"))
        last = f"{prefix}_s"
    inits.append(numpy_helper.from_array(np.full(heads, width, np.int64), f"{prefix}_split"))
    outs = [f"{prefix}_h{h}" for h in range(heads)]
    nodes.append(helper.make_node("Split", [last, f"{prefix}_split"], outs, name=f"{prefix}_split", axis=-1))
    return outs


def attentionTo3d(model):
    view = GraphView(onnx.shape_inference.infer_shapes(model))
    model = view.model
    nodes, inits, plans = [], [], {}
    for sm in [n for n in model.graph.node if n.op_type == "Softmax" and attr(n, "axis", -1) in (2, -2)]:
        flip = view.only(sm.output[0], "Transpose", [0, 1, 3, 2])
        scores = view.made(sm.input[0], "MatMul")
        mix = view.only(flip.output[0], "MatMul")
        if mix.input[0] != flip.output[0]: raise ValueError(f"{mix.name}: dikkat ağırlıkları ilk giriş olmalı")
        back = view.only(mix.output[0], "Transpose", [0, 2, 1, 3])
        merged = view.only(back.output[0], "Reshape")
        keys, keyBias = view.headInput(scores.input[0])
        values, valueBias = view.headInput(mix.input[1])
        heads, width = keyBias.shape
        prefix = f"tidl_att{len(plans)}"
        part = []
        k = splitHeads(prefix + "_k", keys, keyBias, heads, width, part, inits)
        v = splitHeads(prefix + "_v", values, valueBias, heads, width, part, inits)
        query = scores.input[1]
        if query in view.inits:
            fixed = view.inits[query]
            q = None
        else:
            scaled = view.made(view.made(query, "Transpose", [0, 2, 3, 1]).input[0], "Mul")
            queries = view.made(view.variableOf(scaled), "Add")
            queryBias = view.constOf(queries)
            source = view.made(view.variableOf(queries), "Reshape").input[0]
            q = splitHeads(prefix + "_q", source, queryBias, heads, width, part, inits, float(view.constOf(scaled).reshape(-1)[0]))
        outs = []
        for h in range(heads):
            head = f"{prefix}_{h}"
            if q is not None:
                part.append(helper.make_node("Transpose", [k[h]], [f"{head}_kt"], name=f"{head}_kt", perm=[0, 2, 1]))
                part.append(helper.make_node("MatMul", [q[h], f"{head}_kt"], [f"{head}_s"], name=f"{head}_s"))
            else:
                inits.append(numpy_helper.from_array(fixed[0, h].astype(np.float32), f"{head}_qc"))
                part.append(helper.make_node("MatMul", [k[h], f"{head}_qc"], [f"{head}_st"], name=f"{head}_st"))
                part.append(helper.make_node("Transpose", [f"{head}_st"], [f"{head}_s"], name=f"{head}_s", perm=[0, 2, 1]))
            part.append(helper.make_node("Softmax", [f"{head}_s"], [f"{head}_a"], name=f"{head}_a", axis=-1))
            part.append(helper.make_node("MatMul", [f"{head}_a", v[h]], [f"{head}_o"], name=f"{head}_o"))
            outs.append(f"{head}_o")
        part.append(helper.make_node("Concat", outs, [merged.output[0]], name=f"{prefix}_out", axis=-1))
        plans[merged.output[0]] = part
    if not plans: return model, 0
    for n in model.graph.node:
        if n.output[0] in plans: nodes += plans[n.output[0]]
        else: nodes.append(onnx.NodeProto.FromString(n.SerializeToString()))
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend(inits)
    del model.graph.value_info[:]
    return pruned(model), len(plans)


def patchDenseIntoConv(model):
    view = GraphView(onnx.shape_inference.infer_shapes(model))
    model = view.model
    flat = next((n for n in model.graph.node if n.op_type == "Transpose" and list(attr(n, "perm", [])) == [0, 2, 3, 1]), None)
    if flat is None: return model, 0
    conv = view.made(flat.input[0], "Conv")
    if len(conv.input) != 2 or attr(conv, "group", 1) != 1: raise ValueError(f"{conv.name}: sapmasız, grupsuz yama evrişimi bekleniyordu")
    reshape = view.only(flat.output[0], "Reshape")
    dense = view.only(reshape.output[0], "MatMul")
    add = view.made(next(u.output[0] for u in view.users[dense.output[0]]), "Add")
    sig = next(u for u in view.users[add.output[0]] if u.op_type == "Sigmoid")
    mul = next(u for u in view.users[add.output[0]] if u.op_type == "Mul" and sig.output[0] in u.input)
    if len(view.users[add.output[0]]) != 2: raise ValueError(f"{add.name}: yalnız SiLU tüketicisi bekleniyordu")
    kernel, weight, bias = view.inits[conv.input[1]], view.constOf(dense), view.constOf(add)
    if weight.shape != (kernel.shape[0], bias.shape[-1]): raise ValueError(f"{dense.name}: {weight.shape} ağırlık yama evrişimine uymuyor")
    fused = np.einsum("cj,cikl->jikl", weight.astype(np.float64), kernel.astype(np.float64)).astype(np.float32)
    prefix = "tidl_patchdense"
    attrs = {a.name: helper.get_attribute_value(a) for a in conv.attribute}
    n, c, h, w = [d.dim_value for d in next(v for v in model.graph.value_info if v.name == conv.output[0]).type.tensor_type.shape.dim]
    inits = [numpy_helper.from_array(fused, f"{prefix}_w"), numpy_helper.from_array(bias.reshape(-1).astype(np.float32), f"{prefix}_b"),
             numpy_helper.from_array(np.array([n, bias.size, h * w], np.int64), f"{prefix}_shape")]
    plan = [helper.make_node("Conv", [conv.input[0], f"{prefix}_w", f"{prefix}_b"], [f"{prefix}_conv"], name=f"{prefix}_conv", **attrs),
            helper.make_node("Sigmoid", [f"{prefix}_conv"], [f"{prefix}_sig"], name=f"{prefix}_sig"),
            helper.make_node("Mul", [f"{prefix}_conv", f"{prefix}_sig"], [f"{prefix}_silu"], name=f"{prefix}_silu"),
            helper.make_node("Reshape", [f"{prefix}_silu", f"{prefix}_shape"], [f"{prefix}_flat"], name=f"{prefix}_flat"),
            helper.make_node("Transpose", [f"{prefix}_flat"], [mul.output[0]], name=f"{prefix}_tokens", perm=[0, 2, 1])]
    gone = {conv.output[0], flat.output[0], reshape.output[0], dense.output[0], add.output[0], sig.output[0]}
    nodes = []
    for node in model.graph.node:
        if node.output[0] == mul.output[0]: nodes += plan
        elif node.output[0] not in gone: nodes.append(onnx.NodeProto.FromString(node.SerializeToString()))
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend(inits)
    del model.graph.value_info[:]
    return pruned(model), 1


def patchFlattenTo3d(model):
    view = GraphView(onnx.shape_inference.infer_shapes(model))
    model = view.model
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(model.graph.value_info) + list(model.graph.input)}
    swapped, nodes, inits = 0, [], []
    plans = {}
    for tr in [n for n in model.graph.node if n.op_type == "Transpose" and list(attr(n, "perm", [])) == [0, 2, 3, 1]]:
        users = view.users.get(tr.output[0], [])
        shape = shapes.get(tr.input[0])
        if len(users) != 1 or users[0].op_type != "Reshape" or not shape or len(shape) != 4: continue
        target = view.inits.get(users[0].input[1])
        n, c, h, w = shape
        if target is None or list(target.reshape(-1)[-2:]) != [h * w, c]: continue
        prefix = f"tidl_patch{swapped}"
        inits.append(numpy_helper.from_array(np.array([n, c, h * w], np.int64), f"{prefix}_shape"))
        plans[tr.output[0]] = [helper.make_node("Reshape", [tr.input[0], f"{prefix}_shape"], [f"{prefix}_flat"], name=f"{prefix}_flat"),
                               helper.make_node("Transpose", [f"{prefix}_flat"], [users[0].output[0]], name=f"{prefix}_tokens", perm=[0, 2, 1])]
        plans[users[0].output[0]] = []
        swapped += 1
    for n in model.graph.node:
        if n.output[0] in plans: nodes += plans[n.output[0]]
        else: nodes.append(onnx.NodeProto.FromString(n.SerializeToString()))
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend(inits)
    del model.graph.value_info[:]
    return pruned(model), swapped


def pruned(model):
    needed = {o.name for o in model.graph.output}
    keep = []
    for n in reversed(list(model.graph.node)):
        if any(o in needed for o in n.output):
            keep.append(onnx.NodeProto.FromString(n.SerializeToString()))
            needed.update(n.input)
    del model.graph.node[:]
    model.graph.node.extend(reversed(keep))
    used = {i for n in model.graph.node for i in n.input}
    kept = [onnx.TensorProto.FromString(i.SerializeToString()) for i in model.graph.initializer if i.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    return onnx.shape_inference.infer_shapes(model, strict_mode=True)


def simplified(model):
    from onnxsim import simplify
    model, ok = simplify(model)
    if not ok: raise ValueError("onnxsim sadeleştirmesi doğrulanamadı")
    return model


def prepare(source, target, logits=True):
    source, target = Path(source), Path(target)
    info = plateConfig(source)
    original = onnxFile(source)
    model = fixedPlateOnly(onnx.load(str(original)), *info["size"], info["slots"], len(info["alphabet"]))
    model, pools = edgePoolsToMax(simplified(chwUint8Input(model)))
    if logits: model = onnx.shape_inference.infer_shapes(logitsOutput(model), strict_mode=True)
    model, attentions = attentionTo3d(model)
    model, fusedPatch = patchDenseIntoConv(model)
    model, patches = patchFlattenTo3d(model)
    onnx.checker.check_model(model)
    target.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(target / "model.onnx"))
    ops = sorted({n.op_type for n in model.graph.node})
    info.update({"kind": "ocr", "source": original.name, "uint8": True, "layout": "NCHW",
                 "output": "logits" if logits else "plate", "nodes": len(model.graph.node), "ops": ops, "edgePoolsToMax": pools, "attentionTo3d": attentions, "patchDenseIntoConv": fusedPatch, "patchFlattenTo3d": patches,
                 "transposes4d": sum(1 for n in model.graph.node if n.op_type == "Transpose" and len(attr(n, "perm", [])) > 3)})
    (target / "hazirlik.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return info


def sampleCrops(images, count):
    if images:
        import cv2
        paths = sorted(p for p in Path(images).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:count]
        if not paths: raise ValueError(f"{images}: görüntü yok")
        return [cv2.imread(str(p)) for p in paths]
    from plaka import randomPlate, renderPlate
    rng = np.random.default_rng(0)
    return [renderPlate(randomPlate(rng), 0.5) for _ in range(count)]


def verify(source, target, images, count=200):
    import onnxruntime as ort
    info = json.loads((Path(target) / "hazirlik.json").read_text(encoding="utf-8"))
    ref = ort.InferenceSession(str(onnxFile(source)), providers=["CPUExecutionProvider"])
    got = ort.InferenceSession(str(Path(target) / "model.onnx"), providers=["CPUExecutionProvider"])
    crops = sampleCrops(images, count)
    worst, same = 0.0, 0
    height, width = info["size"]
    for roi in crops:
        blob = ocrBlob(roi, height, width)
        a = ref.run(["plate"], {"input": np.ascontiguousarray(blob.transpose(0, 2, 3, 1))})[0]
        b = got.run(None, {got.get_inputs()[0].name: blob})[0]
        if info["output"] == "logits": b = softmax(b)
        worst = max(worst, float(np.abs(a - b).max()))
        same += decodePlateProbs(a, info["alphabet"], info["pad"])[0] == decodePlateProbs(b, info["alphabet"], info["pad"])[0]
    return {"images": len(crops), "maxAbsDiff": worst, "samePlates": same, "ok": same == len(crops) and worst < 1e-4}


def main(argv=None):
    parser = argparse.ArgumentParser(description="fast-plate-ocr modelini TIDL derlemesine hazırlar: toplu iş 1, NCHW uint8 giriş (Cast + Add + Mul), yalnız "
                                                 "'plate' çıkışı, çıkış logit, kenar MaxPool yerine Slice + Concat + ReLU, dikkat blokları kafa başına 3B, "
                                                 "yama evrişimi + yoğun katman + SiLU tek evrişimde; ONNX Runtime CPU'da özgün modelle karşılaştırır")
    parser.add_argument("target", help="çıktı klasörü (ör. model/okuma)")
    parser.add_argument("--source", default=str(defaultSource), help="fast-plate-ocr model klasörü (.onnx + .yaml)")
    parser.add_argument("--probs", action="store_true", help="son Softmax modelde kalsın (varsayılan: çıkış logit, Softmax işlemcide; "
                                                                "TIDL 11_00_06_00'da son Softmax 16 bitte çıktıyı sıfırlıyor)")
    parser.add_argument("--images", default="", help="doğrulama için plaka kırpımları klasörü (boşsa kurmaca plakalar çizilir)")
    args = parser.parse_args(argv)
    info = prepare(args.source, args.target, not args.probs)
    report = verify(args.source, args.target, args.images)
    print(json.dumps({"prepared": info, "verify": report}, indent=1, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
