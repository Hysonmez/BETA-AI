"""Export the SELECTED checkpoint to ONNX + TIDL meta-arch prototxt at 640x640 (train container).

    cd /work/edgeai-tensorlab/edgeai-mmdetection
    T=/repo/takimlar/devregoz
    python3 $T/training/export_onnx.py --config $T/training/devregoz_tiny_lite.py \
        --checkpoint /veri/v1/best.pth --manifest $T/model/manifest.json \
        --ornek /veri/coco-v1/val/<any>.jpg --cikti /veri/export-v1

Mirrors the export block of TI tools/train.py (r11.0, L228-266): lite model surgery v1, MMDeploy
torch2onnx with a static deploy config, layer-name pruning, save_model_proto with outputs
['dets', 'labels']. Thresholds are taken from the manifest for BOTH the ONNX post-processing and
the prototxt.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prototxt  # noqa: E402

TI_DEPLOY = "/work/edgeai-tensorlab/edgeai-mmdeploy/configs/mmdet/detection/detection_onnxruntime_static.py"


def deploy_config(path: Path, th: dict, size: int) -> None:
    path.write_text(
        f"_base_ = ['{TI_DEPLOY}']\n"
        f"onnx_config = dict(input_shape=({size}, {size}), output_names=['dets', 'labels'])\n"
        "codebase_config = dict(post_processing=dict("
        f"score_threshold={th['eval_conf']}, iou_threshold={th['nms_iou']}, "
        f"max_output_boxes_per_class={th['max_det']}, pre_top_k=5000, keep_top_k={th['max_det']}))\n",
        encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--ornek", required=True, help="any 720x720 training/val image used for tracing")
    ap.add_argument("--cikti", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cikti.exists():
        raise SystemExit(f"HATA: {a.cikti} zaten var")
    man = json.loads(a.manifest.read_text(encoding="utf-8"))
    th, size = man["thresholds"], man["input"]["size"]

    import onnx
    import torch
    from edgeai_torchmodelopt import xmodelopt, xonnx
    from mmdeploy.apis import torch2onnx
    from mmdeploy.utils import save_model_proto
    from mmdet.utils.model_optimization import get_replacement_dict
    from mmengine.config import Config
    from mmengine.runner import Runner, load_checkpoint

    a.cikti.mkdir(parents=True)
    cfg = Config.fromfile(a.config)
    cfg.work_dir = str(a.cikti / "work")
    cfg.load_from = None
    runner = Runner.from_cfg(cfg)
    model = runner.model
    surgery = cfg.get("convert_to_lite_model", {}).get("model_surgery", 0)
    if surgery != 1:
        raise SystemExit(f"HATA: model_surgery {surgery} beklenmiyor (tiny-lite = 1)")
    model = xmodelopt.surgery.v1.convert_to_lite_model(model, replacement_dict=get_replacement_dict(1, cfg))
    load_checkpoint(model, a.checkpoint, map_location="cpu", strict=True)
    model.eval()
    deploy = a.cikti / "deploy_static.py"
    deploy_config(deploy, th, size)
    onnx_path = a.cikti / "model.onnx"
    torch2onnx(img=a.ornek, work_dir=str(a.cikti), save_file=str(onnx_path), model_cfg=cfg,
               deploy_cfg=str(deploy), torch_model=model)
    xonnx.prune_layer_names(str(onnx_path), str(onnx_path), opset_version=17)
    graph = onnx.load(str(onnx_path))
    onnx.checker.check_model(graph)
    feature_names = [node.name for node in graph.graph.output[2:]]
    shape = [[d.dim_value for d in i.type.tensor_type.shape.dim] for i in graph.graph.input][0]
    save_model_proto(cfg, model, graph, torch.randn(*shape), str(onnx_path),
                     feature_names=feature_names, output_names=["dets", "labels"])
    proto = onnx_path.with_suffix(".prototxt")
    proto.write_text(prototxt.apply(proto.read_text(encoding="utf-8"), th), encoding="utf-8")
    io = {"inputs": [(i.name, shape) for i in graph.graph.input],
          "outputs": [o.name for o in graph.graph.output], "thresholds": th, "checkpoint": a.checkpoint}
    (a.cikti / "export_info.json").write_text(json.dumps(io, indent=2), encoding="utf-8")
    print(json.dumps(io, indent=2))
    if shape != [1, 3, size, size] or io["outputs"][:2] != ["dets", "labels"]:
        raise SystemExit("HATA: export sözleşmesi tutmadı (giriş 1x3x640x640, çıkış dets/labels)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
