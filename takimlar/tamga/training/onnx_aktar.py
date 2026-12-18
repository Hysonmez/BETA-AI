"""Eğitilmiş ağırlığı TI lite dönüşümüyle ONNX'e aktarır (tools/train.py sonundaki adımın aynısı).
Kullanım (edgeai-mmdetection içinde): python onnx_aktar.py <config> <agirlik.pth> <cikti_klasoru>"""
import sys, os, os.path as osp, onnx
cfg_yol, agirlik, cikis = sys.argv[1:4]; os.makedirs(cikis, exist_ok=True)
from mmengine.config import Config
from mmdet.apis import init_detector
from mmdeploy.apis import torch2onnx
from edgeai_torchmodelopt import xmodelopt, xonnx
from mmdet.utils.model_optimization import get_replacement_dict
cfg = Config.fromfile(cfg_yol); cfg.work_dir = cikis
m = init_detector(cfg, None, device='cpu')
m = xmodelopt.surgery.v1.convert_to_lite_model(m, replacement_dict=get_replacement_dict(cfg.convert_to_lite_model.model_surgery, cfg))
import torch; sd = torch.load(agirlik, map_location='cpu')['state_dict']
eksik, fazla = m.load_state_dict(sd, strict=False); print('eksik', len(eksik), eksik[:3], '| fazla', len(fazla), fazla[:3])
m.eval()
yol = osp.join(cikis, 'model.onnx')
torch2onnx(img='../edgeai-mmdetection/demo/demo.jpg', work_dir=cikis, save_file=yol, model_cfg=cfg,
           deploy_cfg='../edgeai-mmdeploy/configs/mmdet/detection/detection_onnxruntime_static.py', torch_model=m, device='cpu')
xonnx.prune_layer_names(yol, yol, opset_version=17)
o = onnx.load(yol)
print('ONNX tamam:', yol, '| giriş', [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in o.graph.input],
      '| çıkış', [(x.name, [d.dim_value for d in x.type.tensor_type.shape.dim]) for x in o.graph.output])
