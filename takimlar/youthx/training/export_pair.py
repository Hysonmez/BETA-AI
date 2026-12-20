"""Export two per-patch logits maps. Input is 196x196 RGB in [0,255]."""
import numpy as np
import torch
from torch.nn import functional as F
from transformers import Dinov2Model
from onnxruntime.quantization import quantize_dynamic, QuantType
from train_pair import ROOT,GRID


class Pair(torch.nn.Module):
    def __init__(self,model,params):
        super().__init__()
        self.model = model
        self.register_buffer('w',torch.tensor(params['weight']))
        self.register_buffer('b',torch.tensor(params['bias']))
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])

    def forward(self,x):
        h=self.model((x/255-self.mean)/self.std,output_hidden_states=True)
        feat=torch.cat((F.layer_norm(h.hidden_states[8],(384,)),h.last_hidden_state),dim=-1)
        return F.linear(feat[:,1:],self.w,self.b).reshape(GRID,GRID,-1)


if __name__=='__main__':
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=ROOT)
    ROOT = parser.parse_args().root
    torch.set_num_threads(4)
    net=Dinov2Model.from_pretrained('runs/dinov2-small',local_files_only=True,attn_implementation='eager')
    with np.load(ROOT/'pair.npz') as params:
        pair=Pair(net,params).eval()
    with torch.no_grad():
        torch.onnx.export(pair,torch.zeros(1,3,GRID*14,GRID*14),str(ROOT/'pair.onnx'),
                          opset_version=17,input_names=['rgb'],output_names=['logits'],dynamo=False)
    quantize_dynamic(str(ROOT/'pair.onnx'),str(ROOT/'pair-int8.onnx'),
                     op_types_to_quantize=['MatMul'],per_channel=True,weight_type=QuantType.QInt8)
