"""Export the binary decision score only. Input is resized RGB in [0,255]."""
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Dinov2Model


class Alarm(nn.Module):
    def __init__(self, model, params):
        super().__init__()
        self.model = model
        self.register_buffer('w',torch.tensor(params['weight'][4:5]))
        self.register_buffer('b',torch.tensor(params['bias'][4:5]))
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])

    def forward(self,x):
        h=self.model((x/255-self.mean)/self.std, output_hidden_states=True)
        feats=torch.cat((F.layer_norm(h.hidden_states[8],(384,)),h.last_hidden_state),dim=-1)
        scores=F.linear(feats[:,1:],self.w,self.b)
        return scores.topk(4,dim=1).values.mean(1).sigmoid()


if __name__=='__main__':
    path=Path(sys.argv[2])
    net=Dinov2Model.from_pretrained(sys.argv[1],local_files_only=True,attn_implementation='eager')
    alarm=Alarm(net,np.load(path/'alarm.npz')).eval()
    torch.set_num_threads(4)
    with torch.no_grad():
        torch.onnx.export(alarm,torch.zeros(1,3,392,392),str(path/'alarm.onnx'),
                          opset_version=17,input_names=['rgb'],output_names=['alarm_score'],dynamo=False)
