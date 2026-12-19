"""Train two small sequence models using the exact same histories and loss."""
from pathlib import Path
import numpy as np, torch, onnx, onnxruntime as ort, json, copy
from torch import nn
from src.features09 import features
from training.task_fit import examples, starts

class Temporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(*[layer for i in range(4) for layer in
           (nn.ConstantPad1d((2*2**i,0),0),nn.Conv1d(10 if i==0 else 24,24,3,dilation=2**i),nn.ReLU())])
        self.head=nn.Sequential(nn.Linear(24,10),nn.Softplus())
    def forward(self,x):
        return self.head(self.layers(x.transpose(1,2))[:,:,-1])

class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(10,24,batch_first=True)
        self.head=nn.Sequential(nn.Linear(24,10),nn.Softplus())
    def forward(self,x):
        return self.head(self.gru(x)[0][:,-1,:])

def data(i):
    d=examples(i)
    x,s=features(d['history'])
    limit=starts(d)[len(starts(d))//2-1]+10 if i==3 else len(x)
    return torch.from_numpy(x[:limit]),torch.from_numpy((d['y']/s)[:limit])

def main():
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    X,Y=[torch.cat(z) for z in zip(*map(data,range(3)))]
    V,Z=data(3)
    logs={}
    for typ,name in [(Temporal,'tcn'),(Memory,'gru')]:
        torch.manual_seed(31409)
        net=typ()
        opt=torch.optim.AdamW(net.parameters(),lr=.004)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,18)
        curve=[]
        for ep in range(18):
            net.train()
            for b in torch.randperm(len(X)).split(768):
                y=net(X[b])
                loss=nn.functional.smooth_l1_loss(y,Y[b],beta=.25,reduction='none')
                opt.zero_grad()
                (loss.mean()+loss[:,:2].mean()).backward()
                opt.step()
            sch.step()
            net.eval()
            with torch.no_grad():
                err=float((torch.cat([net(v) for v in V.split(1024)])-Z).abs().mean())
            if not curve or err<min(curve):best=copy.deepcopy(net.state_dict())
            curve.append(err)
            print(name,ep+1,err,flush=True)
        net.load_state_dict(best)
        f=f'model/{name}09.onnx'
        torch.onnx.export(net,V[:1],f,dynamo=False,opset_version=13,input_names=['x'],output_names=['speed'],
                          dynamic_axes={'x':{0:'batch'},'speed':{0:'batch'}})
        onnx.checker.check_model(f)
        out=ort.InferenceSession(f,providers=['CPUExecutionProvider']).run(None,{'x':V[:256].numpy()})[0]
        with torch.no_grad():np.testing.assert_allclose(out,net(V[:256]).numpy(),atol=2e-5,rtol=2e-5)
        logs[name]=dict(n=len(X),val=len(V),curve=curve,best=curve.index(min(curve))+1,parameters=sum(t.numel() for t in net.parameters()))
        Path('docs/fit09.json').write_text(json.dumps(logs,indent=2)+'\n')
if __name__=='__main__':main()
