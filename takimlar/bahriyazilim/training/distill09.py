"""Optional feedforward student. The GRU teacher stays on CPU."""
from pathlib import Path
import copy,json,numpy as np,torch,onnx
from torch import nn
from training.task_fit import examples,starts
from src.predict09 import Forecast
from src.task import encode

def split(x):
    return np.maximum(np.concatenate([x,-x],axis=-1),0)

def dataset(i,teacher):
    d=examples(i)
    n=len(d['y']) if i<3 else starts(d)[245]+10
    X=split(d['x'][:n])
    y=np.concatenate([teacher(g)[0]['gru'] for g in np.array_split(d['history'][:n],32)])
    return X,y/d['scale'][:n],d['y'][:n]/d['scale'][:n]
def pack(x):
    return np.broadcast_to(x[:,:,None,None]*16,(*x.shape,4,4)).copy()
def main():
    torch.set_num_threads(3)
    torch.manual_seed(29009)
    torch.use_deterministic_algorithms(True)
    teacher=Forecast(['gru'])
    X,T,Y=[torch.from_numpy(np.concatenate(z)) for z in zip(*[dataset(i,teacher) for i in range(3)])]
    V,U,_=[torch.from_numpy(x) for x in dataset(3,teacher)]
    net=nn.Sequential(nn.Linear(188,96),nn.ReLU(),nn.Linear(96,48),nn.ReLU(),nn.Linear(48,10))
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,32)
    curve=[]
    def loss(a,b):
        return nn.functional.smooth_l1_loss(a,b,beta=.12)
    for ep in range(32):
        for idx in torch.randperm(len(X)).split(512):
            p=nn.functional.softplus(net(X[idx]))
            t=T[idx]
            error=.7*loss(p,t)+.15*loss(p,Y[idx])+.3*loss(p-p[:,:1],t-t[:,:1])
            opt.zero_grad();error.backward();opt.step()
        sch.step()
        with torch.no_grad():
            e=float((nn.functional.softplus(net(V))-U).abs().mean())
        if not curve or e<min(curve):best=copy.deepcopy(net.state_dict())
        curve.append(e)
    net.load_state_dict(best)
    conv=nn.Sequential(nn.Conv2d(188,96,1),nn.ReLU(),nn.Conv2d(96,48,1),nn.ReLU(),nn.Conv2d(48,12,1))
    with torch.no_grad():
        z=net(X).numpy()
        lo,hi=np.percentile(z,[.01,99.99])
        lo,hi=float(np.floor(lo*2)/2),float(np.ceil(hi*2)/2)
        for i in (0,2,4):
            n=len(net[i].bias)
            conv[i].weight.zero_()
            conv[i].weight[:n].copy_(net[i].weight[:,:,None,None]/(16 if i==0 else 1))
            conv[i].bias[:n].copy_(net[i].bias)
        conv[4].bias[-2:]=torch.tensor([lo,hi])
        inp=torch.from_numpy(pack(V[:128].numpy()))
        torch.testing.assert_close(conv(inp)[:,:10,0,0],net(V[:128]),rtol=1e-5,atol=1e-5)
    f='model/student09.onnx'
    torch.onnx.export(conv.eval(),inp[:1],f,dynamo=False,opset_version=13,input_names=['x'],output_names=['scores'])
    onnx.save(onnx.shape_inference.infer_shapes(onnx.load(f)),f)
    onnx.checker.check_model(f)
    ranks=[X.numpy().max(1),z.max(1),z.min(1),z.std(1)]
    indices=np.concatenate([r.argsort()[np.linspace(0,len(r)-1,24).astype(int)] for r in ranks])
    np.save('run/student-cal.npy',pack(X[indices].numpy()))
    np.save('run/student-val.npy',inp.numpy())
    Path('docs/distill09.json').write_text(json.dumps(dict(validation_mae=curve,epoch=curve.index(min(curve))+1,
        train=len(X),range=[lo,hi],calibration=len(indices),parameters=sum(p.numel() for p in net.parameters())),indent=2)+'\n')
if __name__=='__main__':main()
