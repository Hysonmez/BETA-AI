"""Generate strip-level training examples and train a fully convolutional classifier."""
import numpy as np
from pathlib import Path
import sys
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from girdi import tensor

def frame(g,kind,extended=False):
    y=np.arange(192)[:,None,None]
    x=np.arange(160)[None,:,None]
    center=g.uniform(16,176)
    slope=g.uniform(-.16,.16)
    contour=center+slope*(x-80)+g.uniform(0,3)*np.sin(x*g.uniform(.025,.09))
    delta=y-contour
    bg=g.uniform(138,244)+g.uniform(-.15,.15)*x+g.uniform(-.08,.08)*y
    im=bg+g.normal(0,g.uniform(.1,4),(192,160,3))
    water=kind in ('blue','clear','mud','bright','foam')
    if kind=='blue':
        loss=np.array([1,g.uniform(.25,.7),g.uniform(.03,.25)])*g.uniform(24,155)
    elif kind in ('bright','foam'):
        loss=g.uniform(5,28)
    elif kind=='clear':
        loss=g.uniform(-6,19)+g.uniform(-2,2,3)
    elif kind=='mud':
        loss=np.array([.5,.72,1])*g.uniform(25,100)
    else:
        loss=g.uniform(10,90)
    if water or kind=='shadow':
        im-=(delta>=0)*loss
    if kind=='bright':
        im+=np.exp(-.5*(delta/g.uniform(.7,1.8))**2)*g.uniform(23,68)
    elif kind=='foam':
        im+=((delta<0)&(delta>-g.uniform(4,10)))*g.normal(25,17,im.shape)
    elif kind=='clear' or (water and g.random()<.52):
        im-=np.exp(-.5*(delta/g.uniform(.5,1.55))**2)*g.uniform(21,80)
    if kind=='band':
        radius=g.uniform(6,14) if extended else g.uniform(.7,7)
        im-=(abs(delta)<radius)*g.uniform(15,85)
    if g.random()<.35:
        im+=(abs(y-g.uniform(12,180))<g.uniform(1,6))*g.uniform(10,55)
    if g.random()<.35:
        im-=(y>=g.uniform(5,187))*g.uniform(10,42)
    target=np.exp(-.5*((np.arange(192)[:,None]-contour.reshape(10,16).mean(1)-.5)/1.45)**2)*water
    if g.random()<.25:
        i=int(g.integers(0,9))
        im[:,16*i:16*i+32]=g.uniform(45,230)
        target[:,i:i+2]=0
    if g.random()<.4:
        im[1:-1]=.25*im[:-2]+.5*im[1:-1]+.25*im[2:]
    return im.clip(0,255).astype('uint8'),target.astype('float32')[None]

def samples(n,seed,extended=False):
    rng=np.random.default_rng(seed)
    kinds=['blue','clear','shadow','blue','clear','band','mud','clear','empty','shadow']
    if extended:kinds+=['bright','foam']
    for i in range(n):
        rgb,y=frame(rng,kinds[i%len(kinds)],extended)
        yield tensor(rgb)[0],y

def train(n,epochs,path,extended=False,source=None):
    import torch
    from torch import nn
    torch.set_num_threads(4)
    torch.manual_seed(37)
    torch.use_deterministic_algorithms(True)
    x,y=[torch.tensor(np.stack(a)) for a in zip(*(source(n,371) if source else samples(n,371,extended)))]
    layers=[]
    for i,o in ((6,16),(16,16),(16,16),(16,16)):
        layers.extend([nn.Conv2d(i,o,3,padding=1),nn.ReLU()])
    model=nn.Sequential(*layers,nn.Conv2d(16,1,1))
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    print('Train',x.shape,sum(p.numel() for p in model.parameters()),flush=True)
    for epoch in range(epochs):
        if epoch==epochs-4:
            opt.param_groups[0]['lr']=.0008
        total=0
        for idx in torch.randperm(n).split(32):
            z=model(x[idx])
            loss=nn.functional.binary_cross_entropy_with_logits(z,y[idx],pos_weight=torch.tensor(18.))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total+=loss.item()*len(idx)
        print(epoch,round(total/n,6),flush=True)
        if epoch%3==2 or epoch==epochs-1:
            model.eval()
            with torch.no_grad():
                np.savez(path,**{k:v.numpy() for k,v in model.state_dict().items()},
                         x=x[:8].numpy(),out=model(x[:8]).numpy())
            model.train()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('target')
    p.add_argument('--n',type=int,default=1500)
    p.add_argument('--epochs',type=int,default=18)
    p.add_argument('--extended',action='store_true')
    a=p.parse_args()
    train(a.n,a.epochs,a.target,a.extended)
