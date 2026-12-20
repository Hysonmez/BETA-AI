"""V1.5 backbones. Temporal reduction keeps the latest CNN cell intact."""
import torch
from torch import nn

NAMES={'gru96':32074,'cnn2':124910,'cnn4':489406}

class GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(10,96,batch_first=True)
        self.head=nn.Sequential(nn.Linear(96,10),nn.Softplus())
    def forward(self,x):
        return self.head(self.gru(x)[0][:,-1,:])

class Wave(nn.Module):
    def __init__(self,k,width):
        super().__init__()
        self.first=nn.Sequential(nn.Conv2d(8,24*k,(1,5),stride=(1,2)),nn.ReLU(),
            nn.Conv2d(24*k,32*k,(1,3)),nn.ReLU(),nn.Conv2d(32*k,32*k,(1,3)),nn.ReLU())
        self.last=nn.Sequential(nn.Conv2d(32*k,48*k,(4,4)),nn.ReLU(),nn.Conv2d(48*k,30,1))
        n=width//2-6
        weights=torch.zeros(n,4)
        for j in range(3):
            lo,hi=(n-1)*j//3,(n-1)*(j+1)//3
            weights[lo:hi,j]=1/(hi-lo)
        weights[-1,-1]=1
        self.register_buffer('pool',weights)
    def forward(self,x):
        z=self.first(x)
        z=torch.matmul(z,self.pool)
        return self.last(z).flatten(1)

def build(name,width):
    if width not in (20,40,80) or name not in NAMES:
        raise ValueError('experiment')
    net=GRU() if name=='gru96' else Wave(int(name[-1]),width)
    if sum(p.numel() for p in net.parameters())!=NAMES[name]:
        raise RuntimeError('parameter count')
    return net
