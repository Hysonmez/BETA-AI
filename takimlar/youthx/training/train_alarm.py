"""Fit a spatial multiple-instance alarm head on DINOv2 features."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

GRID = 28
LABELS = ['oil', 'discoloration', 'hole', 'scratch']


def targets(z, path):
    q=(torch.arange(GRID)+0.5)/GRID
    yy,xx=torch.meshgrid(q,q,indexing='ij')
    mask=torch.zeros((GRID,GRID,5),dtype=torch.bool)
    for line in z.read(path.replace('images/', 'labels/').replace('.jpg','.txt')).splitlines():
        c,x,y,w,h = map(float,line.split())
        inside=((xx-x).abs() <= max(1/GRID,w/2)) & ((yy-y).abs() <= max(1/GRID,h/2))
        mask[:,:,int(c)] |= inside
        mask[:,:,4] |= inside
    return mask.reshape(-1,5)


def train_head(features, mask, seed):
    torch.manual_seed(seed)
    head = nn.Sequential(nn.Dropout(.20),nn.Linear(768, 5))
    opt = torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.05)
    yes=mask.any(1)
    clean=torch.where(~yes[:,4])[0]
    pos=torch.where(yes[:,4])[0]
    freq=yes.float().sum(0).clamp_min(1)
    weights=(freq.max()/freq).sqrt()
    weights[4]=2
    for epoch in range(14):
        for idx in pos[torch.randperm(len(pos))].split(32):
            batch=torch.cat([idx, clean[torch.randperm(len(clean))[:5]]])
            y=mask[batch]
            out=head(features[batch])
            # A box is a positive bag. Do not assume all pixels in it are damaged.
            high=out.masked_fill(~y,-50).topk(4,dim=1).values
            score=(high*(high>-49)).sum(1)/(high>-49).sum(1).clamp_min(1)
            positive=F.softplus(-score)*yes[batch]*weights
            # Downweight unmarked areas of defective photos because labels can be incomplete.
            bg=out.masked_fill(y,-50).topk(10,dim=1).values
            hard=F.softplus(bg).mean(1)
            loss=positive.mean()+.35*hard[:-5].mean()+1.5*hard[-5:].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return head[1].eval()


def score(x, weight, bias):
    logits=F.linear(x,weight,bias)
    return logits.topk(4,dim=1).values.mean(1).sigmoid()


def evaluate(y,p):
    tp=int((p & y).sum())
    tn=int((~p & ~y).sum())
    return dict(tp=tp,tn=tn,fp=int((p & ~y).sum()),fn=int((~p & y).sum()),
                balanced_accuracy=round((tp/int(y.sum())+tn/int((~y).sum()))/2,4))


def main(args):
    torch.set_num_threads(4)
    paths=(args.emb/'images.txt').read_text().splitlines()
    feats=torch.from_numpy(np.concatenate([np.load(f) for f in sorted(args.emb.glob('*.npy'))]))
    split=np.array([p.split('/')[1] for p in paths])
    with ZipFile(args.archive) as z:
        masks=torch.stack([targets(z,p) for p in paths])
    x=feats[:,1:].float()
    del feats
    tr=split=='train'
    va=split=='val'
    te=split=='test'
    heads=[]
    train_x=x[tr]
    for seed in (42,43,44):
        heads.append(train_head(train_x,masks[tr],seed))
        print('head',seed,'ready',flush=True)
    weight=torch.stack([h.weight.detach() for h in heads]).mean(0)
    bias=torch.stack([h.bias.detach() for h in heads]).mean(0)
    truth=masks.any(1)[:,4]
    alarm=score(x,weight,bias)[:,4]
    # Choose threshold only on validation. Use midpoint between adjacent observed scores.
    scores=alarm[va].sort().values
    cutoffs=(scores[1:]+scores[:-1])/2
    t=max(cutoffs.tolist(),key=lambda t:(evaluate(truth[va],alarm[va]>=t)['balanced_accuracy'],-abs(t-.5)))
    report=dict(threshold=t,validation=evaluate(truth[va],alarm[va]>=t),
                validation_clean=alarm[va & ~truth.numpy()].tolist())
    args.output.mkdir(exist_ok=True,parents=True)
    np.savez(args.output/'alarm.npz',weight=weight.numpy(),bias=bias.numpy(),threshold=t)
    if args.test:
        report['test']=evaluate(truth[te],alarm[te]>=t)
    (args.output/'alarm.json').write_text(json.dumps(report,indent=2))
    print(report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    p.add_argument('emb',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--test',action='store_true')
    main(p.parse_args())
