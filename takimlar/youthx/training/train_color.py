"""Extend the two decisions with separate evidence for ink, dark spray and occlusion."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import json

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from train_pair import dataset, ROOT, GRID

OUT=Path("runs/color")
# Same sorted, checksum-verified archive as train_pair. Lines and coloured marks
# are positives in this revision. Ambiguous/faint examples stay out of scoring.
INK=set(map(int,"""
0 1 3 12 13 14 16 20 26 30 31 39 42 47 49 52 53 57 60 63 64 67 71 73 83 88 92 94
112 119 120 121 130 138 151 153 162 164 166 170 171 173 180 185 189 193
201 217 220 223 224 225 231 234 236 240 259 264 265 271 276 277 278 283 287 288 292 295 299
315 318 319 322 323 324 326 332 345 355 374 386 391 392 393 395 396 397
401 404 407 408 412 415 416 421 423 432 437 446 451 455 459 462 464 465 466 476 481 487 490 492 496 499
501 507 510 512 514 517 527 530 536 540 542 543 544 545 546 547 549 550 552 556 557 558 559 560 563 564 565 566 567 568 569 570 572 573 574 575 576 577 580 581 582 583 584 585 586 588 589 591 594 595 596 597 598 600 601 602 605
""".split()))
UNCERTAIN={8,24,27,44,51,54,61,77,84,87,108,133,136,137,140,148,174,179,181,182,227,238,239,241,253,254,260,263,269,284,306,320,338,343,354,366,371,379,385,389,409,417,419,425,429,440,448,458,483,493,494,497,500,506,515,528,531,534,551,553,554,555,561,571,578,579,587,590,592,593,599}
BLUE={0,1,3,12,13,26,53,57,67,73,83,88,92,94,542,543,544,545,546,547,550,557,558,565,567,569,572,573,576,577,580,581,582,583,584,585,586,588,591,597,598,600,601,602,605}


def labels():
    paths,groups,mask=dataset()
    full=torch.zeros(len(paths),196,4,dtype=torch.bool)
    full[:,:,:2]=mask
    with ZipFile('runs/YouthX750.zip') as z:
        q=(torch.arange(GRID)+.5)/GRID
        yy,xx=torch.meshgrid(q,q,indexing='ij')
        for i in INK:
            for line in z.read(paths[i].replace('images/','labels/').replace('.jpg','.txt')).splitlines():
                k,x,y,w,h=map(float,line.split())
                if k!=2:
                    full[i,:,2] |= (((xx-x).abs()<=max(w/2,1/GRID)) & ((yy-y).abs()<=max(h/2,1/GRID))).flatten()
    groups[list(UNCERTAIN)]='skip'
    return paths,groups,full


def augment(rgb,kind,rng):
    # Train-only photometric and occlusion augmentation on real fabric crops.
    # No image is saved. Mark regions in network coordinates.
    a=rgb.astype(np.float32)
    mask=np.zeros((196,196),np.float32)
    c=tuple(map(int,rng.integers(38,158,2)))
    angle=int(rng.integers(180))
    target=np.zeros((196,4),bool)
    if kind in ('object','shadow'):
        size=tuple(map(int,rng.integers(20,104,2)))
        if kind=='object':
            pts=cv2.boxPoints((c,size,angle)).astype(np.int32)
            cv2.fillConvexPoly(mask,pts,1.)
            shade=rng.uniform(6,62)+rng.normal(0,2,(196,196,1))
            # A raised object also casts a shadow.
            a*=1-.32*cv2.GaussianBlur(np.roll(mask,6,0),(0,0),4)[...,None]
            a=a*(1-mask[...,None])+shade*mask[...,None]
        else:
            cv2.ellipse(mask,c,size,angle,0,360,1.,-1)
            mask=cv2.GaussianBlur(mask,(0,0),float(rng.uniform(10,24)))
            a*=1-rng.uniform(.35,.85)*mask[...,None]
    else:
        if kind=='line':
            points=np.clip(np.cumsum(rng.integers(-28,29,(6,2)),axis=0)+c,8,188)
            cv2.polylines(mask,[points.astype(np.int32)],False,1.,int(rng.integers(1,5)))
            mask=cv2.GaussianBlur(mask,(3,3),.6)
        else:
            size=tuple(map(int,rng.integers(7,33,2)))
            cv2.ellipse(mask,c,size,angle,0,360,1.,-1)
            mask=cv2.GaussianBlur(mask,(0,0),float(rng.uniform(1.5,5)))
            mask=np.clip(mask*(1+rng.normal(0,.11,mask.shape)),0,1).astype(np.float32)
        if kind=='spray':
            ink=rng.uniform(.04,.35)
        else:
            ink=np.array([[.12,.24,.94],[.12,.35,.82],[.95,.1,.12],[.12,.83,.24],
                          [.62,.09,.79],[.04,.8,.87],[.95,.48,.08]])[rng.integers(7)]
        a*=1-mask[...,None]*rng.uniform(.48,1.)*(1-ink)
    if kind!='shadow':
        channel={'object':3,'spray':1,'line':2,'colour':2}[kind]
        target[:,channel]=cv2.resize(mask,(14,14),interpolation=cv2.INTER_AREA).ravel()>.025
    a*=rng.uniform(.82,1.09)*rng.uniform(.94,1.06,(1,1,3))
    return np.clip(a,0,255).astype(np.uint8),target


def extra(paths,groups):
    import fabric_encoder as encoder
    encoder.GRID=GRID
    net=encoder.model('runs/dinov2-small')
    rng=np.random.default_rng(458)
    clean=[152,255,256,272,312,330,353,418]
    assert all(groups[i]=='train' for i in clean)
    with ZipFile('runs/YouthX750.zip') as z:
        base=[np.asarray(Image.open(BytesIO(z.read(paths[i]))).convert('RGB').resize((256,256))) for i in clean]
    data,targets,features=[],[],[]
    for j in range(480):
        x,y=rng.integers(0,61,2)
        a=base[rng.integers(len(base))][y:y+196,x:x+196]
        kind=('line','colour','spray','object','shadow')[j%5]
        image,mask=augment(a,kind,rng)
        data.append(encoder.prepare(Image.fromarray(image)))
        targets.append(mask)
        if len(data)==6:
            features.append(encoder.encode(net,data)[:,1:].astype(np.float16))
            data=[]
    np.savez(OUT/'aug.npz',x=np.concatenate(features),y=np.stack(targets))


def fit(x,m,seed):
    torch.manual_seed(seed)
    head=nn.Linear(768,4)
    opt=torch.optim.AdamW(head.parameters(),lr=.0018,weight_decay=.05)
    yes=m.any(1)
    weights=((1-yes.float().mean(0))/yes.float().mean(0)).sqrt()
    for epoch in range(14):
        for ids in torch.randperm(len(x)).split(40):
            a=head(F.dropout(x[ids],.2))
            inside=m[ids]
            pos=a.masked_fill(~inside,-50).topk(2,1).values.mean(1)
            neg=a.masked_fill(inside,-50).topk(4,1).values.mean(1)
            # Dark paint, coloured ink and objects are hard negatives for holes.
            penalty=torch.where(yes[ids],.12,1.)
            penalty[:,0]+=1.2*(yes[ids,1:].any(1)&~yes[ids,0])
            loss=(F.softplus(-pos)*weights*yes[ids]+F.softplus(neg)*penalty).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return head.weight.detach(),head.bias.detach()


if __name__=='__main__':
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    paths,groups,mask=labels()
    if not (OUT/'aug.npz').exists():
        extra(paths,groups)
    raw=np.concatenate([np.load(p) for p in sorted((ROOT/'emb').glob('*.npy'))])[:,1:]
    ids=np.flatnonzero(groups=='train')
    with np.load(OUT/'aug.npz') as data:
        x=torch.from_numpy(np.concatenate([raw[ids],data['x']])).float()
        y=torch.cat([mask[ids],torch.from_numpy(data['y'])])
    print('real',len(ids),mask[ids].any(1).sum(0),'combined',len(y),y.any(1).sum(0),flush=True)
    params=[fit(x,y,s) for s in (42,43,44)]
    w,b=[torch.stack(parts).mean(0) for parts in zip(*params)]
    np.savez(OUT/'pair.npz',weight=w.numpy(),bias=b.numpy())
    (OUT/'pair.json').write_text(json.dumps(dict(grid=14,version=2,thresholds=[.425,.50],
        train=len(ids),augmentation=len(y)-len(ids),positives=mask[ids].any(1).sum(0).tolist()),indent=2))
    outputs=F.linear(torch.from_numpy(raw).float(),w,b).topk(2,dim=1).values.mean(1).sigmoid().numpy()
    for group in ('val','round'):
        ii=np.flatnonzero(groups==group)
        t=mask[ii].any(1).numpy()
        print(group,len(ii),t.sum(0))
        for i,a in zip(ii,outputs[ii]):
            if ((a>=np.array([.425,.50,.50,.55]))!=mask[i].any(0).numpy()).any():
                print(i,mask[i].any(0).numpy().astype(int),a.round(2))
