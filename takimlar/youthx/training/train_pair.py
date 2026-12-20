"""Two independent weakly supervised spatial heads on a frozen DINOv2-S encoder."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path("runs/dual")
GRID = 14
# Visual audit indices in the sorted archive, pinned by manifest checksum.
# Positive means visible dark spray paint. Thin pen lines, oil and folds are negatives.
PAINT = set(map(int, """
116 117 118 124 126 127 128 131 132 134 135 139 141 156 161 167 169 175 178 194
200 203 206 207 210 212 213 229 233 237 242 244 245 248 267 273 274 291 293 294 296
304 307 308 313 314 316 325 329 331 333 334 335 341 346 349 350 358 359 361 362 373 375 378 381 383 387 388 399
413 422 424 436 439 443 445 450 452 463 467 468 471 473 477 478 484 485 488 489 495 498
503 508 509 511 519 523 524 529 537 538 539 541 604
""".split()))
# No definite spray examples in the original test split. Reserve single round marks
# for a separate shape challenge. Never use them for fitting or threshold choice.
ROUND = {118,135,139,169,210,213,273,291,361,387,413,443,485,523,538}
OPENINGS = {22,23,33,55,66,68,72,76,85,91,96,98,106,115,219,280,282,303,305,365,390,423,472}
UNCLEAR = {79,114,176,216,226,245,348,363,367,376,430,441,472,250,360,520,521,522,533,215,259}


def dataset():
    manifest = ROOT/"emb/images.txt"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != "1d1b6f834198cfc5edd7c0f561da9be3fe2440c3139b59cfe750148145134be8":
        raise ValueError("Unexpected image order, re-audit labels")
    paths = manifest.read_text().splitlines()
    groups = np.array([p.split('/')[1] for p in paths],dtype="U10")
    masks = torch.zeros(len(paths),GRID,GRID,2,dtype=torch.bool)
    q = (torch.arange(GRID)+.5)/GRID
    yy,xx = torch.meshgrid(q,q,indexing='ij')
    with ZipFile("runs/YouthX750.zip") as z:
        for i,p in enumerate(paths):
            if i in UNCLEAR:
                groups[i] = "skip"
            elif i in ROUND:
                groups[i] = "round"
            raw = z.read(p.replace('images/','labels/').replace('.jpg','.txt'))
            for line in raw.splitlines():
                k,x,y,w,h = map(float,line.split())
                inside = ((xx-x).abs()<=max(w/2,1/GRID)) & ((yy-y).abs()<=max(h/2,1/GRID))
                if k==2 or i in OPENINGS:
                    masks[i,:,:,0] |= inside
                if i in PAINT:
                    masks[i,:,:,1] |= inside
    return paths,groups,masks.flatten(1,2)


def fit(features,mask,seed):
    torch.manual_seed(seed)
    layer = nn.Linear(768,2)
    opt = torch.optim.AdamW(layer.parameters(),lr=.002,weight_decay=.04)
    yes = mask.any(1)
    weights = ((1-yes.float().mean(0))/yes.float().mean(0)).sqrt()
    for epoch in range(15):
        for idx in torch.randperm(len(features)).split(32):
            inside = mask[idx]
            logits = layer(F.dropout(features[idx],.2))
            pos = logits.masked_fill(~inside,-50).topk(2,dim=1).values.mean(1)
            neg = logits.masked_fill(inside,-50).topk(4,dim=1).values.mean(1)
            loss = (F.softplus(-pos)*weights*yes[idx]+F.softplus(neg)*torch.where(yes[idx],.15,1.)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return layer.weight.detach(),layer.bias.detach()


def report(groups,y,p):
    result = {}
    for group in ('val','test','round'):
        idx = groups==group
        truth,pred = y[idx],p[idx]
        stats = dict(n=int(idx.sum()),exact=int((truth==pred).all(1).sum()))
        for k,label in enumerate(('hole','paint')):
            a,b = truth[:,k],pred[:,k]
            stats[label] = dict(tp=int((a&b).sum()),fp=int((~a&b).sum()),
                                fn=int((a&~b).sum()),tn=int((~a&~b).sum()))
        result[group] = stats
    return result


def main():
    torch.set_num_threads(4)
    paths,groups,mask = dataset()
    x = torch.from_numpy(np.concatenate([np.load(f) for f in sorted((ROOT/'emb').glob('*.npy'))]))[:,1:].float()
    assert x.shape == (len(paths),GRID*GRID,768)
    tr = groups=='train'
    y = mask.any(1).numpy()
    print("Training",tr.sum(),y[tr].sum(0),flush=True)
    # Choose class thresholds using only out-of-fold predictions from train.
    ids = np.flatnonzero(tr)
    oof = np.zeros((len(ids),2))
    for fold in range(5):
        held = np.arange(len(ids))%5==fold
        w,b = fit(x[ids[~held]],mask[ids[~held]],42+fold)
        oof[held] = F.linear(x[ids[held]],w,b).topk(2,1).values.mean(1).sigmoid().numpy()
    thresholds = []
    for k in range(2):
        t = y[ids,k]
        def objective(c):
            p = oof[:,k]>=c
            return (2*(t&p).sum()/(t.sum()+p.sum()),-abs(.5-c))
        thresholds.append(float(max(np.arange(.25,.76,.025),key=objective)))
    params = [fit(x[tr],mask[tr],seed) for seed in (42,43,44)]
    w,b = [torch.stack(parts).mean(0) for parts in zip(*params)]
    scores = F.linear(x,w,b).topk(2,1).values.mean(1).sigmoid().numpy()
    stats = report(groups,y,scores>=thresholds)
    print(thresholds,stats,flush=True)
    np.savez(ROOT/'pair.npz',weight=w.numpy(),bias=b.numpy())
    (ROOT/'pair.json').write_text(json.dumps(dict(thresholds=thresholds,grid=GRID,
        train=int(tr.sum()),positives=y[tr].sum(0).tolist(),metrics=stats),indent=2))


if __name__ == '__main__':
    import fabric_encoder
    fabric_encoder.GRID = GRID
    torch.set_num_threads(4)
    fabric_encoder.extract(Path("runs/YouthX750.zip"),Path("runs/dinov2-small"),ROOT/"emb")
    main()
