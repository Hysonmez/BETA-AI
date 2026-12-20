# tasia: AI4Mars ön-eğitimli MobileNetV2-UNet'i kendi arazi fotoğraflarımızla ince ayar
import glob, os, random, time, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
import segmentation_models_pytorch as smp
torch.set_num_threads(2); random.seed(0); np.random.seed(0); torch.manual_seed(0)
S=256; M=np.array([0.485,0.456,0.406],np.float32); SD=np.array([0.229,0.224,0.225],np.float32)
veri=sys.argv[1]; init=sys.argv[2]; epok=int(sys.argv[3]); cikti=sys.argv[4]
X,Y=[],[]
for p in sorted(glob.glob(f'{veri}/images/*.jpg')):
    X.append(np.array(Image.open(p).convert('RGB'))); Y.append(np.array(Image.open(p.replace('images','masks').replace('.jpg','.png'))))
print('ornek',len(X))
def ornek(x,y):
    h,w=y.shape; s=random.uniform(0.7,1.0); ch,cw=int(h*s),int(w*s); y0=random.randint(0,h-ch); x0=random.randint(0,w-cw)
    x=x[y0:y0+ch,x0:x0+cw]; y=y[y0:y0+ch,x0:x0+cw]
    if random.random()<0.5: x,y=x[:,::-1],y[:,::-1]
    x=np.array(Image.fromarray(np.ascontiguousarray(x)).resize((S,S),Image.BILINEAR),np.float32)
    y=np.array(Image.fromarray(np.ascontiguousarray(y)).resize((S,S),Image.NEAREST),np.int64)
    x=np.clip(x*random.uniform(0.75,1.25)+random.uniform(-20,20),0,255)
    if random.random()<0.3: x=np.clip(x*np.random.uniform(0.9,1.1,3),0,255)
    return ((x/255-M)/SD).transpose(2,0,1).astype(np.float32), y
model=smp.Unet('mobilenet_v2',encoder_weights=None,classes=3)
model.load_state_dict(torch.load(init,map_location='cpu'))
opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epok)
ce=nn.CrossEntropyLoss(weight=torch.tensor([1.0,1.5,2.0]),ignore_index=255)
def dice(lg,y):
    p=lg.softmax(1); k=(y!=255).unsqueeze(1); yy=F.one_hot(y.clamp(0,2),3).permute(0,3,1,2)
    i=(p*yy*k).sum((0,2,3)); u=(p*k).sum((0,2,3))+(yy*k).sum((0,2,3)); return 1-((2*i+1)/(u+1)).mean()
bs=8
for ep in range(epok):
    model.train(); t=time.time(); idx=list(range(len(X))); random.shuffle(idx); tot=0
    for b in range(0,len(idx)-bs+1,bs):
        xb,yb=zip(*[ornek(X[i],Y[i]) for i in idx[b:b+bs]])
        xb=torch.from_numpy(np.stack(xb)); yb=torch.from_numpy(np.stack(yb))
        opt.zero_grad(); lg=model(xb); l=ce(lg,yb)+dice(lg,yb); l.backward(); opt.step(); tot+=l.item()
    sch.step(); print(f'ep {ep+1}/{epok} kayip {tot:.3f} {time.time()-t:.1f}s',flush=True)
os.makedirs(cikti,exist_ok=True); torch.save(model.state_dict(),f'{cikti}/best.pt')
model.eval(); torch.onnx.export(model,torch.zeros(1,3,S,S),f'{cikti}/model.onnx',opset_version=11,input_names=['input'],output_names=['logits'],dynamo=False)
print('bitti')
