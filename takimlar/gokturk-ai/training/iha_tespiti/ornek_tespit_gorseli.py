"""README'deki docs/yolo_ornekler.jpg görselini test setinden üretir (gokturk-ai klasöründe çalıştırın)."""
import glob, sys, numpy as np, onnxruntime as ort
from PIL import Image
sys.path.insert(0,'src'); from iha_tespit import detect
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patches as pa
s=ort.InferenceSession('model/iha_yolov8n.onnx',providers=['CPUExecutionProvider'])
# kural: her koşunun ilk etiketli karesi, ilk 4 koşu (seçim yok)
sec,seen=[],set()
for f in sorted(glob.glob('test-seti/etiketler/*.txt')):
    run=f.split('/')[-1].split('_')[0]
    if run in seen: continue
    L=[l.split() for l in open(f) if l.strip()]
    if L: sec.append((f,L)); seen.add(run)
    if len(sec)==4: break
fig,axs=plt.subplots(2,4,figsize=(14,5.4),dpi=130,gridspec_kw={'height_ratios':[1.0,0.62]})
TP=FP=FN=0
for j,(f,L) in enumerate(sec):
    ip=f.replace('etiketler','goruntuler').replace('.txt','.jpg'); im=Image.open(ip).convert('RGB'); W,H=im.size
    det=detect(s,im,conf=0.2)
    gt=[((float(c)-float(w)/2)*W,(float(y)-float(h)/2)*H,(float(c)+float(w)/2)*W,(float(y)+float(h)/2)*H) for _,c,y,w,h in L]
    a=axs[0,j]; a.imshow(im); a.set_axis_off()
    for x0,y0,x1,y1 in gt: a.add_patch(pa.Rectangle((x0-3,y0-3),x1-x0+6,y1-y0+6,fill=False,ec='#ffffff',lw=1.6,ls='--'))
    for x0,y0,x1,y1,sc in det:
        a.add_patch(pa.Rectangle((x0,y0),x1-x0,y1-y0,fill=False,ec='#f47230',lw=1.8))
        a.text(x0,y0-4,f'iha {sc:.2f}',color='white',fontsize=7,bbox=dict(fc='#f47230',ec='none',pad=1))
    a.set_title(ip.split('/')[-1],fontsize=8,color='#444')
    # yakınlaştırma: ilk gerçek kutu çevresi
    x0,y0,x1,y1=gt[0]; cx,cy=(x0+x1)/2,(y0+y1)/2; r=max(40,(x1-x0)*2.2)
    b=axs[1,j]; b.imshow(im); hx,hy=r*1.6,r; cx=min(max(cx,hx),W-hx); cy=min(max(cy,hy),H-hy); b.set_xlim(cx-hx,cx+hx); b.set_ylim(cy+hy,cy-hy); b.set_axis_off()
    for g in gt: b.add_patch(pa.Rectangle((g[0]-2,g[1]-2),g[2]-g[0]+4,g[3]-g[1]+4,fill=False,ec='#ffffff',lw=1.2,ls='--'))
    for x0_,y0_,x1_,y1_,sc in det: b.add_patch(pa.Rectangle((x0_,y0_),x1_-x0_,y1_-y0_,fill=False,ec='#f47230',lw=2))
    b.set_title('yakın plan',fontsize=7,color='#666')
    print(ip, 'gt',len(gt),'tespit',[d[-1] for d in det])
fig.text(0.01,0.01,'Kesik beyaz: gerçek kutu · turuncu: YOLOv8n tahmini (güven ≥ 0,2, NMS 0,5). Test setinden, her koşunun ilk etiketli karesi; kare seçimi yapılmadı.',fontsize=8,color='#444')
fig.tight_layout(rect=(0,0.03,1,1),h_pad=0.6); fig.savefig('docs/yolo_ornekler.jpg',pil_kwargs={'quality':85})
