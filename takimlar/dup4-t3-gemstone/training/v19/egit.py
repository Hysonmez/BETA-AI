from pathlib import Path
from pathlib import Path as P
import shutil,random,os
from PIL import Image
os.environ['YOLO_OFFLINE']='true'
import torch
torch.set_num_threads(4)
from ultralytics import YOLO
import ultralytics.data.utils as du
du.check_font=lambda *a,**k:None
r=P('work19').resolve()
import csv
src=P('veri')
if r.exists():raise FileExistsError('Temiz çalışma klasörü gerekli')
for d in ['images','labels']:
 (r/d/'train').mkdir(parents=True)
 shutil.copytree(src/d/'val',r/d/'val')
for row in csv.DictReader(open('envanter.csv',encoding='utf-8-sig')):
 if row['split']!='train':continue
 p=P(row['dosya'])
 for i in range(int(row['tekrar'])):
  from rulman import sources,augment
  if p.stem in sources and i>=sources[p.stem]:
   augment(src,r,p,i)
   continue
  if i>0 and (p.name.startswith(('p08_ek72_circlip','p08_ek72_cover')) or (p.name in ['mavi.png','metal.png','ahsap.png','gri.png'] and i>=4)):
   from yakin import sample
   sample(src,r,p,i)
   continue
  for d,f in [('images',p),('labels',p.with_suffix('.txt'))]:
   shutil.copy(src/d/'train'/f,r/d/'train'/(p.stem+'_'+str(i)+f.suffix))
(r/'data.yaml').write_text((src/'data.yaml').read_text().replace('test: images/test',''))
net=YOLO('v18.pt')
from ultralytics.models.yolo.detect import DetectionTrainer
class Kayit(DetectionTrainer):
 def preprocess_batch(self,batch):
  with open('tur.csv','a',newline='') as log:
   csv.writer(log).writerows((self.epoch+1,P(f).name) for f in batch['im_file'])
  return super().preprocess_batch(batch)
P('tur.csv').write_text('tur,dosya\n')
net.train(trainer=Kayit,data=str(r/'data.yaml'),epochs=2,device='cpu',imgsz=320,workers=0,batch=16,freeze=15,seed=719,optimizer='AdamW',lr0=.000055,warmup_epochs=.5,warmup_bias_lr=.0001,mosaic=0,fliplr=.5,flipud=.35,scale=.12,degrees=4,translate=.07,plots=False,amp=False,project=str(P('runs19').resolve()),name='pilot')
shutil.copy(net.trainer.last,'v19.pt')
shutil.copy(net.trainer.save_dir/'results.csv','v19_egitim.csv')
YOLO('v19.pt').export(format='onnx',imgsz=320,opset=13,dynamic=False,simplify=False,nms=False)
