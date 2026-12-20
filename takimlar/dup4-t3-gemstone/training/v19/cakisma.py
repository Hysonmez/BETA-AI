from kutu import *
from yolo import resolve
raw=json_oku('tek19.json')
with open('cakisma.csv','w',newline='',encoding='utf-8-sig') as out:
 w=csv.writer(out);w.writerow(['Dosya','Önce','Sonra'])
 for group in ['veri/images/test','veri/images/val','ek/images','veri/images/train']:
  x=[]
  for f,d in raw.items():
   if not f.startswith(group):continue
   fixed=resolve(d,cv.imread(f).shape) if len(d)==2 else d
   if fixed!=d:print(f);w.writerow([f,score(gt(f),d),score(gt(f),fixed)])
   x.append(score(gt(f),fixed))
  print(group,[sum(c) for c in zip(*x)])
