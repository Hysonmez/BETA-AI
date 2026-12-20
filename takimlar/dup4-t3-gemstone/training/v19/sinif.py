from pathlib import Path as P
import csv,json
from kutu import *
with open('siniflar.csv','w',newline='',encoding='utf-8-sig') as out,open('hatalar.csv','w',newline='',encoding='utf-8-sig') as log:
 w=csv.writer(out);z=csv.writer(log)
 w.writerow(['Akış','Sürüm','Grup','Sınıf','Doğru','Fazla','Kaçan','F1'])
 z.writerow(['Akış','Sürüm','Dosya','Sınıf','Fazla','Kaçan'])
 for mode in ['tek','sonuc']:
  for m in ['18','19']:
   ds=json_oku(mode+m+'.json')
   for g,prefix in [('Test','veri/images/test/'),('Doğrulama','veri/images/val/'),('Ek','ek/images/'),('Son eğitim','veri/images/train/son_')]:
    a=[(f,gt(f),d if mode=='tek' else d['accepted']) for f,d in ds.items() if f.startswith(prefix)]
    assert len(a)=={'Test':301,'Doğrulama':172,'Ek':6,'Son eğitim':11}[g]
    for k,name in zip(names+['*'],tr+['Tümü']):
     sums=[0,0,0]
     for f,labels,preds in a:
      v=score([b for b in labels if k in (b[0],'*')],[d for d in preds if k in (d['name'],'*')])
      sums=[x+y for x,y in zip(sums,v)]
      if k!='*' and any(v[1:]):z.writerow([mode,m,f,name,*v[1:]])
     t,b,c=sums;den=2*t+b+c
     w.writerow([mode,m,g,name,*sums,round(2*t/den,5) if den else ''])
