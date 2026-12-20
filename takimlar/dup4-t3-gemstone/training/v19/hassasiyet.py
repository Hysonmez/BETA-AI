from kutu import *
with open('hassasiyet.csv','w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow(['Model','IoU','Doğru','Fazla','Kaçan'])
 for m in ['18','19']:
  data=json_oku('tek'+m+'.json')
  pairs=[(gt(k),d)for k,d in data.items() if '/test/' in posix(k)]
  assert len(pairs)==301
  for cutoff in (.5,.75,.9):
   tp=fp=fn=0
   for labels,ds in pairs:
    boxes=labels.copy()
    for a in sorted(ds,key=lambda v:-v['confidence']):
     x,i=max(((iou(a['bbox'],b),i) for i,(c,b) in enumerate(boxes) if c==a['name']),default=(0,None))
     if x>=cutoff:tp+=1;boxes.pop(i)
     else:fp+=1
    fn+=len(boxes)
   print(m,cutoff,tp,fp,fn)
   w.writerow([m,cutoff,tp,fp,fn])
