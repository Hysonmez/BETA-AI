import csv,hashlib,math
from collections import Counter
from pathlib import Path
rows=list(csv.DictReader(open('envanter.csv',encoding='utf-8-sig')))
seen=set()
for row in rows:
 p=Path('veri/images',row['split'],row['dosya'])
 digest=hashlib.sha256(p.read_bytes()).hexdigest()
 assert digest==row['sha256'] and digest not in seen,p
 seen.add(digest)
 for line in Path('veri/labels',row['split'],p.stem+'.txt').read_text().splitlines():
  c,x,y,w,h=map(float,line.split())
  assert c in range(5) and w>0 and h>0 and min(x-w/2,y-h/2,1-x-w/2,1-y-h/2)>=-1e-5,p
print(Counter(r['split'] for r in rows))
t=[int(r['tekrar']) for r in rows if r['split']=='train']
print('Seçili',sum(x>0 for x in t),'Tur başına',sum(t))
