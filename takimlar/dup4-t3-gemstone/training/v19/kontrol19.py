import hashlib
from pathlib import Path as P
import csv
dst=P('work19')
manifest=list(csv.DictReader(open('envanter.csv',encoding='utf-8-sig')))
train={r['dosya'] for r in manifest if r['split']=='train'}
hashes={r['sha256'] for r in manifest if r['split']!='train'}
hashes.update(hashlib.sha256(f.read_bytes()).hexdigest() for f in P('ek/images').glob('*.png'))
found=set();crops=0
with open('ornekler.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['Eğitim girdisi','Kaynak','Artırılmış örnek'])
 for p in sorted((dst/'images/train').glob('*')):
  name=p.stem.rsplit('_',1)[0]+p.suffix
  assert name in train
  found.add(name)
  digest=hashlib.sha256(p.read_bytes()).hexdigest()
  assert digest not in hashes
  crop=digest!=hashlib.sha256((P('veri/images/train')/name).read_bytes()).hexdigest()
  crops+=int(crop)
  w.writerow([p.name,name,int(crop)])
  for l in (dst/'labels/train'/p.with_suffix('.txt').name).read_text().splitlines():
   c,x,y,u,v=map(float,l.split())
   assert c in range(5) and min(u,v)>0 and min(x-u/2,y-v/2,1-x-u/2,1-y-v/2)>-1e-5
assert found==train
print(len(found),crops)
