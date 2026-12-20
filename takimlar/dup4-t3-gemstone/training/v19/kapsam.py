import csv,collections,hashlib
from pathlib import Path as P
rows=list(csv.DictReader(open('envanter.csv',encoding='utf-8-sig')))
expected={r['dosya']:int(r['tekrar'])for r in rows if r['split']=='train'}
def batch(log,t):
 c=collections.Counter()
 for r in csv.DictReader(open(log,encoding='utf-8')):
  if int(r['tur'])!=t:continue
  p=P(r['dosya']);c[p.stem.rsplit('_',1)[0]+p.suffix]+=1
 print(log,t,len(c),sum(c.values()),len(set(expected)-set(c)))
 assert c==expected
 return c
counts=[batch('tur.csv',1),batch('tur.csv',2)]
with open('kapsam.csv','w',newline='',encoding='utf-8-sig') as fp:
 w=csv.writer(fp);w.writerow(['Dosya','Bölüm','Tur 1','Tur 2'])
 for r in rows:w.writerow([r['dosya'],r['split'],*[c[r['dosya']] for c in counts]])
