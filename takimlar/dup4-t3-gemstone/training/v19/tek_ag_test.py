from tek_ag import *
from kutu import gt,score
import csv
cv.setNumThreads(1)
for version in sys.argv[1:]:
 model=TekAg(version)
 result={}
 for f in json_oku('tek'+version+'.json'):
  im=cv.imread(f)
  result[f]=model.run(im)
 Path('ekaci'+version+'.json').write_text(json.dumps(result))
 with open('ekaci'+version+'.csv','w',newline='',encoding='utf-8-sig') as fp:
  w=csv.writer(fp);w.writerow(['Grup','Doğru','Fazla','Kaçan','İnceleme'])
  for prefix in ['veri/images/test','veri/images/val','ek/images','veri/images/train']:
   vals=[[*score(gt(f),d['accepted']),len(d['review'])]for f,d in result.items() if f.startswith(prefix)]
   w.writerow([prefix,*[sum(x) for x in zip(*vals)]])
