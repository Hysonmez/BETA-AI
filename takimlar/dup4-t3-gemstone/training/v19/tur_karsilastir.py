from kutu import *
with open('turlar.csv','w',newline='',encoding='utf-8-sig') as fp:
 w=csv.writer(fp);w.writerow(['Model','mAP50–95','Grup','Doğru','Fazla','Kaçan','F1'])
 for m,ap in [('18',.92253),('19_best',.92883),('19',.91697)]:
  d=json_oku('tek'+m+'.json')
  for g in ['veri/images/test','veri/images/val','ek/images','veri/images/train']:
   a=[score(gt(k),v) for k,v in d.items() if k.startswith(g)]
   t,b,c=[sum(x) for x in zip(*a)]
   w.writerow([m,ap,g,t,b,c,round(2*t/(2*t+b+c),6)])
