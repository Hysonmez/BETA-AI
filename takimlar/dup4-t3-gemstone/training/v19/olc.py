from kutu import *
versions=['18','19']
models=[json_oku('sonuc'+m+'.json') for m in versions]
raw=[json_oku('tek'+m+'.json') for m in versions]
el=[json.load(open('el'+m+'.json',encoding='utf-8')) for m in versions]
assert set(raw[0])==set(raw[1]) and len(raw[0])==497 and set(models[0])==set(models[1])
groups={'Test':[],'Doğrulama':[],'Ek kontrol':[],'Son eğitim':[],'Rotor eğitimi':[]}
for f in raw[0]:
 f=posix(f)
 g='Test' if '/test/' in f else 'Doğrulama' if '/val/' in f else 'Ek kontrol' if f.startswith('ek/') else 'Rotor eğitimi' if '/rotor_' in f else 'Son eğitim'
 groups[g].append(f)
assert list(map(len,groups.values()))==[301,172,6,11,7]
labels={posix(f):gt(f) for f in raw[0]}
rows=[]
for g,fs in groups.items():
 cells=[]
 for model in raw+models:
  vals=[score(labels[f],model[f]['accepted'] if isinstance(model[f],dict) else model[f]) for f in fs]
  cells.append(' / '.join(str(sum(x)) for x in zip(*vals)))
 rows.append([g+f' ({len(fs)})',*cells])
cells=[]
for i,d in enumerate(el+models):
 files=list(d.values()) if i<2 else [a['accepted'] for k,a in d.items() if k.startswith('kare119/')]
 assert len(files)==119
 cells.append(str(sum(any(a['name']=='circlip' for a in pred) for pred in files)))
rows.append(['119 karede segman alarmı',*cells])
head=['Grup','YOLO V18','YOLO V19 tur 2','V18 + geometri','V19 tur 2 + geometri']
with open('olcum.csv','w',newline='',encoding='utf-8-sig') as fp:csv.writer(fp).writerows([head]+rows)
print(rows)
s="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>DUP4 · V19</title><style>body{font:16px/1.55 system-ui;background:#edf3f5;color:#15384a;max-width:950px;margin:3% auto;padding:0 3%}article,header{padding:22px;background:white;border-radius:15px;margin:18px 0}header{background:#14344b;color:white}h1,h2{margin:4px 0}section{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px}svg{width:100%;height:340px;background:#182939}table{border-collapse:collapse;width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #ccdadd}@media(max-width:570px){section{grid-template-columns:1fr}}</style><header>DUP4 • YOLO11n / V19<h1>Tek model ve geometri kontrolü</h1>2.026 farklı eğitim görüntüsü • 2 tur • 160 yakın plan ve 80 rulman örneği</header><article><h2>Tek model için öneri • v19_best.pt</h2><p>İlk turda doğrulama mAP50–95 %92,88 oldu. İkinci turda %91,70’e geriledi. 301 test karesinde ilk tur 1.295 doğru, 3 fazla ve 2 kaçan kutu verdi. Hedeflenen iki rulman hatası devam ediyor. Aşağıda iki eğitim turu ayrı gösteriliyor.</p></article><article><h2>Doğru / Fazla / Kaçan kutular</h2><p>Tek ağ ölçümlerinde güven eşiği 0,50. Eşleşme için IoU en az 0,50. Geometri sütunları V11 ve ilgili sürümü birlikte kullanır. Yeniden kontrol önerileri doğru tespit sayılmaz.</p><div style="overflow:auto"><table>"""
best=json_oku('tek19_best.json')
head.insert(2,'YOLO V19 tur 1')
for row,fs in zip(rows,groups.values()):
 vals=[score(labels[f],best[f]) for f in fs]
 row.insert(2,' / '.join(str(sum(a)) for a in zip(*vals)))
rows[-1].insert(2,'Ölçülmedi')
with open('olcum.csv','w',newline='',encoding='utf-8-sig') as fp:csv.writer(fp).writerows([head]+rows)
for row in [head]+rows:s+='<tr>'+''.join('<td>'+v+'</td>' for v in row)+'</tr>'
s+='</table></div><p>Geliştirmede incelenen kareler bağımsız başarı kanıtı değildir. Eğitim satırları yalnızca modelin öğrendiği örnekleri gösterir. Turuncu kutu tespit, yeşil kesikli çizgi yaklaşık etiket, mor kutu yeniden kontrol önerisidir.</p></article>'
for g in ['Test','Ek kontrol','Son eğitim','Rotor eğitimi']:
 for f in sorted(groups[g]):
  if g=='Test' and not (any(sum(score(labels[f],d[f])[1:]) for d in raw) or 's59_' in f):continue
  im=cv.imread(f);h,w=im.shape[:2]
  src=base64.b64encode(P(f).read_bytes()).decode()
  typ='png' if f.endswith('.png') else 'jpeg'
  s+=f'<article><h2>{g} · {P(f).stem}</h2><section>'
  ident='img_'+P(f).stem
  for m,model in zip(['YOLO V18','YOLO V19 tur 1','V19 tur 2 + geometri'],[raw[0],best,models[1]]):
   d=model[f] if isinstance(model[f],dict) else dict(accepted=model[f],review=[]);caps=[]
   s+=f'<div><b>{m}</b><svg viewBox="0 0 {w} {h}">'
   if m=='YOLO V18':s+=f'<image id="{ident}" width="{w}" height="{h}" href="data:image/{typ};base64,{src}"/>'
   else:s+=f'<use href="#{ident}"/>' 
   for a in d['accepted']+d['review']:
    x,y,r,b=a['bbox'];rev='action' in a;color='#db7aff' if rev else '#ff9220'
    s+=f'<rect x="{x}" y="{y}" width="{r-x}" height="{b-y}" stroke="{color}" stroke-width="{w/115}" fill="none"/>'
    caps.append(('Kontrol · ' if rev else '')+tr[names.index(a['name'])]+' %'+str(round(100*a['confidence'])))
   for k,(x,y,r,b) in gt(f):s+=f'<rect x="{x}" y="{y}" width="{r-x}" height="{b-y}" stroke="#5efcac" stroke-width="{w/170}" stroke-dasharray="{w/65}" fill="none"/>'
   s+='</svg>'+(' · '.join(caps) or 'Tespit yok')+'</div>'
  s+='</section></article>'
P('DUP4_V19.html').write_text(s,encoding='utf-8')
