"""Plot the prospective series. Show a forecast at its target time."""
from kanit75 import D, read
from grafik74 import WHITE, GREEN, ORANGE, BLUE, MUTED, RULE
import json
import math


def draw():
    data=read(D/'sensor.jsonl')
    events=json.loads((D/'sonuc.json').read_text())['prospective']['events']
    t=[r['sample'][0] for r in data]
    p={v:[r['air'][v][0] for r in data[9:-30]] for v in ('pred72','pred75')}
    vals=t+p['pred72']+p['pred75']
    lo=math.floor(min(vals)*10)/10
    hi=math.ceil(max(vals)*10)/10
    if hi<=lo:
        raise ValueError('Empty scale')
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="718" viewBox="0 0 1240 718" role="img" aria-labelledby="title">',
         '<title id="title">Sıcaklık tahminleri ve karşılıksız uyarılar, O1-11</title>',
         '<rect width="1240" height="718" rx="24" fill="#0a1e2c"/>',
         '<g font-family="Arial, sans-serif">']
    def text(x,y,s,size=19,c=WHITE,b=400,anchor='start'):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{c}" font-weight="{b}">{s}</text>')
    def line(x,y,u,v,c=RULE,w=1):
        out.append(f'<path d="M{x} {y} L{u} {v}" stroke="{c}" stroke-width="{w}"/>')
    def px(i):
        return round(125+i*1.75,2)
    def py(v):
        return round(422-243*(v-lo)/(hi-lo),2)
    text(46,45,'BAHRİROTA   /   AQUA     •     O1-11     /     HDC2010',18,GREEN,700)
    text(46,93,'30 saniyelik sıcaklık tahmini ve kısa vadeli uyarılar',33,WHITE,700)
    for j in range(6):
        z=lo+(hi-lo)*j/5
        text(107,py(z)+6,f'{z:.2f}'.replace('.',','),18,MUTED,400,'end')
        line(px(0),py(z),px(600),py(z))
    for i in range(11):
        x=px(i*60)
        line(x,179,x,422)
        text(x,451,i,18,MUTED,400,'middle')
    for j,(series,offset,col,label) in enumerate([(p['pred72'],39,ORANGE,'V7.3'),(p['pred75'],39,BLUE,'V7.5'),(t,0,GREEN,'Ölçüm (°C)')]):
        x=125+220*j
        line(x,135,x+38,135,col,4)
        text(x+51,143,label,21,col,600)
        pts=' '.join(f'{px(i+offset)},{py(z)}' for i,z in enumerate(series))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.5"/>')
    text(1175,143,'Geçen süre (dakika)',18,MUTED,400,'end')
    text(46,506,'Isınma uyarıları',24,WHITE,700)
    for i,(label,color) in enumerate([('Eşleşen',GREEN),('Karşılıksız',ORANGE),('Süre yetmedi',MUTED)]):
        x=510+i*224
        out.append(f'<circle cx="{x}" cy="498" r="7" fill="{color}"/>')
        text(x+17,505,label,19,color,600)
    for name,y in [('v73',555),('v75',608)]:
        r=events[name]
        line(px(0),y,px(600),y)
        text(46,y+7,'V7.'+name[-1],20,WHITE,700)
        for i in r['alerts']:
            c=ORANGE if i in r['karsiliksiz'] else MUTED if i in r['tamamlanmadi'] else GREEN
            out.append(f'<circle cx="{px(i)}" cy="{y}" r="8" fill="{c}"/>')
    text(46,675,'Tahminler hedef zamanında, uyarılar verildikleri anda gösteriliyor. Artışlar sensör verisinden tanımlandı.',20,MUTED)
    return '\n'.join(out+['</g>','</svg>',''])


if __name__=='__main__':
    (D/'sicaklik.svg').write_text(draw())
