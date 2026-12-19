"""Render the 30-minute watch from raw records, without extra dependencies."""
from grafik74 import BASE, WHITE, GREEN, ORANGE, BLUE, RULE, MUTED
import json
from statistics import mean


def stream(name):
    return [json.loads(x) for x in (BASE/'watch'/name).read_text().splitlines()]


def graphic():
    w=stream('water.jsonl')
    a=stream('air.jsonl')
    if len(w)!=9000 or len(a)!=1800 or any(not x['air'] for x in a):
        raise ValueError('Requires complete watch')
    e=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1240 850" width="1240" height="850" role="img" aria-labelledby="title">',
       '<title id="title">O1-11 üzerinde eşik altındaki yapay su akışı ve iki canlı HDC2010 ölçümü</title>',
       '<rect width="1240" height="850" rx="24" fill="#0a1e2c"/>',
       '<g font-family="Arial, sans-serif">']
    def text(x,y,s,size=18,c=WHITE,b=400,end='start'):
        e.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{b}" fill="{c}" text-anchor="{end}">{s}</text>')
    def line(x,y,x2,y2,c=RULE,width=1,dash='none'):
        e.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{c}" stroke-width="{width}" stroke-dasharray="{dash}"/>')
    text(46,47,'BAHRİROTA   /   AQUA     •     O1-11     /     30 DAKİKA',17,GREEN,700)
    text(46,95,'Aynı kartta su takibi ve ortam tahmini',35,WHITE,700)
    def px(t):
        return round(105+1080*t/1800,2)
    def panel(top,title,low,high,ticks,series):
        text(46,top,title,23,WHITE,700)
        def py(v):
            return round(top+157-127*(v-low)/(high-low),2)
        for t in range(0,1801,300):
            line(px(t),top+24,px(t),top+157)
        for v in ticks:
            y=py(v)
            text(88,y+6,str(v).replace('.',','),17,MUTED,400,'end')
            line(105,y,1185,y)
        for i,(name,color,points,dash) in enumerate(series):
            x=595+305*i
            line(x,top-7,x+38,top-7,color,3,dash)
            text(x+50,top,name,19,color,600)
            coords=' '.join(f'{px(t)},{py(y)}' for t,y in points)
            e.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="2.5" stroke-dasharray="{dash}" fill="none"/>')
        return py
    water=[(t/5,w[t][2]) for t in range(1500,len(w),5)]
    estimate=[(t/5,w[t][3]) for t in range(1500,len(w),5) if w[t][3] is not None]
    py=panel(153,'01    Yapay su seviyesi (cm)',0,13,[0,4,8,12],
             [('TIDL8 ve takip',GREEN,estimate,'none'),('Simülatör',BLUE,water,'6 6')])
    line(105,py(12),1185,py(12),ORANGE,2,'5 6')
    text(135,py(6),'Kuru kap',18,MUTED)
    warn=[x[0]/5 for x in w if x[4]=='near']
    if warn:
        line(px(warn[0]),py(8),px(warn[-1]),py(8),ORANGE,5)
        text(px(warn[-1])+12,py(8)+6,'Ön uyarı',17,ORANGE)
    for k,(top,title,lo,hi,ticks) in enumerate([(360,'02    Canlı sıcaklık (°C)',34.8,36.2,[35,35.5,36]),
                                                (569,'03    Canlı bağıl nem (%)',17,20.25,[17,18,19,20])]):
        def samples(start,forecast):
            def value(t):
                return a[t-30]['air']['pred72'][k] if forecast else a[t]['sample'][k]
            return [(i+1,mean(value(t) for t in range(i,i+3))) for i in range(start,1800,3)]
        panel(top,title,lo,hi,ticks,[('HDC2010',BLUE,samples(0,False),'none'),
                                   ('30 sn önceki tahmin',ORANGE,samples(39,True),'6 4')])
    for m in range(0,31,5):
        text(px(60*m),755,m,18,MUTED,400,'middle')
    text(640,779,'Geçen süre (dakika)',17,MUTED,400,'middle')
    text(46,821,'Su için saniyede bir nokta, ortam için üç saniyelik ortalamalar gösterilir. Puanlamada tüm örnekler kullanılır.',19,MUTED)
    return '\n'.join(e+['</g>','</svg>',''])


if __name__=='__main__':
    (BASE/'akis.svg').write_text(graphic())
