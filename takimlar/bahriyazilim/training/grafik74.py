"""A fixed, post-hoc illustration of the one false limit in the CPU control."""
from pathlib import Path
import json
from html import escape

BASE=Path(__file__).resolve().parents[1]/'docs/v74'
WHITE='#f1f8fc'
MUTED='#aec7d3'
GREEN='#64ecd1'
ORANGE='#ffad84'
BLUE='#83c8ff'
RULE='#314958'


def draw(pair):
    elems=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1240 670" width="1240" height="670" role="img" aria-labelledby="caption">',
           '<title id="caption">Yansımada duran ve yükselen iki dolumun CPU karşılaştırması</title>',
           '<rect width="1240" height="670" rx="24" fill="#0a1e2c"/>',
           '<g font-family="Arial, sans-serif">']
    def text(x,y,label,size=18,color=WHITE,bold=400,anchor='start'):
        elems.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" text-anchor="{anchor}" fill="{color}">{escape(str(label))}</text>')
    def line(x,y,x2,y2,color=RULE,dash='',w=1):
        stroke=f' stroke-dasharray="{dash}"' if dash else ''
        elems.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{color}" stroke-width="{w}"{stroke}/>')
    text(46,48,'BAHRİROTA   /   AQUA     •     CPU     /     YAPAY DENEY 26',17,GREEN,700)
    text(46,96,'Yansıma varken seviye 12 cm’yi geçti mi?',34,WHITE,700)
    for x,c,label,pattern in [(47,GREEN,'Güncel ağ',''),(291,ORANGE,'Ağ katkısı kapalı',''),(604,BLUE,'Sanal seviye','7 6'),(886,MUTED,'12 cm eşiği','3 6')]:
        line(x,142,x+42,142,c,pattern,4)
        text(x+57,149,label,21,c,600)
    for i,r in enumerate(pair):
        x=91+596*i
        def px(j):
            return round(x+487*(j-40)/49,2)
        def py(z):
            return round(481-(z-8)*42,2)
        text(x,210,['Dolum duruyor','Dolum sürüyor'][i],25,WHITE,700)
        for cm in [8,9,10,11,12,13,14]:
            y=py(cm)
            line(x,y,x+487,y,MUTED if cm==12 else RULE,'3 6' if cm==12 else '',2 if cm==12 else 1)
            text(x-14,y+6,str(cm),17,MUTED,400,'end')
        text(x-42,216,'cm',15,MUTED)
        for j in [40,50,60,70,80,89]:
            label=str(2+j/5).replace('.0','').replace('.',',')
            text(px(j),511,label,17,MUTED,400,'middle')
        text(px(89),541,'Zaman (sn)',16,MUTED,400,'end')
        line(px(59),228,px(59),481,RULE,'5 4',2)
        for source,c in [('off',ORANGE),('net',GREEN),('truth',BLUE)]:
            pts=r['truth'] if source=='truth' else [row[0] for row in r['arms'][source]]
            path=[]
            begin=True
            for j in range(40,90):
                if pts[j] is None:
                    begin=True
                    continue
                path.append(('M' if begin else 'L')+str(px(j))+','+str(py(pts[j])))
                begin=False
            dash=' stroke-dasharray="7 6"' if source=='truth' else ''
            elems.append(f'<path d="{" ".join(path)}" stroke="{c}" stroke-width="3.6" fill="none"{dash}/>')
        off=next((j for j,v in enumerate(r['arms']['off']) if v[1]=='limit'),None)
        net=next((j for j,v in enumerate(r['arms']['net']) if v[1]=='limit'),None)
        if not i:
            if off is None or net is not None:
                raise ValueError('Example changed')
            when=str(2+off/5).replace('.',',')
            text(x,581,f'Ağ kapalıyken yanlış alarm  ·  {when} sn',22,ORANGE,700)
        else:
            if off!=net or net is None:
                raise ValueError('Example changed')
            when=str(2+net/5).replace('.',',')
            text(x,581,f'İki yöntemde de alarm  ·  {when} sn',22,GREEN,700)
    text(48,637,'İlk 13,8 saniye ortak. Sonuçlar görüldükten sonra seçilen bu örnek 60 çiftin tamamını temsil etmez.',19,MUTED)
    elems.extend(['</g>','</svg>'])
    return '\n'.join(elems)+'\n'


if __name__=='__main__':
    pairs=[json.loads(v) for v in (BASE/'cpu/pairs.jsonl').read_text().splitlines()]
    print(draw(pairs[52:54]),end='')
