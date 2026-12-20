"""Offline decision explorer. Read recorded artifacts only. Do not run the models."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np

from .replay18 import cases

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/v110'
DEST=ROOT/'STABIL-V110.html'
VERSIONS=('v18','v19','v110')
GROUPS=('prior','external')
LIMIT=1.5
DEADLINE=.9000001
PREFIX='ix slot yes mu upper first selected delay possible compute_ms'.split()


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def load_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def load_trace(version,local):
    folder=ROOT/'docs'/version/('local' if local and version=='v110' else 'board')
    path=folder/'trace.npz'
    raw=path.read_bytes()
    m=load_json(folder/'metrics.json')
    device=m['board']
    require(re.fullmatch(r'[A-Za-z0-9 ._+()-]{1,52}',device),'bad source name')
    columns=m['columns']
    require(columns[:len(PREFIX)]==PREFIX,'unexpected trace columns')
    if version!='v18':
        require(columns[28]=='reachable','missing reachability column')
    if version=='v110':
        expected={24:'reason',36:'lead_ms',37:'last_step_ms',38:'route110',39:'veto',
                  43:'six_used',44:'six_mu',45:'six_upper',46:'six_prob',47:'watch'}
        require(all(columns[i]==name for i,name in expected.items()),'wrong V1.10 schema')
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        data={k.split('.',1)[1]:z[k] for k in z.files if
              any(k.startswith(version+'.'+g+'.') for g in GROUPS)}
    source=dict(device=device,file=path.relative_to(ROOT).as_posix(),
                sha=hashlib.sha256(raw).hexdigest())
    return data,m,source


def audit(version,rows,ix,y,t):
    n=len(ix)
    require(rows.ndim==2 and len(rows)==n and np.isfinite(rows).all(),'invalid trace')
    require(np.isin(rows[:,1],np.arange(9)).all() and np.isin(rows[:,2],[0,1]).all(),
            'invalid choice or permission')
    chosen=np.arange(n),rows[:,1].astype(int)
    good=(y<=LIMIT)&(t<=DEADLINE)
    tests={0:ix,5:y[:,0],6:y[chosen],7:t[chosen],8:good.any(axis=1)}
    if version!='v18':
        tests[28]=good[:,:9].any(axis=1)
    for col,values in tests.items():
        require(np.array_equal(rows[:,col],values),'target mismatch in column '+str(col))
    if version=='v110':
        require(np.array_equal(rows[:,2],np.isin(rows[:,24],[1,2,6,7])),'reason mismatch')
        require(not (rows[:,2]*rows[:,47]).any(),'watch is not an offer')
        require(np.all(rows[rows[:,2]==1,4]<=LIMIT),'upper bound exceeded')


def load_csv(path):
    with path.open(encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    out={(r['voyage'],int(r['request_block'])):r for r in rows}
    require(len(rows)==len(out)==173,'duplicate or missing post-capture request')
    return out


def val(x,digits=6):
    return round(float(x),digits)


def capture(a,b):
    require(a['delivered']==b['fixed_10'],'fixed capture mismatch')
    fixed=rolling=None
    if int(a['matched']):
        fixed=[int(a['delivered']),val(a['ready_from_request_ms']),val(a['rms']),
               val(a['window_span_ms']),int(a['slot'])]
        require(fixed[0]==(float(a['ready_from_request_ms'])<=900),'late fixed cut')
    if int(b['delivered']):
        require(float(b['duration_ms'])==100 and float(b['handoff_wait_ms'])<=900 and
                max(float(b['rms10']),float(b['rms100']))<=LIMIT,'bad duration check')
        rolling=[val(b['handoff_wait_ms']),val(b['rms10']),val(b['rms100']),
                 int(b['hold_count']),int(b['checked'])]
    return [fixed,rolling]


def extra_checks(folder,lock,priors):
    out={}
    shifts=DOC/'shifts/summary.json'
    if shifts.is_file():
        meta=load_json(shifts)
        require(meta['lock']==lock and meta['500']['requests']==173,'shift source mismatch')
        out['shift']={**meta['1']['combined'],'requests':meta['1']['requests']}
    if folder is None or not (folder/'summary.json').is_file():
        return out
    meta=load_json(folder/'summary.json')
    require(meta['lock']==lock,'different handoff release')
    events=load_json(folder/'events.json')
    by_id={(r['key'],int(r['ix'])):r for r in events}
    require(len(events)==len(by_id)==len(priors),'incomplete handoff audit')
    for r in priors:
        record=by_id[r['key'],r['ix']]
        r['hand']=[int(record['delivered']),val(record['through_ms']),val(record['lead_ms']),
                   int(record['slot']),int(record['decision']=='oner')]
    c=meta['counts']
    out['hand']={k:int(c.get(k,0)) for k in ('requests','positive','delivered','correct','invalid')}
    return out


def build(local=False,handoff=None):
    inputs=[load_trace(v,local) for v in VERSIONS]
    fixed=load_csv(DOC/'buffer/requests.csv')
    rolling=load_csv(DOC/'window/summary.csv')
    data=dict(sources=[s for _,_,s in inputs],local=local)
    for group in GROUPS:
        result=[]
        for key,ix,_,y,t in cases(group):
            require(y.shape==t.shape==(len(ix),10),'wrong candidate count')
            a=[traces[group+'.'+key] for traces,_,_ in inputs]
            for v,trace in zip(VERSIONS,a):
                audit(v,trace,ix,y,t)
                require(np.array_equal(trace[:,1],a[-1][:,1]),'different target')
            for i,request in enumerate(ix):
                r=a[-1][i]
                hit=(y[i]<=LIMIT)&(t[i]<=DEADLINE)
                mask=sum(1<<j for j,ok in enumerate(hit) if ok)
                idx=int(request)
                row=dict(key=key,ix=idx,slot=int(r[1]),mask=mask,
                         y=[val(u) for u in y[i]],t=[val(u*1000,3) for u in t[i]],
                         v=[[int(u[i,2]),val(u[i,3]),val(u[i,4])] for u in a],
                         code=int(r[24]),past=int(r[27]),risk=val(a[1][i,14]),
                         mult=val(r[16]),last=val(r[37],4))
                if group=='prior':
                    row.update(watch=int(r[47]),hf=val(r[21]),lead=val(r[36],4),
                               cap=capture(fixed[key,idx],rolling[key,idx]))
                    if r[43]:
                        row['six']=[val(r[j]) for j in (44,45,46)]
                result.append(row)
        for j,(_,meta,_) in enumerate(inputs):
            s=meta['summary'][VERSIONS[j]+'.'+group]
            offered=[r for r in result if r['v'][j][0]]
            correct=sum(bool(r['mask']&(1<<r['slot'])) for r in offered)
            require((len(result),len(offered),correct)==(s['n'],s['yes'],s['correct']),
                    'trace and published summary disagree')
        data[group]=result
    p,e=data['prior'],data['external']
    for rows,counts in ((p,(173,19,9,2)),(e,(1910,143,90,20))):
        require((len(rows),sum(bool(r['mask']&511) for r in rows),
                 sum(bool(r['mask']&(1<<r['slot'])) for r in rows),
                 sum(r['v'][2][0] for r in rows))==counts,'update explanatory copy')
    require(sum(bool(r['cap'][0] and r['cap'][0][0]) for r in p)==17 and
            sum(bool(r['cap'][1]) for r in p)==16,'capture totals changed')
    data.update(extra_checks(handoff,inputs[-1][1]['lock'],p))
    return data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local',action='store_true',help='preview using the local V1.10 replay')
    parser.add_argument('--handoff',type=Path,help='optional matching handoff folder')
    args=parser.parse_args()
    if args.handoff is not None:
        require((args.handoff/'summary.json').is_file(),'missing handoff summary')
    handoff=args.handoff or (None if args.local else DOC/'handoff')
    data=build(args.local,handoff)
    packed=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    page=HTML.replace('@@REPORT@@',packed)
    DEST.write_text(page,encoding='utf8')
    print(DEST.name,len(page.encode('utf8')),data['sources'][-1]['device'],len(data['prior']),len(data['external']))


HTML=r'''<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>STABIL 1.10 · Karar incelemesi</title>
<style>
*{box-sizing:border-box} :root{--ink:#122f38;--muted:#506a73;--line:#d4e1df;--navy:#0b3141;--sea:#006e63;--mint:#c0f1d9;--warm:#9b4a16;--paper:#f0f4f3}
body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.52 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums}
main,.wrap{width:min(1200px,94%);margin:auto}button,input,select{font:inherit;color:inherit;max-width:100%}
button,select,summary{cursor:pointer}button{background:none;border:0;padding:0;text-align:inherit}
:focus-visible{outline:3px solid #e78e3b;outline-offset:2px}button:disabled{opacity:.35;cursor:default}
h1,h2,h3,p{margin:0}h1{font-size:clamp(25px,3vw,38px);letter-spacing:-.036em;line-height:1.13}
h2{font-size:22px;letter-spacing:-.03em}h3{font-size:16px}p{color:var(--muted)}.sm,small{font-size:13px}
header{background:var(--navy);color:white}.top,.flex,.tools,.page,.meta,.tabbar,.step,.bottom{display:flex;align-items:center;gap:12px}
.top,.page,.bottom,.step,.meta{justify-content:space-between}.top{min-height:64px}.logo{font-size:18px;font-weight:770;letter-spacing:.03em}
.logo i{font:normal 12px ui-monospace,monospace;color:#bbefdb}.logo svg{width:38px;display:block;flex:none}
.source{font-size:13px;color:#d7e8ed}.source b{color:#a3e9cc}.tabbar{gap:20px;overflow-x:auto;scrollbar-width:thin}
.tabbar button{color:#b7ced5;font-weight:600;padding:14px 3px;border-bottom:3px solid transparent;white-space:nowrap}
.tabbar [aria-pressed=true]{border-color:#69d7a9;color:white}.tabbar button:hover{color:white}
main{padding:24px 0 36px}.card,.tile,.picker,.detail{background:white;border-radius:15px;border:1px solid var(--line);min-width:0}
.hero{display:grid;grid-template-columns:1.35fr 1fr;gap:24px;align-items:center}
.hero p{max-width:71ch;margin-top:10px}.kicker{text-transform:uppercase;letter-spacing:.095em;font-size:11px;font-weight:760;color:var(--sea);margin-bottom:6px}
.score{padding:13px 19px 15px}.score .step{font-size:13px;margin-top:6px;gap:10px}.step strong{min-width:64px}
.step .out{min-width:94px;text-align:right}.meter{height:9px;border-radius:5px;flex:1;background:#e9f0ef;overflow:hidden}
.meter b{display:block;height:100%;background:#87a7ae;border-radius:inherit}.step.last b{background:#047e6c}.last strong{color:var(--sea)}
.notice{padding:10px 14px;border-left:3px solid #c7793a;background:#fdf6e8;font-size:13px;color:#664321;margin:17px 0;border-radius:0 8px 8px 0}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:17px 0 12px}
.tile{display:flex;flex-direction:column;padding:11px 16px;align-items:flex-start;color:var(--muted);font-size:13px}
.tile b{font-weight:700;font-size:28px;line-height:1.2;letter-spacing:-.035em;color:var(--ink)}
.tile[aria-pressed=true]{background:var(--navy);color:#d2e6ea;border-color:var(--navy)}.tile[aria-pressed=true] b{color:#a3e9cc}
.filters{display:flex;gap:7px;flex-wrap:wrap;margin-bottom:16px}.chip,.arrow,.export{border:1px solid #c9d9d7;background:white;border-radius:8px;padding:6px 11px;font-size:13px}
.chip span{font-weight:750;margin-left:5px}.chip[aria-pressed=true]{background:#d8f4e7;color:#075548;border-color:#4aa992}
.chip:hover,.tile:hover,.arrow:hover:not(:disabled),.export:hover{border-color:#218873}
.grid{display:grid;grid-template-columns:minmax(294px,32%) 1fr;gap:16px;align-items:start}
.picker{overflow:hidden}.tools{padding:14px 14px 9px;gap:8px}
input,select{background:#f7f9f9;border:1px solid var(--line);border-radius:8px;font-size:14px;padding:9px 8px;min-width:0;flex:1}
input{width:100%}.meta{padding:0 15px 9px;color:var(--muted);font-size:13px}.subtle{color:var(--sea);font-weight:650}
.list{border-block:1px solid var(--line)}.item{display:grid;grid-template-columns:1fr auto;align-items:center;gap:2px 8px;padding:9px 15px 9px 12px;border-left:3px solid transparent;width:100%;font-size:14px}
.item+.item{border-top:1px solid #e2ebea}.item:hover{background:#f1f7f7}.item[aria-pressed=true]{background:#e3f6ec;border-left-color:#128369}
.item small{color:var(--muted);font-size:12px}.item .v{text-align:right}.item b{font-weight:650}.item:focus-visible{outline-offset:-3px}
.page{padding:11px 14px;font-size:13px;color:var(--muted)}.arrow{line-height:1.25;padding:6px 10px}.export{font-weight:640;color:var(--sea)}
.detail{padding:20px 22px}.detail .bottom,.bottom{flex-wrap:wrap}.detail h2{line-height:1.25}.tag{display:inline-block;border-radius:6px;background:#e8efef;padding:3px 8px;font-size:12px;font-weight:700;color:#455e67}
.tag.ok{background:#d5f5e6;color:#00624e}.tag.warn{background:#fff0d8;color:#8d461b}.badge{text-align:right}
.detail .why{margin:12px 0 16px;padding:11px 13px;border-radius:8px;background:#f0f6f5;color:#23464e;font-size:14px}
table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:right;padding:7px 5px;border-bottom:1px solid #e1eae9}th{text-align:right;font-size:12px;color:var(--muted);font-weight:600}
th:first-child,td:first-child{text-align:left}tbody tr:last-child td{font-weight:680;color:var(--sea)}.scroll{overflow:auto}
.chart{margin:15px 0 11px}.plot{display:grid;grid-template-columns:repeat(9,minmax(0,1fr));gap:5px;position:relative;padding-top:8px}
.bar{border-radius:6px;position:relative;text-align:center;padding:0 1px 3px;background:#f2f6f6;min-width:0}
.bar[aria-pressed=true]{outline:2px solid var(--navy);outline-offset:1px}.bar:hover{background:#e2eaea}
.bar span{height:83px;display:flex;align-items:flex-end;justify-content:center}.bar b{display:block;width:64%;border-radius:4px 4px 0 0;background:#96afb7}
.bar.ok b{background:#22997f}.bar small{font-size:12px;font-weight:600;color:var(--muted)}.bar.chosen small{font-weight:800;color:var(--navy)}
.plot .limit{border-top:1.5px dashed #a05221;pointer-events:none;position:absolute;left:0;right:0}
.chart p{font-size:13px;margin:9px 0 0}.chart strong{color:var(--ink)}.chart .legend{font-size:12px;color:var(--muted)}.extras{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;padding-top:13px}
.extras div{padding:10px;background:#f2f6f6;border-radius:9px;font-size:13px;color:var(--muted)}.extras b{font-size:18px;color:var(--ink);display:block}
.foot{font-size:13px;margin-top:14px}.empty{text-align:center;color:var(--muted);padding:30px 12px}
.record{border:1px solid var(--line);padding:15px;border-radius:12px;margin:17px 0}.record .meter{height:13px;margin:14px 0 7px}.record .meter b{background:#188373}.record .late b{background:#c27335}
details{margin-top:18px;padding:15px 18px;font-size:14px}summary{font-weight:680}
details p{margin:10px 0}code{font:12px ui-monospace,monospace;overflow-wrap:anywhere;display:block;color:#49636d}
[hidden]{display:none!important}noscript{padding:30px;display:block}
@media(max-width:860px){.hero{grid-template-columns:1fr;gap:14px}.stats{gap:7px}.tile{padding:10px;font-size:12px}.grid{grid-template-columns:1fr}.item{padding:7px 11px}.list{max-height:235px;overflow-y:auto}.source{font-size:12px;text-align:right}.tabbar{gap:10px}.tabbar button{font-size:14px}.picker,.detail{scroll-margin:10px}}
@media(max-width:570px){.stats{grid-template-columns:1fr 1fr}.top{gap:6px}.logo{font-size:16px;gap:6px}.logo svg{width:30px}.source{max-width:48%}.detail{padding:14px 12px}.detail h2{font-size:19px}.chart .bottom{gap:2px}.plot{gap:4px}.extras{gap:5px}.extras div{padding:7px;font-size:12px}.extras b{font-size:15px}th,td{font-size:12px;padding:6px 3px}.tag{padding:3px 5px;font-size:11px}.tabbar button{font-size:13px}.chip{font-size:12px;padding:6px 8px}.chip span{margin-left:3px}.tile b{font-size:25px}.step .out{min-width:84px}.score{padding:12px}.flex{gap:7px}main{padding-top:15px}}
@media print{header{background:white;color:black}.tools,.page,.picker,.filters,.tabbar,button.arrow,.source{display:none}.grid{display:block}.detail{break-inside:avoid}*{print-color-adjust:exact}}
</style>
</head>
<body>
<header><div class="wrap"><div class="top">
<div class="flex logo"><svg aria-hidden="true" viewBox="0 0 44 38" fill="none" stroke="#9ce3c6" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"><path d="M7 22 4 14l18-8 18 8-3 8M22 6v17M2 26q5-5 10 0t10 0 10 0 10 0M2 33q5-5 10 0t10 0 10 0 10 0"/></svg>STABIL <i>V1.10</i></div>
<div id="source" class="source"></div></div>
<nav class="tabbar" aria-label="Kayıt grubu"><button data-tab="prior">H2OmniX</button><button data-tab="external">85 km seyir</button><button data-tab="capture">Sürekli kayıt</button></nav></div></header>
<noscript>Bu çevrimdışı inceleme için tarayıcıda JavaScript gerekli.</noscript>
<main>
<div class="hero"><section><div class="kicker" id="kicker"></div><h1 id="title"></h1><p id="intro"></p></section><section class="score card" id="score"></section></div>
<div class="notice" id="notice"></div>
<div class="stats" id="stats" aria-label="Ana filtreler"></div>
<div class="filters" id="filters" aria-label="Karar filtreleri"></div>
<div class="grid">
<section class="picker" aria-label="İstek listesi">
<div class="tools"><select id="voyage" aria-label="Seyir"></select><input id="query" type="search" inputmode="numeric" placeholder="Blok ara" aria-label="İstek bloğu ara"></div>
<div class="meta"><span id="count" aria-live="polite"></span><button id="reset" class="subtle">Filtreleri temizle</button></div>
<div id="list" class="list" aria-label="Ok tuşlarıyla isteği değiştirin"></div>
<div class="page"><button id="before" class="arrow" aria-label="Önceki sayfa">←</button><span id="pages"></span><button id="after" class="arrow" aria-label="Sonraki sayfa">→</button><button id="save" class="export">CSV indir</button></div>
</section>
<section id="detail" class="detail" aria-label="Seçilen isteğin incelemesi" tabindex="-1"></section>
</div>
<details class="card"><summary>Ölçüm tanımları ve kayıt kaynakları</summary><div id="method"></div></details>
</main>
<script id="payload" type="application/json">@@REPORT@@</script>
<script>
'use strict';
const $=id=>document.getElementById(id), D=JSON.parse($('payload').textContent);
const versions=['V1.8','V1.9','V1.10'], size=8;
const fmt=(v,n=0)=>Number(v).toLocaleString('tr-TR',{minimumFractionDigits:n,maximumFractionDigits:n});
const ok=(r,i=r.slot)=>Boolean(r.mask & (1<<i)), reach=r=>Boolean(r.mask&511);
const correct=(r,j=2)=>Boolean(r.v[j][0]&&ok(r));
const wrong=(r,j=2)=>Boolean(r.v[j][0]&&!ok(r));
const fixed=r=>Boolean(r.cap[0]?.[0]), roll=r=>Boolean(r.cap[1]);
const lost=r=>correct(r,0)&&!correct(r,1);
const restored=r=>lost(r)&&correct(r);
const novel=r=>correct(r)&&!correct(r,0)&&!correct(r,1);
const tag=(txt,cls='')=>'<span class="tag '+cls+'">'+txt+'</span>';
const groups={
 all:['Tüm istekler',()=>true],reach:['Uygun an var',reach],chosen:['Seçilen an uygun',r=>ok(r)],
 good:['Doğru erken öneri',r=>correct(r)],miss:['Uygun anı kaçırdı',r=>reach(r)&&!ok(r)],
 abstain:['Uygun anda çekimser',r=>ok(r)&&!r.v[2][0]],watch:['Yalnız izledi',r=>r.watch],
 none:['Uygun an yok',r=>!reach(r)],tenth:['Yalnız 10. hedef',r=>!reach(r)&&r.mask],
 lost:['V1.9’da kayıp',lost],back:['Geri kazanıldı',restored],
 absent:['Hâlâ kayıp',r=>lost(r)&&!correct(r)],new:['İlk kez önerildi',novel],
 oldbad:['V1.8 hatası',r=>wrong(r,0)],kept:['Üçünde doğru',r=>[0,1,2].every(j=>correct(r,j))],
 extra:['V1.10 ile eklendi',r=>correct(r)&&!correct(r,1)],
 fixed:['Sabit blok teslimi',fixed],both:['İki yöntem de teslim etti',r=>fixed(r)&&roll(r)],
 rolling:['Tam 100 ms teslimi',roll],fixedOnly:['Yalnız sabit',r=>fixed(r)&&!roll(r)],
 rollingOnly:['Yalnız kaydırmalı',r=>roll(r)&&!fixed(r)],
 late:['Sabit blok geç kaldı',r=>r.cap[0]&&!fixed(r)],empty:['Teslim yok',r=>!fixed(r)&&!roll(r)]
};
let tab='prior',filter='all',rows=[],shown=[],cursor=0;
const sum=(key)=>rows.filter(groups[key][1]).length;
const txt=(id,s)=>{$(id).textContent=s};
const html=(id,s)=>{$(id).innerHTML=s};
const step=(label,n,max,right,last=false)=>'<div class="step '+(last?'last':'')+'"><strong>'+label+'</strong><div class="meter"><b style="width:'+(100*n/max)+'%"></b></div><div class="out">'+right+'</div></div>';
function selectTab(key){
 tab=key;filter='all';rows=key==='capture'?D.prior:D[key];
 const post=key==='capture', ext=key==='external';
 for(const b of document.querySelectorAll('[data-tab]'))b.setAttribute('aria-pressed',b.dataset.tab===key);
 $('voyage').hidden=ext;
 html('voyage','<option value="">Tüm seyirler</option>'+Array.from(new Set(rows.map(r=>r.key))).map(k=>'<option>'+k+'</option>').join(''));
 $('voyage').value='';$('query').value='';
 txt('kicker',post?'H2OmniX · Ölçümden sonra':ext?'Tek seyir · Blok ortalamaları':'Beş seyir · Jiroskop ve ivme');
 txt('title',post?'Hangi kesit saklanabilir?':ext?'Hangi öneriler geri geldi?':'Ölçmek için doğru an mı?');
 const pre=rows.filter(r=>correct(r,1)).length,old=rows.filter(r=>correct(r,0)).length;
 txt('intro',post?'İstekten sonraki 900 ms içinde ilk uygun kesit teslim edilir. Sabit bloklar on okumayı, kaydırmalı yöntem ayrıca tam 100 ms boyunca hareketi denetler. İkisi de ölçüm aralığının kapanmasını bekler.':
 ext?'V1.9 önceki '+fmt(old)+' doğru önerinin '+sum('lost')+' tanesini kaybetti. V1.10 bunların '+sum('back')+' tanesini geri kazandı ve '+sum('new')+' yeni doğru öneri ekledi. Seçilen ölçüm anları üç sürümde de aynı.':
 fmt(rows.length)+' isteğin '+sum('reach')+' tanesinde ulaşılabilir bir sakin an vardı. Zamanlayıcı bunların '+sum('chosen')+' tanesinde uygun bir an seçti. Model yalnız '+sum('good')+' kez önceden ölçüm önerdi.');
 let score='<h3>'+(post?'İstekten itibaren teslim':'Doğru erken öneri ve hata')+'</h3>';
 if(post){
   score+=step('Sabit',sum('fixed'),rows.length,fmt(sum('fixed'))+' / 173');
   score+=step('Kayan',sum('rolling'),rows.length,fmt(sum('rolling'))+' / 173',true);
   score+='<p class="sm">Her iki yöntemde de '+sum('both')+' ortak istek var.</p>';
 }else{
   const max=Math.max(1,old,pre,sum('good'));
   versions.forEach((name,j)=>{
     const n=rows.filter(r=>correct(r,j)).length,bad=rows.filter(r=>wrong(r,j)).length;
     score+=step(name,n,max,'<b>'+fmt(n)+'</b> · '+fmt(bad)+' hata',j===2);
   });
 }
 html('score',score);
 let note;
 if(post)note='Kayıt saatleriyle ideal teslim hesabı. Sonuçlar erken önerilere eklenmez. Paketler arasında hareketin sabit kaldığı varsayıldı.';
 else if(ext)note='Kaynakta örnek saatleri bulunmuyor. Süreler nominal 40 Hz üzerinden hesaplandı. Bu tek seyir geliştirmede görüldü.';
 else if(D.shift)note='Başlangıç anları kaydırılınca '+fmt(D.shift.requests)+' örtüşen istekte '+D.shift.count+' önerinin '+D.shift.errors+' tanesi sınırı aştı. Tekrarlanan hedefler bir kez sayılınca '+D.shift.unique+' farklı hedefte '+D.shift.unique_errors+' hata kaldı. Bunlar aynı seyirlerdir.';
 else note='Bu beş seyir geliştirmede görüldü. Sayılar yalnız bu sabit istek dizisi için geçerlidir. Farklı başlama anlarında hatalar görüldü.';
 txt('notice',note);
 const tiles=post?['all','fixed','rolling','both']:['all','reach','chosen','good'];
 const chips=post?['fixedOnly','rollingOnly','late','empty']:ext?['lost','back','absent','new','kept','oldbad','extra','abstain','miss','tenth']:['extra','watch','miss','abstain','none','tenth'];
 html('stats',tiles.map(k=>'<button class="tile" data-filter="'+k+'"><b>'+fmt(sum(k))+'</b>'+groups[k][0]+'</button>').join(''));
 html('filters',chips.map(k=>'<button class="chip" data-filter="'+k+'">'+groups[k][0]+'<span>'+fmt(sum(k))+'</span></button>').join(''));
 let focus=post?r=>roll(r)&&!fixed(r):ext?restored:r=>r.code===7;
 refresh(focus);
}
function refresh(focus){
 const voyage=$('voyage').value,q=$('query').value.trim().replace(/^#/,'');
 shown=rows.filter(r=>groups[filter][1](r)&&(!voyage||r.key===voyage)&&String(r.ix).includes(q));
 cursor=focus?Math.max(0,shown.findIndex(focus)):0;
 for(const el of document.querySelectorAll('[data-filter]'))el.setAttribute('aria-pressed',el.dataset.filter===filter);
 txt('count',fmt(shown.length)+' / '+fmt(rows.length)+' istek');
 render();
}
function label(r){
 if(tab==='capture')return fixed(r)&&roll(r)?tag('İkisi de','ok'):roll(r)?tag('Kayan','ok'):fixed(r)?tag('Sabit','ok'):r.cap[0]?tag('Geç','warn'):tag('Yok');
 if(r.watch)return tag('İzleme','warn');
 if(restored(r))return tag('Geri geldi','ok');
 if(novel(r))return tag('Yeni','ok');
 if(correct(r))return tag('Doğru','ok');
 if(wrong(r))return tag('Hata','warn');
 if(wrong(r,0))return tag('Eski hata','warn');
 if(lost(r))return tag('Kayıp','warn');
 if(ok(r))return tag('Çekimser','warn');
 if(reach(r))return tag('Kaçırdı','warn');
 return tag(r.mask?'10. hedef':'Uygun an yok');
}
function render(){
 const page=Math.floor(cursor/size),start=page*size;
 $('before').disabled=!page;$('after').disabled=start+size>=shown.length;$('save').disabled=!shown.length;
 txt('pages',(shown.length?page+1:0)+' / '+Math.ceil(shown.length/size));
 const items=shown.slice(start,start+size).map((r,i)=>{
   const sub=tab==='capture'?'Kapanmış kesit':tab==='prior'?'Seçilen '+(r.slot+1)+'. hedef':'Ölçülen '+fmt(r.y[r.slot],3)+' °/s';
   const trail=tab==='capture'?(r.cap[1]?fmt(r.cap[1][0],1)+' ms':''):r.v.map((a,j)=>!a[0]?'–':ok(r)?'✓':'×').join(' › ');
   return '<button class="item" data-index="'+(start+i)+'" aria-pressed="'+(start+i===cursor)+'"><b>'+(tab==='external'?'85 km':r.key)+' · #'+r.ix+'</b><span class="badge">'+label(r)+'</span><small>'+sub+'</small><small class="v">'+trail+'</small></button>';
 }).join('');
 html('list',items||'<div class="empty">Eşleşen istek yok.</div>');
 const active=$('list').querySelector?.('[aria-pressed=true]');
 if(active){
  const box=$('list').getBoundingClientRect(), item=active.getBoundingClientRect();
  if(item.bottom>box.bottom)$('list').scrollTop+=item.bottom-box.bottom;
  if(item.top<box.top)$('list').scrollTop+=item.top-box.top;
 }else $('list').scrollTop=0;
 if(!shown.length){html('detail','<div class="empty">Başka bir blok veya seyir seçin.</div>');return}
 const r=shown[cursor];
 const heading='<div class="bottom"><div><div class="kicker">'+(tab==='capture'?'Kayıt teslimi':'Karar incelemesi')+'</div><h2>'+(tab==='external'?'85 km':r.key)+' · Blok '+r.ix+'</h2></div><div class="flex">'+label(r)+'<button class="arrow" aria-label="Önceki istek" data-move="-1" '+(!cursor?'disabled':'')+'>←</button><button class="arrow" aria-label="Sonraki istek" data-move="1" '+(cursor+1>=shown.length?'disabled':'')+'>→</button></div></div>';
 html('detail',heading+(tab==='capture'?capture(r):predict(r)));
 if(tab!=='capture')pickTarget(r.slot);
}
function why(r){
 if(tab==='external'){
  if(wrong(r,0))return 'V1.8 önceden ölçüm önerdi ama gerçekleşen hareket sınırı aştı. Sonraki iki sürüm çekimser kaldı.';
  if(lost(r)&&!correct(r))return 'V1.8 bu hedefi doğru önerdi. Son iki sürümde onay koşulları karşılanmadı. Geri kazanılamayan iki doğru öneriden biri.';
  if(correct(r)&&!correct(r,1))return (restored(r)?'V1.8’in doğru önerisi geri geldi. ':'Önceki iki sürüm çekimserdi. ')+'V1.10 geçmiş sonuçlara göre ayarlanan Wave hata payını kullandı. Aşım skoru ayrı bir engel olarak uygulanmadı.';
  if(correct(r))return 'Üç sürüm de aynı hedefi önceden önerdi. Ölçülen hareket ve bekleme süresi iki sınırı da karşıladı.';
 }
 if(r.code===7)return 'Son dört blokta hareket azaldı ve eşik aşağı yönde geçildi. Altı eksenli ağın üst tahmini '+fmt(r.six[1],4)+' °/s ile sınırın hemen altında kaldı. Önceki iki sürüm çekimserdi.';
 if(r.watch)return 'Altı eksenli ağın üst tahmini '+fmt(r.six[1],3)+' °/s ile sınırı aştı. Sistem izlemeye aldı. Olumlu öneri sayılmadı.';
 if(r.code===2)return 'Ham jiroskop modeli ile Wave aynı hedefi destekledi. V1.9 ve V1.10 bu anda ölçüm önerdi.';
 if(!reach(r))return r.mask?'Sadece 10. hedef uygundu. Zamanlayıcı dokuz hedefle sınırlı olduğu için bu fırsat erişim dışıydı.':'İlk dokuz hedefin hiçbirinde hareket ve ek bekleme sınırları birlikte sağlanmadı.';
 if(!ok(r))return 'Uygun süre ve hareket koşullarını sağlayan başka bir hedef vardı. Zamanlayıcı o hedefi seçmedi. Karardan sonra tekrar denenmedi.';
 return r.code===3?'Seçilen hedef sonradan uygun çıktı. Modellerin onay koşulları birlikte sağlanmadı.':r.code===4?'Seçilen hedef sonradan uygun çıktı. Karar anında nokta tahmini 1,50 °/s sınırını aştı.':'Seçilen hedef sonradan uygun çıktı. Tahminin belirsizliği nedeniyle sistem çekimser kaldı.';
}
function predict(r){
 const ext=tab==='external',s=r.slot;
 let out='<div class="why">'+why(r)+'</div><div class="scroll"><table><thead><tr><th>Sürüm</th><th>Tahmin</th><th>Üst tahmin</th><th>Öneri</th></tr></thead><tbody>';
 r.v.forEach((a,j)=>{out+='<tr><td>'+versions[j]+'</td><td>'+fmt(a[1],3)+'</td><td>'+fmt(a[2],3)+'</td><td>'+(!a[0]?tag('Çekimser'):ok(r)?tag('Doğru','ok'):tag('Hatalı','warn'))+'</td></tr>'});
 out+='</tbody></table></div>';
 const max=Math.max(2,...r.y.slice(0,9))*1.04;
 out+='<section class="chart"><div class="bottom"><h3>Gerçek hareket · °/s</h3><span class="legend">Yeşil uygun · Kesikli çizgi 1,50 °/s</span></div><div class="plot">';
 for(let i=0;i<9;i++){
   const h=100*r.y[i]/max;
   out+='<button class="bar '+(ok(r,i)?'ok ':'')+(s===i?'chosen':'')+'" data-target="'+i+'" aria-label="'+(i+1)+'. hedef, '+fmt(r.y[i],4)+' derece/saniye'+(i===s?', seçilen hedef':'')+'"><span><b style="height:'+h+'%"></b></span><small>'+(s===i?'◆ ':'')+(i+1)+'</small></button>';
 }
 out+='<div class="limit" style="top:'+(8+83*(1-1.5/max))+'px"></div></div><p id="readout" aria-live="polite"></p><p>◆ Seçilen '+(s+1)+'. hedef · Blok '+(r.ix+s+2)+' · '+fmt(r.y[s],3)+' °/s · '+fmt(r.t[s],1)+' ms ek bekleme</p></section>';
 out+='<div class="extras">'+metric('Gerçekleşen',fmt(r.y[s],3)+' °/s')+(ext?metric('Geçmiş istek',r.past)+metric('Pay çarpanı',fmt(r.mult,3)):metric('Hedefe kalan',fmt(r.lead,1)+' ms')+metric('Son işlem',fmt(r.last,3)+' ms'))+'</div>';
 let note=ext?'V1.10 blok yolunda üst tahmin, model karışımına geçmişle ayarlanan Wave payı eklenerek hesaplandı. Kaynak saati nominaldir.':'Hedefe kalan süre son gözlemden hedefin ilk örneğine kadardır. Son işlem yalnız son karar adımının CPU süresidir.';
 if(r.hand)note+=' Ayrı akış denemesinde '+(r.hand[3]+1)+'. hedef için '+(r.hand[0]?'yazılım teslimi yapıldı':r.hand[4]?'öneri verildi ancak teslim edilmedi':'öneri verilmedi')+'. Son adım ve teslim denetimi '+fmt(r.hand[1],3)+' ms sürdü.';
 else note+=' Erken öneriler yazılımın teslim denetiminden önce sayıldı.';
 return out+'<p class="foot">'+note+'</p>';
}
function pickTarget(i){
 const r=shown[cursor];
 for(const b of document.querySelectorAll('[data-target]'))b.setAttribute('aria-pressed',Number(b.dataset.target)===i);
 html('readout','<strong>'+(i+1)+'. hedef · '+fmt(r.y[i],4)+' °/s</strong> · '+fmt(r.t[i],2)+' ms · '+(ok(r,i)?'Uygun':'Sınır aşıldı')+(r.slot===i?'':' · Yalnız inceleme'));
}
function metric(label,value){return '<div>'+label+'<b>'+value+'</b></div>'}
function capture(r){
 let [a,b]=r.cap,explain=roll(r)&&!fixed(r)?'Kaydırma daha erken kapanan bir kesit buldu. Sabit blok 900 ms sınırını aştı.':fixed(r)&&!roll(r)?'On okuma hareket sınırını sağladı, fakat tam süre koşuluyla birlikte uygun bir kesit bulunamadı.':roll(r)?'İki yöntem de kaydın bir kesitini zamanında teslim etti. Farklı bitiş anları seçebilirler.':a?'Sabit blok süresi geçti. Kaydırmalı yöntemde zamanında uygun bir kesit bulunamadı.':'İki yöntemde de teslim edilebilir bir kesit bulunamadı.';
 const record=(title,accepted,wait,details)=>'<div class="record"><div class="bottom"><h3>'+title+'</h3>'+tag(accepted?'Teslim':wait?'Geç':'Yok',accepted?'ok':wait?'warn':'')+'</div><div class="meter '+(!accepted?'late':'')+'"><b style="width:'+Math.min(100,(wait||0)/9)+'%"></b></div><div class="bottom sm"><strong>'+(wait?fmt(wait,2)+' ms':'Kesit yok')+'</strong><p>900 ms sınırı</p></div><p class="foot">'+details+'</p></div>';
 let out='<div class="why">'+explain+'</div>';
 out+=record('On okumalık sabit blok',fixed(r),a?.[1],a?'Hedef '+(a[4]+1)+' · RMS '+fmt(a[2],4)+' °/s. İlk ve son okuma arasında '+fmt(a[3],2)+' ms geçti.':'Dokuz sabit hedefte eşleşme yok.');
 out+=record('Tam 100 ms · Kaydırmalı',roll(r),b?.[0],b?'On okuma RMS '+fmt(b[1],4)+' °/s. Süre ağırlıklı RMS '+fmt(b[2],4)+' °/s. '+b[3]+' okuma süreye katkı yaptı. '+b[4]+'. denetimde durdu.':'Her iki koşulu sağlayan kesit süre içinde kapanmadı.');
 return out+'<p class="foot">İstekten sonraki 10 okuma hazırlığa ayrıldı. Sabit blok yöntemi ilk eşleşmede, kaydırmalı yöntem her iki değer de uygun olduğunda durdu. Geriye dönük en sakin an seçilmedi.</p>';
}
function download(){
 const post=tab==='capture';
 const columns=post?['seyir','istek','sabit_teslim','sabit_ms','sabit_rms','kayan_teslim','kayan_ms','kayan_rms10','kayan_rms100']:['seyir','istek','ilk9_uygun','hedef_sira','hedef_uygun','gercek_rms','ek_bekleme_ms','v18_oneri','v19_oneri','v110_oneri','v110_izleme','v110_tahmin','v110_ust_tahmin'];
 let lines=[columns.join(',')];
 for(const r of shown){
   const last=post?[+fixed(r),r.cap[0]?.[1],r.cap[0]?.[2],+roll(r),r.cap[1]?.[0],r.cap[1]?.[1],r.cap[1]?.[2]]:[+reach(r),r.slot+1,+ok(r),r.y[r.slot],r.t[r.slot],...r.v.map(a=>a[0]),r.watch||0,...r.v[2].slice(1)];
   lines.push([r.key,r.ix,...last].join(','));
 }
 const blob=new Blob([lines.join('\r\n')+'\r\n'],{type:'text/csv;charset=utf-8'});
 const link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download='stabil-110-'+tab+'-'+filter+'.csv';
 document.body.appendChild(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(link.href),2000);
}
function move(pos){
 if(pos<0||pos>=shown.length)return;
 cursor=pos;render();
 if(window.matchMedia('(max-width:860px)').matches)$('detail').scrollIntoView({block:'start'});
}
document.addEventListener('keydown',event=>{
 if(event.altKey||event.ctrlKey||event.metaKey||!shown.length)return;
 const b=event.target.closest('button');if(!b)return;
 const a=b.dataset,change={ArrowLeft:-1,ArrowRight:1,ArrowUp:-1,ArrowDown:1}[event.key];
 if(!change)return;
 if(a.index!==undefined||a.move){
   event.preventDefault();
   cursor=Math.max(0,Math.min(shown.length-1,cursor+change));render();
   document.querySelector('[data-index="'+cursor+'"]').focus({preventScroll:true});
 }else if(a.target!==undefined){
   event.preventDefault();
   const idx=Math.max(0,Math.min(8,Number(a.target)+change));
   pickTarget(idx);document.querySelector('[data-target="'+idx+'"]').focus({preventScroll:true});
 }
});
document.addEventListener('click',event=>{
 const b=event.target.closest('button');if(!b)return;
 const a=b.dataset;
 if(a.tab)selectTab(a.tab);
 else if(a.filter){filter=a.filter;refresh()}
 else if(a.index!==undefined||a.move){
   move(a.move?cursor+Number(a.move):Number(a.index));
   const focus=a.move?'[data-move="'+a.move+'"]:not(:disabled)':'[data-index="'+cursor+'"]';
   (document.querySelector(focus)||$('detail')).focus({preventScroll:true});
 }
 else if(a.target!==undefined)pickTarget(+a.target);
 else if(b.id==='before'||b.id==='after'){cursor=(Math.floor(cursor/size)+(b.id==='before'?-1:1))*size;render()}
 else if(b.id==='reset'){filter='all';$('voyage').value='';$('query').value='';refresh()}
 else if(b.id==='save')download();
});
$('voyage').addEventListener('change',()=>refresh());
$('query').addEventListener('input',()=>refresh());
html('source','Bahrirota · <b>'+(D.local?'Yerel önizleme':D.sources[2].device+' CPU')+'</b> · Çevrimdışı');
let methods='<p>Bu sayfa kayıtlı kararları karşılaştırır. Canlı sensör bağlantısı veya yeni çıkarım kullanmaz. İstek numarası her seyirdeki ilk karar bloğudur. Bir adım nominal 100 ms sürer. Seçimden sonra bir blok hazırlık vardır. Bir sonraki blokta hareket ölçülür.</p>';
methods+='<p>Üç eksenli açısal hızın RMS değeri en çok 1,50 °/s ve ilk hedefe göre ek bekleme en çok 900 ms ise hedef uygundur. Seçilebilen ilk dokuz hedefe bakılır. Onuncu hedef yalnız denetim içindir. On hedef üzerinden H2OmniX’te 20, 85 km’de 154 uygun fırsat görülür. Dokuz hedefle bunlar 19 ve 143 isteğe iner. Grafikteki gerçekleşen hareketler seçimden sonra ölçülür.</p>';
methods+='<p>Karşılaştırmada her sürümün kendi seçimiyle gerçek hedef eşleştirilir. Bu iki grupta üç sürüm aynı anı seçmiştir. Öneri verilmeyen uygun seçimler doğru erken öneri sayılmaz. Kartın işlem süresi, teslim süresi ve fiziksel tetikleme ayrıca doğrulanmalıdır. Sürekli kayıtta 900 ms sınırı doğrudan istekten başlar.</p>';
if(D.hand)methods+='<p>Kesintisiz kayıt tekrarı '+D.hand.requests+' istek içerdi. Bu ayrı akışta '+D.hand.positive+' olumlu karar ve '+D.hand.delivered+' yazılım teslimi görüldü. '+D.hand.correct+' teslim denetimleri geçti. İşlem gerçek CPU süresini içerir, boşta geçen zaman çıkarılmıştır.</p>';
methods+='<p>Gösterilen değerler yuvarlanır. Sınıflandırmada yuvarlanmamış değerler kullanılır. CSV yalnız mevcut filtreye uyan istekleri içerir. Erken öneri sütunları kararları gösterir. Bu sürümlerin geliştirilmesinde aynı seyirler incelendi. Diğer gruplarda hatalar var.</p>';
methods+='<h3>Karar dosyaları · SHA-256</h3>'+D.sources.map((s,i)=>'<p>'+versions[i]+' · '+s.device+'<code>'+s.file+'</code><code>'+s.sha+'</code></p>').join('');
methods+='<h3>Teslim ve başlangıç denetimleri</h3><code>docs/v110/buffer/requests.csv</code><code>docs/v110/window/summary.csv</code>'+(D.shift?'<code>docs/v110/shifts/summary.json</code>':'');
html('method',methods);
selectTab('prior');
</script>
</body></html>
'''


if __name__=='__main__':
    main()
