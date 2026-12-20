"""Generate the offline V1.9 decision audit. Read stored runs only, never run a model."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import struct

import numpy as np

from .replay18 import cases
from .replay16 import LIMIT, DEADLINE

ROOT = Path(__file__).resolve().parents[1]
CURRENT = ROOT / 'docs/v19/board'
PREVIOUS = ROOT / 'docs/v18/board'
DEST = ROOT / 'STABIL-V19.html'
COLUMNS = ('ix slot yes mu upper first selected delay possible compute_ms model base_yes '
           'base_mu base_upper risk scale q wave_weight stop_weight physics_weight hf '
           'hf_prob hf_mu hf_upper reason total_ms max_step_ms past reachable earlier '
           'sparse mix physical wave residual strong lead_ms last_step_ms').split()
# Float32 is for plotting only. Store exact cut-off tests in two ten-bit masks.
# x, calm, on time, 10 RMS, 2 decisions, 2 x [estimate, upper, wait],
# completed, model/reason bits, risk, scale, q, HF probability, lead and
# decision step duration, mixed and V1.7 estimates, three weights.
ROW = struct.Struct('<IHH10f2B6fBH8f3H')
GROUPS = {
    'prior': ('H2OmniX 01–05', 'Bu beş kayıt geliştirmede görüldü. Sonuçlar başka teknelere genelleme kanıtı sunmuyor.'),
    'seen': ('H2OmniX 12–13', 'Aynı tekneden iki farklı seyir.'),
    'holdout': ('CANOE · Dört kesit', 'Daha önce hata analizi yapılan dört kesit.'),
    'canoe17': ('CANOE · Son kesitler', 'İki seyirden sonraki bölümler. İsteklerin çoğu tek seyirden.'),
    'fresh': ('CANOE · Devam', 'Önceki sürümlerde değerlendirilen dört kayıt parçası.'),
    'legacy': ('Ana kıyas', 'Pohang ve CANOE kayıtları. Bazı seyirler diğer gruplarda da var.'),
    'novel': ('Valkyrie VI', 'Tekneye sabitlenmiş Xsens cihazından yaklaşık 40 Hz hareket kaydı.'),
    'external': ('85 km · Yüzey teknesi', 'Tek seyir. Zamanlar nominal 40 Hz üzerinden hesaplandı.'),
    'seafar': ('Seafar', 'Çoğunlukla sakin tek seyir. Blok başına tek örnek var.'),
    'mito': ('MITO 31', 'Açısal hızlar yönelimden hesaplandı. Türev gürültüyü artırabilir.'),
}


def read(folder, version):
    raw = (folder / 'trace.npz').read_bytes()
    meta = json.loads((folder / 'metrics.json').read_text(encoding='utf8'))
    device = meta['board']
    if not isinstance(device, str) or not re.fullmatch(r'[A-Za-z0-9 ._+()-]{1,52}', device):
        raise ValueError('invalid board name')
    if version == 'v19' and meta.get('columns', COLUMNS)[:len(COLUMNS)] != COLUMNS:
        raise ValueError('unexpected V1.9 columns')
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        traces = {k[len(version)+1:]: z[k] for k in z.files if k.startswith(version+'.')}
    return traces, {'device':device, 'sha':hashlib.sha256(raw).hexdigest()}


def validate(r, ix, y, t, current):
    n = len(ix)
    width = len(COLUMNS) if current else 17
    if (not n or r.ndim != 2 or r.shape[0] != n or r.shape[1] < width or
            not np.isfinite(r[:, :width]).all() or not np.array_equal(r[:,0],ix)):
        raise ValueError('bad shape, index or numeric value')
    if (not np.isin(r[:,1],np.arange(9)).all() or not np.isin(r[:,2],[0,1]).all()
            or not np.isin(r[:,10],[0,1,2]).all() or (r[:,9] < 0).any()):
        raise ValueError('invalid selection')
    target = (np.arange(n),r[:,1].astype(int))
    good = (y <= LIMIT) & (t <= DEADLINE)
    checks = [(5,y[:,0]),(6,y[target]),(7,t[target]),(8,good.any(axis=1))]
    if current:
        checks.append((28,good[:,:9].any(axis=1)))
    for j,expected in checks:
        if not np.array_equal(r[:,j],expected):
            raise ValueError('independent targets disagree in column '+str(j))
    if current:
        if (not np.isin(r[:,[11,20,29,30,35]],[0,1]).all() or not np.isin(r[:,24],np.arange(7)).all()
                or np.any(r[:,27] % 1) or (r[:,27] < 0).any() or (r[:,27]>255).any()
                or not np.allclose(r[:,17:20].sum(axis=1),1,atol=1e-5)
                or np.any(r[:,[14,17,18,19,21]] < 0) or np.any(r[:,[14,17,18,19,21]] > 1)
                or (r[:,[25,26,36,37]] < 0).any()):
            raise ValueError('invalid V1.9 diagnostic')
        if not np.array_equal(r[:,2],np.isin(r[:,24],[1,2,6])):
            raise ValueError('decision and reason disagree')
        hf = r[:,20]==1
        uses_hf = hf & ~np.isin(r[:,24],[1,6])
        if (np.any((r[:,24] == 2) & ~hf) or np.any(r[:,29]!=0)
                or np.any((r[:,35]==1) & ~hf) or np.any((r[:,36]>0) != hf)
                or not np.array_equal(r[uses_hf,3:5],r[uses_hf,22:24])):
            raise ValueError('inconsistent specialist evidence')
        recent = []
        for row in r:
            if row[27]==0:
                recent.clear()
            if row[30] != (len(recent)>=12 and 4*sum(recent)<len(recent)):
                raise ValueError('invalid prior frequency')
            recent = recent[-23:] + [row[13]<=LIMIT]
    else:
        veto = r[:,15] == 1
        if (not np.isin(r[:,15],[0,1]).all() or (veto & (r[:,10]==0)).any()
                or not np.array_equal(r[:,2],(r[:,4]<=LIMIT) & ~veto)):
            raise ValueError('invalid V1.8 recommendation')


def encode(ix,y,t,old,new):
    """A fixed-width little-endian row per request. No positions or raw IMU data."""
    if (y.shape != (len(ix),10) or t.shape != y.shape or not np.isfinite(y).all()
            or not np.isfinite(t).all() or (y<0).any() or (t<0).any() or (np.diff(t,axis=1)<=0).any()):
        raise ValueError('invalid outcome windows')
    validate(old,ix,y,t,False)
    validate(new,ix,y,t,True)
    if not np.array_equal(old[:,1],new[:,1]):
        raise ValueError('V1.8 timing was not preserved')
    bits = 1 << np.arange(10)
    calm,on_time = (y<=LIMIT) @ bits,(t<=DEADLINE) @ bits
    blob = bytearray()
    for j,(a,b) in enumerate(zip(old,new)):
        flags = (int(b[10]) | int(b[20])<<2 | int(b[24])<<3 |
                 int(a[3]>LIMIT)<<8 | int(a[4]>LIMIT)<<9 | int(b[11])<<10 |
                 int(b[30])<<11 | int(b[35])<<12 | int(b[37]+20>b[36])<<13)
        blob.extend(ROW.pack(int(ix[j]), calm[j], on_time[j], *y[j],
                    int(a[1]+16*a[2]),int(b[1]+16*b[2]),
                    a[3],a[4],a[7],b[3],b[4],b[7],int(b[27]),flags,
                    *b[14:17],b[21],b[36],b[37],b[31],b[33],
                    *(np.rint(b[17:20]*65535).astype(int))))
    return base64.b64encode(blob).decode('ascii')


def timing(a,b):
    return [float(np.percentile(x,95)) if np.all(x>0) else None for x in (a[:,16],b[:,25])]


def payload(previous=PREVIOUS,current=CURRENT):
    a,old = read(previous,'v18')
    b,new = read(current,'v19')
    groups = {}
    required = set()
    for group,(title,note) in GROUPS.items():
        trips = []
        for name,ix,_,y,t in cases(group):
            if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_. -]*', name):
                raise ValueError('invalid voyage name')
            key = group+'.'+name
            required.add(key)
            trips.append({'name':name,'rows':encode(ix,y,t,a[key],b[key]),'time':timing(a[key],b[key])})
        if not trips:
            raise ValueError('empty group')
        times = timing(*(np.vstack([z[group+'.'+p['name']] for p in trips]) for z in (a,b)))
        groups[group] = {'title':title,'note':note,'trips':trips,'time':times}
    if required != set(a) or required != set(b):
        raise ValueError('mismatched groups')
    return dict(groups=groups,old=old,new=new,row=ROW.size,limit=LIMIT)


def generate(dest=DEST,current=CURRENT,previous=PREVIOUS):
    bundle = payload(previous,current)
    raw = json.dumps(bundle,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    if '<' in raw or TEMPLATE.count('/* STABIL_DATA */null')!=1:
        raise ValueError('unsafe data')
    page = TEMPLATE.replace('/* STABIL_DATA */null',raw)
    dest.write_text(page,encoding='utf8')
    print('V1.9',bundle['new']['device'],len(bundle['groups']),'groups',len(page.encode()),'bytes')


TEMPLATE = r"""<!doctype html>
<html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bahrirota STABIL · Ölçüm kararları V1.9</title>
<style>
:root{--ink:#122d40;--blue:#274a71;--teal:#006858;--gold:#924f18;--violet:#64539b;--line:#dbe4e6;--muted:#52697a}
*{box-sizing:border-box}html{scroll-padding-top:14px}body{margin:0;background:#edf2f3;color:var(--ink);font:15px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums}
button,select,input{font:inherit;color:inherit}button,select,input[type=number]{border:1px solid #bfced2;background:white;border-radius:8px;padding:8px 11px;font-size:14px;min-height:38px}button,summary,select,input[type=range]{cursor:pointer}button{font-weight:600}button:hover:enabled,select:hover{border-color:var(--teal);color:var(--teal)}
button:disabled{cursor:default;opacity:.45}button.cta{background:#f0fffa;border:0;color:#004e42}button.cta:hover{background:#b5f7e4}:focus-visible{outline:3px solid #d58e2d;outline-offset:2px}
h1,h2,h3,p{margin:0}h1{font-size:clamp(26px,3vw,36px);letter-spacing:-.035em;line-height:1.13;font-weight:690}h2{font-size:21px;letter-spacing:-.025em;line-height:1.25}h3{font-size:16px}
.wrap{max-width:1272px;margin:0 auto;padding:0 24px}.row,.heading,.tools{display:flex;justify-content:space-between;align-items:center;gap:14px;flex-wrap:wrap}
header{padding:19px 0;background:#fff}.logo{display:flex;gap:9px;align-items:center;font-size:17px;letter-spacing:.025em;font-weight:760}.logo b{color:var(--teal);font-size:14px;font-weight:650;letter-spacing:.05em;padding-left:12px;border-left:1px solid var(--line)}
#source{font-size:13px;color:var(--muted);font-weight:550}.hero{margin:20px 0 16px;background:#0e3449;color:#fff;border-radius:17px;position:relative;overflow:hidden;padding:27px 30px}.hero svg{height:100%;width:45%;position:absolute;right:0;top:0;pointer-events:none}
.hero .row{position:relative}.hero p{color:#d7eeef;font-size:15px;margin-top:10px;max-width:745px}.kicker,.mini{text-transform:uppercase;font-size:11px;font-weight:720;letter-spacing:.105em;color:var(--muted)}.hero .kicker{color:#87e7d0;margin:0 0 9px}
.cols{display:grid;grid-template-columns:minmax(0,1.54fr) minmax(350px,1fr);gap:16px}.card{background:white;border:1px solid var(--line);border-radius:15px;min-width:0;padding:22px;box-shadow:0 2px 5px #123d4704}.sub,.caption,.hint{color:var(--muted);font-size:13px}.sub{margin-top:5px}.caption{margin:12px 0 0}.hint{margin:8px 0}
.scroll{overflow-x:auto;margin:12px -6px 0}table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:right;font-size:13px}th,td{padding:10px 7px;border-bottom:1px solid #e8eeee}tr:last-child td{border-bottom:none}th{font-size:12px;font-weight:550;color:var(--muted)}tr th:first-child,tr td:first-child{text-align:left}td button{font-size:inherit;display:block;border:none;min-height:0;text-align:left;background:none;color:inherit;padding:0}td b{font-weight:650}td em{font-style:normal;color:#637583;padding:0 3px}tbody tr{cursor:pointer}tbody tr:hover{background:#f1f6f6}tbody tr.sel{background:#dbf4eb;box-shadow:inset 3px 0 #00816c}tbody tr.sel td:first-child,tbody tr.sel button{color:var(--teal)}.up{color:var(--teal)}.down{color:var(--gold)}
.headline{display:flex;align-items:center;gap:10px;margin-top:4px;justify-content:space-between}.badge{display:inline-block;border-radius:7px;background:#e8f1f4;color:#33526a;padding:4px 8px;font-size:12px;font-weight:600;white-space:nowrap}.key{display:flex;gap:15px;font-size:12px;color:var(--muted);margin-top:12px}.key b:before{content:"";display:inline-block;border-radius:3px;width:10px;height:10px;margin-right:5px;background:var(--c)}
.pair{margin:11px 0}.pair .row{font-size:13px;font-weight:580}.pair strong{white-space:nowrap}.bars{display:grid;gap:2px;margin-top:5px}.bars i{display:block;background:#eaf0f2;border-radius:2px;height:5px;position:relative}.bars i:before{content:"";display:block;width:var(--w);height:100%;background:var(--c);border-radius:inherit}
.message{font-size:14px;background:#ebf5f3;color:#174b48;border-radius:9px;padding:12px 14px;margin:13px 0 9px}.message p+p{margin-top:8px}.small{font-size:12px;line-height:1.5;color:var(--muted)}#summary{margin-bottom:0}
#inspect{margin:16px 0}.tools{gap:10px;justify-content:flex-start}.tools label{display:flex;flex-direction:column;gap:4px;font-size:12px;font-weight:600;color:var(--muted);max-width:100%}.tools select{font-weight:450;color:var(--ink);max-width:100%}.tools{margin:14px 0 0}#picker{display:none}
#seekbar{display:flex;gap:10px;align-items:center;margin:15px 0;border-top:1px solid var(--line);padding-top:15px}#seekbar input[type=range]{min-width:64px;flex:1;accent-color:var(--teal)}#seekbar input[type=number]{max-width:84px;text-align:right;padding:7px}#seekbar button{font-size:18px;padding:4px 13px}#id{font-size:13px;color:var(--blue);font-weight:600}
.detail{display:grid;grid-template-columns:1.18fr 1fr;gap:20px}.detail>div{min-width:0}.outcome{border:1px solid var(--line);padding:15px 16px;border-radius:11px}.chart{margin-top:10px}.chart svg{display:block;width:100%;height:auto;overflow:visible}.chart text{font-family:inherit;fill:#446276;font-size:12px}.chart .focus{fill:#0d544e;font-weight:700}.chart [role=button]{cursor:pointer}.chart [role=button]:focus-visible rect{outline:none;stroke:#c9811b;stroke-width:2}.chart [role=button]:hover rect{fill:#2e91a511}
#readout{font-size:13px;color:#174b48;background:#edf6f5;text-align:center;padding:8px;border-radius:8px;margin-top:8px}
.decisions{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:11px 0}.decision{border-radius:10px;border:1px solid var(--line);padding:12px;min-width:0;border-top:3px solid var(--c)}.decision h3{font-size:15px;color:var(--c)}.decision p{font-size:13px;margin-top:5px}.decision .verdict{font-size:15px;font-weight:700}.decision .verdict.neutral{color:#52697a}.why{padding:11px 14px;background:#f1f5f9;font-size:14px;border-radius:10px;margin:8px 0}
#empty{padding:25px 10px;text-align:center}#empty button{margin:8px}#guide summary{text-align:left;font-size:17px;font-weight:600}.steps{padding:0 0 0 23px;margin:17px 0}.steps li{margin-bottom:8px;padding-left:5px}.steps li::marker{color:var(--teal);font-weight:bold}#guide p{margin-top:12px}code{overflow-wrap:anywhere;font-size:12px}
footer{font-size:12px;color:var(--muted);padding:22px 0 30px}noscript{display:block;background:#fff4d9;padding:20px}
@media(max-width:1100px){.cols{grid-template-columns:minmax(0,1fr)}.scroll{margin:10px -4px 0}#picker{display:flex}.detail{grid-template-columns:1fr 1fr}.tools{gap:6px}.card{padding:18px}}
@media(max-width:790px){.wrap{padding:0 12px}.detail{grid-template-columns:1fr}.hero{padding:20px}.hero .row{gap:10px}.hero p{font-size:14px}.hero svg{opacity:.45}.hero button{font-size:13px}.card{padding:15px}.heading{gap:8px}#seekbar{flex-wrap:wrap}#id{width:100%}.tools label{width:100%}#changes{width:100%}.tools select{width:100%}.decision{padding:9px}.decision p{font-size:12px}.decision .verdict{font-size:14px}#seekbar input[type=range]{min-width:45px}#seekbar button{padding:4px 8px}.outcome{padding:12px}td,th{padding:9px 6px}.logo{font-size:15px}.logo b{font-size:12px}.chart text{font-size:13px}.row{gap:8px}.scroll table{font-size:12px}.headline h2{font-size:19px}h2{font-size:19px}}
@media(max-width:480px){.scroll{max-height:none}.scroll td:last-child,.scroll th:last-child{display:none}.scroll td,.scroll th{font-size:11px;padding:9px 3px}.scroll td:first-child,.scroll th:first-child{white-space:normal;width:39%}.scroll td:first-child button{white-space:normal}.scroll th{position:sticky;top:0;background:#fff;z-index:1}.scroll td:first-child{position:sticky;left:0;background:#fff}.scroll tr.sel td:first-child{background:#dbf4eb}.hero{margin-top:12px}.tools{gap:10px}.card{padding:13px}.row .small{font-size:11px}}
@media print{body{background:#fff}.tools,.hero button,#csv,#seekbar button,#seekbar input{display:none!important}.card,.outcome{break-inside:avoid}.hero{margin:3px 0;background:white;color:var(--ink);padding:8px}.hero svg{display:none}.hero p,.hero .kicker{color:var(--muted)}.scroll{max-height:none;overflow:visible}.cols,.detail{display:block}.card{border-radius:0;margin-top:8px}td,th{padding:6px}.detail>div{break-inside:avoid}}
</style></head><body>
<header><div class="wrap row"><div class="logo">
<svg width="35" height="35" viewBox="0 0 40 40" aria-hidden="true"><rect width="40" height="40" fill="#0d394b" rx="11"/><path fill="white" d="M9 26L21 6L31 26L20 21Z"/><path d="M5 30Q10 26 15 30T25 30T35 30" fill="none" stroke="#6ee5c8" stroke-width="2" stroke-linecap="round"/></svg>
BAHRİROTA <b>STABIL · V1.9</b></div><div id="source"></div></div></header>
<noscript>Bu çevrimdışı panelin çalışması için tarayıcıda JavaScript etkin olmalı.</noscript>
<main class="wrap">
<section class="hero"><svg viewBox="0 0 600 160" preserveAspectRatio="none" aria-hidden="true"><g id="waves" stroke="#77ddcc" fill="none" stroke-width=".72" opacity=".42"></g></svg>
<div class="row"><div><div class="kicker" id="scope"></div><h1>Ölçüm için doğru an ne zaman?</h1>
<p>STABIL, teknenin açısal hızını izleyerek ölçüm için sakin bir an arar. V1.9, V1.8’in seçtiği anı korur. Yeni tahminler, sistemin o an için ölçüm önerip önermeyeceğini belirler.</p></div>
<button class="cta" id="how">V1.9’da ne değişti? ↓</button></div></section>
<div class="cols">
<section class="card"><div class="heading"><h2>Seyirlere göre sonuçlar</h2><span class="badge">V1.8 → V1.9</span></div>
<p class="sub">Bir grubu seçin. Hareket yüzdesi, ilk hedefe göre azalmayı gösterir.</p>
<div class="scroll"><table><thead><tr><th scope="col">Kayıt grubu</th><th scope="col">İstek</th><th scope="col">İsabet</th><th scope="col">Aşım</th><th scope="col">Hareket azalması</th></tr></thead><tbody id="rows"></tbody></table></div>
<p class="caption">İsabet, 900 ms içinde hareketin 1,50 °/s veya altında kaldığı bir hedefe verilen öneridir. Aşım bu hareket sınırının geçilmesidir. Canlı teslimde son karar adımına ayrıca 20 ms ayrılır. Aynı seyir birden fazla grupta yer alabilir.</p></section>
<section class="card" id="groupbox"><div class="mini">Seçili grup</div><div class="headline"><h2 id="groupTitle"></h2><span class="badge" id="n"></span></div>
<p class="sub" id="note"></p><div class="key"><b style="--c:#697da5">V1.8</b><b style="--c:#008069">V1.9</b><span>İlk 9 hedef</span></div>
<div id="funnel"></div><div class="message" id="summary" aria-live="polite"></div><p class="caption" id="timing"></p></section>
</div>
<section class="card" id="inspect">
<div class="heading"><div><div class="mini" id="selected"></div><h2>Kararları inceleyin</h2><p class="sub" id="changed"></p></div><button id="csv">Filtreyi indir · CSV</button></div>
<div class="tools">
<label id="picker">Kayıt grubu<select id="group"></select></label>
<label>Seyir<select id="trip"></select></label>
<label>İstekler<select id="filter"></select></label>
<label>V1.9 kararı<select id="reason"></select></label>
</div>
<div id="empty" hidden>Bu seçimde istek bulunamadı. <button id="reset">Tüm istekleri göster</button></div>
<div id="example"><div id="seekbar">
<button id="prev" aria-label="Önceki istek">←</button>
<input id="idx" type="number" min="1" step="1" aria-label="Filtre içindeki sıra">
<span id="total"></span><button id="next" aria-label="Sonraki istek">→</button>
<input id="slider" aria-label="İstek seçin" type="range" min="1" step="1"><b id="id"></b></div>
<div class="detail"><div><h3>Karar anında bilinenler</h3><div class="decisions" id="decisions"></div>
<div class="why" id="why"></div><p id="technical" class="small"></p></div>
<div class="outcome"><div class="row"><h3>Sonradan ölçülen hareket</h3><span class="small">Açısal hız · °/s</span></div>
<p class="sub">Yeşil sütunlar uygun anları gösterir. Ayrıntı için bir hedef seçin.</p>
<div id="graph" class="chart"></div><div id="readout" aria-live="polite"></div>
<p class="caption" id="verdict"></p></div></div>
</div></section>
<details id="guide" class="card"><summary>V1.9’da neler değişti? Yöntem, sınırlar ve kayıtlar</summary>
<ol class="steps">
<li><b>Hata ve risk tahmini.</b> Ayrı bir ağ beklenen hata büyüklüğünü ve 1,50 °/s sınırının aşılma riskini tahmin eder. Bu tahminler her koşul için geçerli bir güven garantisi vermez.</li>
<li><b>Tekneye uyum.</b> Belirsizlik payı, daha önce tamamlanan isteklerin sonuçlarına göre güncellenir.</li>
<li><b>Üç tahminin birleşimi.</b> V1.7, V1.6 ve fizik modelinin aynı hedef için ürettiği tahminlere öğrenilmiş ağırlıklar verilir.</li>
<li><b>100 Hz modeli.</b> Ham veri bulunan isteklerde son 80 jiroskop örneği değerlendirilir. Bir sonraki 10 örnek hazırlığa ayrılır. Sonraki 10 örneğin kareli ortalama kökü (RMS) hedef hareketi verir. V1.9 aynı anda hem 100 Hz modelinden en az %90 uygunluk olasılığı hem de V1.7’den en fazla 1,50 °/s tahmin ister.</li>
<li><b>Fizik modeli.</b> Sönümlü salınım yaklaşımı, açısal hız ve açısal ivme ile dönme hareketini kestirir.</li>
</ol>
<p><b>İki doğrulama yolu.</b> Ham sinyal varsa ve iki model uzlaşıyorsa 100 Hz modelinin üst değerinin sınırı geçmemesi ilk doğrulama yoludur. Son 12–24 tamamlanmış istekte V1.8 üst değerlerinin dörtte birinden azı sınır içindeyse bu yolda ayrıca V1.8 önerisi veya güçlü 100 Hz onayı gerekir. İkinci yolda birleşik tahminin üst değeri ve aşım riski denetlenir. Ham sinyal bulunmadığında yalnız birleşik tahmin ve ilgili güvenlik kontrolleri kullanılır.</p>
<p><b>Ölçütler.</b> Bir ölçümün zamanında sayılması için ilk hedefe göre ek bekleme en çok 900 ms olmalıdır. Zaman karşılaştırmasında 0,0001 ms tolerans vardır. Her iki sürüm de ilk dokuz hedef arasından seçim yapar. Onuncu hedef yalnız geniş fırsat hesabına girer. Hareket azalması, ilk hedefteki toplam RMS ile seçilen anlardaki toplam RMS arasındaki farkın ilk toplama oranıdır. Çekimser seçimler de bu hesaba girer. Ana kıyas tek başına çalıştı. Diğer V1.9 gruplarında aynı anda başka hesaplar da vardı. İşlem p95, istek başına toplam işlem süresinin 95. yüzdeliğidir. Sensör örneklerini bekleme süresini içermez.</p>
<p><b>Zaman farkları.</b> Son ham örnek ile hedef başlangıcı arasındaki süre kayıt zamanlarından hesaplanır. İşlemci bu aralığın bir bölümünü kullanır. Son karar adımından sonra hazırlık için en az 20 ms kalıp kalmadığını ayrıca gösteriyoruz. Hızlandırılmış kayıt tekrarı, sahadaki uçtan uca gecikmeyi ölçmez.</p>
<p><b>Kapsam.</b> Bunlar daha önce incelenmiş seyir kayıtları üzerinde geriye dönük sonuçlardır. İstekler birbirinden bağımsız sayılamaz. Kayıtlı hareketin tekrar işlenmesi, teknede canlı deneyi veya başka bir sensörün doğruluğundaki artışı kanıtlamaz. Kararlar kayıtlı tam değerlerden alınır. Ekran ve CSV’deki sayılar gösterim için yuvarlanır.</p>
<div id="sources"></div></details>
<footer class="row"><span>Bahrirota STABIL · bahriyazılım</span><span>Çevrimdışı karar incelemesi</span></footer>
</main>
<script>
'use strict';
const bundle=/* STABIL_DATA */null;
const $=id=>document.getElementById(id);
const groups=bundle.groups,names=['V1.8','V1.9'],colors=['#697da5','#008069'];
const reasonNames=['Temkinli seçim','Birleşik doğrulama','100 Hz ve V1.7 onayı','Öneri engellendi','Yüksek tahmin','Yetersiz doğrulama','Yeni birleşik öneri'];
const explanations=[
 'Zaman seçildi ancak ek kontroller öneri için yeterli kanıt sağlamadı.',
 'V1.8 önerisini birleşik tahminin üst değeri ve risk denetimi doğruladı.',
 'Ham jiroskop verisini değerlendiren 100 Hz modeli ölçüm önerisini destekledi.',
 'Risk veya modeller arası uyum denetimi öneriyi engelledi.',
 'Beklenen hareket sınırı aştığı için öneri verilmedi.',
 'Tahmin düşük olsa da ek doğrulama koşulları sağlanmadı.',
 'Birleşik hareket tahmini ve belirsizlik denetimi yeni bir öneriye izin verdi.'
];
const formats=[0,1,2,3,4,5,6].map(n=>new Intl.NumberFormat('tr-TR',{minimumFractionDigits:n,maximumFractionDigits:n}));
const fmt=(x,d=0)=>formats[d].format(x);
const speed=x=>fmt(x,Math.abs(x-1.5)<.005&&x!==1.5?6:2);
const ms=t=>fmt(1000*t,Math.abs(t-.9)<.001?3:1);
const pct=x=>'%'+fmt(100*x,1);
const count=(rows,f)=>rows.reduce((n,r)=>n+Number(f(r)),0);
const sum=(rows,f)=>rows.reduce((n,r)=>n+f(r),0);
const bit=(mask,slot)=>!!(mask & (1<<slot));
function tripName(key){
 if(key==='04'||key==='05')return 'Pohang '+key;
 return ({drift:'Sürüklenme',run_turn:'Sürat ve dönüş',turn:'Dönüş',seafar:'Seafar',valkyrie:'Valkyrie VI',zenodo18390431:'85 km kaydı'})[key]||
  key.replace(/^tail-/,'Son · ').replace(/^suffix-/,'Devam · ');
}
function unpack(trip){
 const raw=Uint8Array.from(atob(trip.rows),s=>s.charCodeAt(0)),v=new DataView(raw.buffer);
 let p=0,out=[];
 const u8=()=>v.getUint8(p++),u16=()=>v.getUint16((p+=2)-2,true),u32=()=>v.getUint32((p+=4)-4,true),f=()=>v.getFloat32((p+=4)-4,true);
 while(p<raw.length){
   const start=p,ix=u32(),calm=u16(),time=u16(),values=Array.from({length:10},f);
   const [a,b]=[u8(),u8()].map(code=>{
    const slot=code&15,yes=!!(code&16),mu=f(),upper=f(),wait=f();
    const good=bit(calm&time,slot),bad=yes&&!bit(calm,slot),late=yes&&!bit(time,slot);
    return {slot,yes,mu,upper,wait,bad,late,good,hit:yes&&good,v:values[slot]};
   });
   const past=u8(),flags=u16(),model=flags&3,hf=!!(flags&4),reason=(flags>>3)&31;
   a.high=!!(flags&256);a.uncertain=!!(flags&512);
   const base=!!(flags&1024),sparse=!!(flags&2048),strong=!!(flags&4096),short=hf&&!!(flags&8192);
   const risk=f(),scale=f(),q=f(),prob=f(),lead=f(),last=f(),mix=f(),wave=f(),weights=[u16(),u16(),u16()].map(x=>x/65535);
   if(p-start!==bundle.row)throw Error('Geçersiz kayıt uzunluğu');
   out.push({trip:trip.name,ix,calm,time,values,a,b,past,model,hf,reason,risk,scale,q,prob,base,sparse,strong,short,lead,last,mix,wave,weights,
             opp:!!(calm&time&511),wide:!!(calm&time),flip:a.yes!==b.yes});
 }
 return out;
}
function stats(rows){
 const base=sum(rows,r=>r.values[0]);
 return ['a','b'].map(k=>({
   n:rows.length,opp:count(rows,r=>r.opp),wide:count(rows,r=>r.wide),
   picked:count(rows,r=>r[k].good),offer:count(rows,r=>r[k].yes),hit:count(rows,r=>r[k].hit),
   bad:count(rows,r=>r[k].bad),late:count(rows,r=>r[k].late),
   gain:base?100*(1-sum(rows,r=>r[k].v)/base):null,wait:1000*sum(rows,r=>r[k].wait)/rows.length
 }));
}
const filters=[
 ['all','Tüm istekler',r=>true],
 ['flip','Öneri kararı değişti',r=>r.flip],
 ['sparse','Sınır içi tahminler seyrek',r=>r.sparse],
 ['lead','Hazırlık süresi yetersiz',r=>r.b.yes&&r.short],
 ['latency','Son adımı 20 ms’yi aşan öneriler',r=>r.b.yes&&r.last>20],
 ['strong','Güçlü 100 Hz sinyali',r=>r.strong],
 ['new','Yeni isabet',r=>r.b.hit&&!r.a.hit],
 ['lost','Kaybedilen isabet',r=>r.a.hit&&!r.b.hit],
 ['fixed','Önlenen aşım',r=>r.a.bad&&!r.b.bad],
 ['extra','Yeni aşım',r=>r.b.bad&&!r.a.bad],
 ['bad','V1.9 sınır aşımı',r=>r.b.bad],
 ['late','V1.9 geç öneri',r=>r.b.late],
 ['offer','V1.9 öneri verdi',r=>r.b.yes],
 ['held','Uygun seçim, çekimser',r=>r.b.good&&!r.b.yes],
 ['miss','Uygun hedef seçilmedi',r=>r.opp&&!r.b.good],
 ['none','İlk 9 hedefte fırsat yok',r=>!r.opp],
 ['hf','100 Hz verisi var',r=>r.hf]
];
let current,all=[],visible=[],index=0,focused=0;
const pair=(before,after,dir=1,display=fmt)=>{
 if(before===null||after===null)return '—';
 const diff=dir*(after-before),mode=Math.abs(diff)<.005?'':diff>0?'up':'down';
 return display(before)+'<em> → </em><b class="'+mode+'">'+display(after)+'</b>';
};
function init(){
 let n=0;
 $('source').textContent='V1.9 · '+bundle.new.device+'   /   V1.8 · '+bundle.old.device;
 $('waves').innerHTML=Array.from({length:22},(_,i)=>'<path d="M0 '+(150+i*2)+' C250 '+(130-i*5)+' 315 '+(175+i*3)+' 600 '+(-35+i*5)+'"/>').join('');
 for(const [key,group] of Object.entries(groups)){
  group.data=group.trips.flatMap(unpack);
  const [a,b]=stats(group.data);
  n+=b.n;
  $('group').append(new Option(group.title,key));
  const tr=document.createElement('tr');tr.id='row-'+key;
  tr.innerHTML='<td><button id="go-'+key+'">'+group.title+'</button></td><td>'+fmt(b.n)+'</td>'+
   '<td>'+pair(a.hit,b.hit)+'</td><td>'+pair(a.bad,b.bad,-1)+'</td><td>'+pair(a.gain,b.gain,1,x=>'%'+fmt(x,2))+'</td>';
  tr.addEventListener('click',()=>{choose(key);if(window.innerWidth<1101)$('groupbox').scrollIntoView()});
  $('rows').append(tr);
 }
 const raw=sum(Object.values(groups),g=>count(g.data,r=>r.hf));
 $('scope').textContent=fmt(n)+' istek  ·  '+fmt(raw)+' istekte 100 Hz  ·  Geriye dönük kıyas';
 for(const [name,meta] of [[names[1],bundle.new],[names[0],bundle.old]]){
  const p=document.createElement('p'),c=document.createElement('code');
  p.className='small';p.textContent=name+' · '+meta.device+' · trace.npz · SHA-256 ';
  c.textContent=meta.sha;p.append(c);$('sources').append(p);
 }
 choose('prior');
}
function choose(key){
 current=key;
 const group=groups[current];
 $('group').value=current;
 for(const k of Object.keys(groups)){
  $('row-'+k).className=k===current?'sel':'';
  $('go-'+k).setAttribute('aria-pressed',String(k===current));
 }
 $('groupTitle').textContent=group.title;
 $('n').textContent=fmt(group.data.length)+' istek';
 $('note').textContent=group.note;
 $('trip').replaceChildren(new Option('Tüm seyirler',''));
 for(const trip of group.trips)$('trip').append(new Option(tripName(trip.name),trip.name));
 $('trip').value=group.trips.length===1?group.trips[0].name:'';
 $('trip').disabled=group.trips.length===1;
 const [a,b]=stats(group.data);
 const bars=[['Uygun an var','opp'],['Uygun an seçildi','picked'],['Öneri verildi','offer'],['Zamanında isabet','hit']];
 const max=Math.max(a.opp,b.opp,a.offer,b.offer,1);
 $('funnel').innerHTML=bars.map(([label,k])=>'<div class="pair"><div class="row"><span>'+label+'</span><strong>'+fmt(a[k])+' → '+fmt(b[k])+'</strong></div><div class="bars" aria-hidden="true">'+
   [a,b].map((s,i)=>'<i style="--w:'+(100*s[k]/max)+'%;--c:'+colors[i]+'"></i>').join('')+'</div></div>').join('');
 const missed=count(group.data,r=>r.b.good&&!r.b.yes);
 let text='V1.9, '+fmt(b.opp)+' fırsatın '+fmt(b.picked)+' tanesinde uygun anı seçti. '+fmt(missed)+' uygun seçimde çekimser kaldı.';
 if(!b.opp)text='İlk dokuz hedef içinde iki koşulu da karşılayan bir an yoktu.';
 if(b.wide!==b.opp)text+=' Onuncu hedef dahil edildiğinde '+fmt(b.wide)+' istekte fırsat var.';
 let cause='';
 if(missed){
  const counts=reasonNames.map((label,i)=>({label,n:count(group.data,r=>r.reason===i&&r.b.good&&!r.b.yes)})).filter(v=>v.n).sort((x,y)=>y.n-x.n);
  cause='Çekimserliğin başlıca nedenleri '+counts.map(v=>v.label.toLocaleLowerCase('tr-TR')+' ('+fmt(v.n)+')').join(', ')+'.';
 }
 const hfHits=count(group.data,r=>r.hf&&r.b.hit);
 if(hfHits)cause+=' 100 Hz modeliyle '+fmt(hfHits)+' zamanında isabet kaydedildi.';
 let prior='';
 if(current==='prior'&&!a.offer&&group.data.every(r=>r.a.uncertain)){
   const high=count(group.data,r=>r.a.high);
   prior='<p>V1.8 hiç öneri vermedi. '+fmt(high)+' istekte tahmin 1,50 °/s sınırını geçti. Kalan '+fmt(a.n-high)+' istekte belirsizlik payı eklenince sınır aşıldı.</p>';
 }
 $('summary').innerHTML=prior+'<p>'+text+'</p>'+(cause?'<p>'+cause+'</p>':'');
 const times=group.time.map(t=>t===null?'—':fmt(t,2)+' ms');
 $('timing').textContent='Ortalama ek bekleme '+fmt(a.wait)+' → '+fmt(b.wait)+' ms · Geç öneri '+fmt(a.late)+' → '+fmt(b.late)+' · İşlem p95 '+times.join(' → ');
 reset();
}
function reset(){
 const name=$('trip').value;
 all=groups[current].data.filter(r=>!name||name===r.trip);
 $('selected').textContent=groups[current].title+' · '+fmt(all.length)+' istek';
 const flips=count(all,r=>r.flip),better=count(all,r=>r.b.hit&&!r.a.hit),lost=count(all,r=>r.a.hit&&!r.b.hit);
 $('changed').textContent=fmt(flips)+' öneri kararı değişti · '+fmt(better)+' yeni isabet · '+fmt(lost)+' isabet kaybı. Ölçüm anları aynı kaldı. Filtreler yalnız bu bölümü etkiler.';
 $('filter').replaceChildren(...filters.map(([k,label])=>new Option(label,k)));
 $('filter').value=flips?'flip':all.some(r=>r.b.good&&!r.b.yes)?'held':'all';
 $('reason').replaceChildren(new Option('Tüm nedenler',''));
 $('reason').value='';
 select();
}
function select(){
 const key=$('filter').value,reason=$('reason').value;
 const subset=all.filter(filters.find(([k])=>k===key)[2]);
 const match=r=>reason===''||r.reason===Number(reason);
 const byReason=all.filter(match);
 $('filter').replaceChildren(...filters.map(([k,label,test])=>new Option(label+' · '+fmt(count(byReason,test)),k)));
 $('filter').value=key;
 $('reason').replaceChildren(new Option('Tüm nedenler · '+fmt(subset.length),''),...reasonNames.map((x,i)=>new Option(x+' · '+fmt(count(subset,r=>r.reason===i)),String(i))));
 $('reason').value=reason;
 visible=subset.filter(match);
 $('example').hidden=!visible.length;$('empty').hidden=!!visible.length;
 $('csv').disabled=!visible.length;
 $('total').textContent='/ '+fmt(visible.length);
 $('idx').max=$('slider').max=String(visible.length||1);
 $('slider').disabled=visible.length<=1;
 if(visible.length)show(0);
}
function verdictFor(v){return !v.yes?'Çekimser':v.hit?'İsabet':v.bad&&v.late?'Aşım ve geç':v.bad?'Sınır aşımı':'Geç öneri'}
function show(i){
 index=Math.min(visible.length-1,Math.max(0,Math.round(i)||0));
 const r=visible[index];if(!r)return;
 $('id').textContent=tripName(r.trip)+' · #'+r.ix;
 $('slider').value=$('idx').value=String(index+1);
 $('prev').disabled=!index;$('next').disabled=index===visible.length-1;
 $('decisions').innerHTML=[r.a,r.b].map((v,j)=>'<div class="decision" style="--c:'+colors[j]+'"><h3>'+names[j]+' · '+(v.slot+1)+'. hedef</h3>'+
  '<p class="verdict '+(v.yes?'up':'neutral')+'">'+(v.yes?'Öneri verdi':'Çekimser')+'</p>'+
  '<p>Tahmin '+speed(v.mu)+' °/s</p><p>Üst sınır '+speed(v.upper)+' °/s</p></div>').join('');
 const expert=['V1.7','V1.6','V1.4'][r.model];
 let why=explanations[r.reason];
 if(r.reason===2)why='100 Hz modelinin üst değeri ve V1.7 tahmini ('+speed(r.wave)+' °/s) sınırın içinde kaldı.';
 if(r.hf)why+=' 100 Hz modeli, sınır içinde kalma olasılığını '+pct(r.prob)+' olarak tahmin etti.';
 if(r.hf&&r.sparse)why+=' Yakın geçmişte sınır içi tahminler seyrek olduğu için 100 Hz doğrulamasında ek onay arandı.';
 if(r.reason===2)why+=' Bu kuralda birleşik ağın risk tahmini öneriyi engellemez.';
 $('why').textContent=why;
 $('technical').textContent='Temel zamanlama yöntemi '+expert+'. Birleşik tahmin '+speed(r.mix)+' °/s, tahmini aşım riski '+pct(r.risk)+'. Ağırlıklar V1.7 '+pct(r.weights[0])+', V1.6 '+pct(r.weights[1])+', fizik modeli '+pct(r.weights[2])+'. Hata ölçeği '+speed(r.scale)+' °/s, çarpan '+fmt(r.q,2)+' ('+fmt(r.past)+' geçmiş istek).'+(r.hf?'':' Ham 100 Hz verisi yok.');
 $('verdict').textContent=[r.a,r.b].map((v,i)=>names[i]+' · '+verdictFor(v)+' · '+speed(v.v)+' °/s · '+ms(v.wait)+' ms').join('  /  ')+'. '+(r.b.good&&!r.b.yes?'Sakin an seçildi, ancak çekimserlik isabet sayılmaz.':r.opp?'':'İlk dokuz hedefte uygun an yoktu.');
 if(r.hf)$('verdict').textContent+=' Son ham örnek ile hedef başlangıcı arası '+fmt(r.lead,2)+' ms. Son karar adımı '+fmt(r.last,2)+' ms.'+(r.short?' Hesaptan sonra 20 ms hazırlık payı kalmadı.':'');
 if(r.b.yes&&r.last>20)$('verdict').textContent+=' Son karar adımı 20 ms’yi aştı. Bu koşuda canlı teslim koruması öneriyi durdururdu.';
 focused=r.b.slot;draw();
}
function draw(){
 const r=visible[index];if(!r)return;
 const host=$('graph'),width=Math.max(270,host.clientWidth||492),height=219;
 const left=39,right=width-8,dx=(right-left)/10,top=13,bottom=138;
 const max=Math.max(bundle.limit,...r.values)*1.13;
 const x=i=>left+dx*(i+.5),y=v=>bottom-(bottom-top)*v/max;
 const line=(a,b,c,d,color,opts='')=>'<line x1="'+a+'" y1="'+b+'" x2="'+c+'" y2="'+d+'" stroke="'+color+'" '+opts+'/>';
 const text=(a,b,s,align='middle',cls='')=>'<text x="'+a+'" y="'+b+'" text-anchor="'+align+'" class="'+cls+'">'+s+'</text>';
 let svg='<svg viewBox="0 0 '+width+' '+height+'" aria-label="Ölçülen açısal hız ve seçilen hedefler">';
 for(let k=1;k<=3;k++){
   const v=max*k/3;
   if(Math.abs(y(v)-y(bundle.limit))>15){
    svg+=line(left,y(v),right,y(v),'#dfe7eb')+text(left-5,y(v)+4,fmt(v,v<10?1:0),'end');
   }
 }
 svg+='<rect x="'+(right-dx)+'" y="'+top+'" width="'+dx+'" height="'+(bottom-top)+'" fill="#edf2f4"/>';
 svg+=line(left,bottom,right,bottom,'#b3c5ca');
 for(let j=0;j<10;j++){
   const v=r.values[j],h=bottom-y(v);
   const color=j===9?'#adb9c1':bit(r.calm&r.time,j)?'#42aa93':'#99aabd';
   svg+='<rect x="'+(x(j)-dx*.29)+'" y="'+(bottom-Math.max(1,h))+'" height="'+Math.max(1,h)+'" width="'+dx*.58+'" rx="3" fill="'+color+'"/>';
   svg+=text(x(j),bottom+16,j+1);
 }
 svg+=line(left,y(bundle.limit),right,y(bundle.limit),'#b94d0f','stroke-dasharray="4 3" stroke-width="1.6"')+text(left-5,y(bundle.limit)+4,'1,50','end','focus');
 [r.a,r.b].forEach((v,i)=>{
  const yy=bottom+38+i*26;
  svg+=text(left-4,yy+4,names[i],'end')+line(left,yy,right,yy,'#dce6eb','stroke-width="2"')+
    line(left,yy,x(v.slot),yy,colors[i],'stroke-width="3"')+
    '<circle cx="'+x(v.slot)+'" cy="'+yy+'" r="5.8" fill="'+colors[i]+'" stroke="white" stroke-width="1.5"/>';
 });
 svg+='<rect id="highlight" x="0" y="'+top+'" height="'+(height-top-2)+'" width="'+dx+'" rx="5" fill="#007c6110" stroke="#0b6c5a"/>';
 for(let j=0;j<10;j++)svg+='<g tabindex="0" role="button" aria-label="'+(j+1)+'. hedef, '+speed(r.values[j])+' derece bölü saniye" id="target-'+j+'"><rect x="'+(x(j)-dx/2)+'" y="'+top+'" height="'+(height-top)+'" width="'+dx+'" fill="transparent"/></g>';
 host.innerHTML=svg+'</svg>';
 function point(j){
   focused=j;
   $('highlight').setAttribute('x',String(x(j)-dx/2));
   const comment=j===9?'Seçim aralığı dışında':!bit(r.time,j)?'Bekleme sınırı aşıldı':bit(r.calm,j)?'Uygun an':'Hareket sınırı aşıldı';
   $('readout').textContent=(j+1)+'. hedef · '+speed(r.values[j])+' °/s · '+comment;
 }
 for(let j=0;j<10;j++){
   const node=$('target-'+j);
   for(const event of ['click','pointerenter','focus'])node.addEventListener(event,()=>point(j));
   node.addEventListener('keydown',e=>{
    if(e.key==='Enter'||e.key===' '){e.preventDefault();point(j)}
    if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
      e.preventDefault();
      $('target-'+Math.max(0,Math.min(9,j+(e.key==='ArrowLeft'?-1:1)))).focus();
    }
   });
 }
 point(focused);
}
function csv(){
 const rows=[['grup','seyir','istek','öneri_değişti','seyrek','ilk_9_fırsat','ilk_10_fırsat',
  ...names.flatMap(name=>['hedef','öneri','sonuç','tahmin_dps','üst_dps','ölçülen_dps','bekleme_ms'].map(k=>name+'_'+k)),
  'neden','birleşik_tahmin_dps','aşım_riski','ölçek_dps','çarpan','ağırlık_v17','ağırlık_v16','ağırlık_fizik','ham_100hz','ham_uygun_olasılık','son_örnek_hedef_ms','son_adım_ms','güçlü_sinyal','temel_onay']];
 for(const r of visible){
  rows.push([current,r.trip,r.ix,+r.flip,+r.sparse,+r.opp,+r.wide,...[r.a,r.b].flatMap(v=>[v.slot+1,+v.yes,verdictFor(v),v.mu,v.upper,v.v,1000*v.wait]),
    reasonNames[r.reason],r.mix,r.risk,r.scale,r.q,...r.weights,+r.hf,r.hf?r.prob:'',r.hf?r.lead:'',r.last,+r.strong,+r.base]);
 }
 const body=rows.map(row=>row.map(x=>typeof x==='number'?String(+x.toFixed(6)).replace('.',','):x).join(';')).join('\r\n');
 const url=URL.createObjectURL(new Blob(['\ufeff',body],{type:'text/csv;charset=utf-8'}));
 const a=document.createElement('a');a.href=url;a.download='STABIL-V19-'+current+'-'+$('filter').value+'.csv';
 document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),2000);
}
$('group').addEventListener('change',e=>choose(e.target.value));
$('trip').addEventListener('change',reset);
$('filter').addEventListener('change',select);
$('reason').addEventListener('change',select);
$('reset').addEventListener('click',()=>{$('filter').value='all';$('reason').value='';select();$('filter').focus()});
$('slider').addEventListener('input',e=>show(+e.target.value-1));
$('idx').addEventListener('change',e=>show(+e.target.value-1));
$('prev').addEventListener('click',()=>show(index-1));
$('next').addEventListener('click',()=>show(index+1));
$('how').addEventListener('click',()=>{$('guide').open=true;$('guide').scrollIntoView()});
$('csv').addEventListener('click',csv);
let raf;window.addEventListener('resize',()=>{cancelAnimationFrame(raf);raf=requestAnimationFrame(draw)});
init();
</script></body></html>
"""

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=DEST)
    parser.add_argument('--current',type=Path,default=CURRENT)
    args = parser.parse_args()
    generate(args.out,args.current)
