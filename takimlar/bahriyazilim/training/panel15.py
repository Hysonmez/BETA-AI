from pathlib import Path
import json,csv
src=Path('docs/v15')
data=json.loads((src/'summary.json').read_text())
data['pairs']={r['group']+'_'+r['tag']:r for r in csv.DictReader((src/'paired.csv').open())}
data['info']={k:json.loads((src/f'{k}.json').read_text()) for k in data['dev_scores']}
html="""<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>STABIL 1.5 · Dokuz deney</title>
<style>
*{box-sizing:border-box}body{margin:0;font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#142e40;background:#f0f5f5}
main{max-width:1180px;margin:auto;padding:30px 24px}header{background:#0d2e42;color:white;padding:28px 32px;border-radius:16px}header p{margin:8px 0;max-width:850px;color:#daf1ee}h1{font-size:clamp(27px,4vw,42px);line-height:1.17;letter-spacing:-1.2px;margin:11px 0}
small{font-size:13px;color:#476470}header small{font-weight:650;letter-spacing:1.65px;color:#71e0ce}h2{font-size:20px;line-height:1.3;margin:0 0 5px}
nav{display:flex;align-items:end;gap:14px;flex-wrap:wrap;margin:23px 0 17px}label{font-size:13px;color:#456070;font-weight:600}select{background:white;border:1px solid #aac4c7;display:block;margin-top:4px;border-radius:7px;padding:10px 15px;font:inherit;font-size:15px;color:#102f42;max-width:100%}
.box,aside{border:1px solid #dbe6e6;border-radius:12px;background:white;overflow:auto}table{font-size:14px;width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:11px;border-bottom:1px solid #e0eaee}th{font-size:12px;color:#456471;background:#f9fbfc}th:first-child,td:first-child{text-align:left;position:sticky;left:0;background:#fff;z-index:1}td:first-child{font-weight:650}tr.base td{background:#e4f4f1;color:#065950}tr.sel td{background:#e7f0ff}button{padding:0;cursor:pointer;font:inherit;border:none;background:none;text-align:left;color:inherit}button:hover{text-decoration:underline}
.bar{display:flex;align-items:center;gap:5px;justify-content:end}.bar i{width:74px;background:#e4eeee;display:block;height:6px;border-radius:5px;overflow:hidden}.bar b{display:block;height:100%;background:#0a867d}.bar span{min-width:68px}aside{margin:15px 0;padding:18px 22px}aside p{margin:4px 0}.warn{color:#94451b}footer{font-size:14px;color:#445e69;padding:8px 2px}#note{font-size:14px;margin:9px 0 13px} #n{margin-left:auto;color:#16495c;font-weight:650}a{color:#095c71}
@media(max-width:650px){main{padding:12px}header{padding:20px}th,td{padding:9px}#n{margin-left:0}table{font-size:13px}.bar i{display:none}}
</style>
<main><header><small>BAHRİYAZILIM　/　BAHRİROTA STABIL　 1.5</small><h1>Daha uzun geçmiş, daha iyi karar mı?</h1>
<p>Üç model, üç geçmiş süresi ve 4.979 ortak istek. Her model aynı anlar arasından seçim yaptı. Yeşil satır yayımlanmış V1.4'ün bu isteklerdeki yerel tekrarıdır.</p></header>
<nav><label>Deney grubu<select id="group"><option value="legacy">Ana test · ortak istekler</option><option value="fresh">CANOE · sonraki kesitler</option><option value="prior">H2OmniX · 01–05</option><option value="seen">H2OmniX · 12–13</option><option value="mito">MITO 31 · türetilen hız</option></select></label>
<label>Sıralama<select id="sort"><option value="model">Model ailesi</option><option value="gain">Hareket azalması ↓</option><option value="correct_ontime">Doğru ve zamanında ↓</option><option value="first_mae">Tahmin hatası ↑</option><option value="wait_ms">Bekleme ↑</option></select></label><span id="n"></span></nav>
<div id="note"></div><div class="box"><table><thead><tr><th>Model · geçmiş</th><th>Hareket azalması</th><th>Öneri</th><th>Doğru ve<br>zamanında</th><th>Yanlış</th><th>Geç</th><th>Bekleme<br>ms</th><th>İlk hedef<br>MAE °/s</th></tr></thead><tbody id="rows"></tbody></table></div>
<small>Bir modeli seçerek ayrıntısını inceleyin. Yanlış ve geç sütunları kesişebilir. Hareket azalması tüm istekleri kapsar. Geç sütunu sensör zamanlarına göre 900 ms aşımını sayar.</small>
<aside id="detail" aria-live="polite"></aside><footer>
<b>Karar ölçütleri</b> · Hareket sınırı 1,50 °/s. Ek bekleme sınırı 900 ms. Ana testte karar bloğu, diğer seyirlerde hedef blok zamanı, MITO'da nominal süre kullanıldı. Daha az hareket doğrudan daha doğru sensör ölçümü anlamına gelmez.<br><br>
<b>Deneyin kapsamı</b> · Yeni modeller Mac'te eğitildi ve ONNX CPU ile incelendi. Tek eğitim tohumu, daha önce incelenmiş kayıtlar. Bu sürümün O1 veya TIDL ölçümü yok. %95 aralıklar seyirleri birlikte yeniden örnekleyen betimsel duyarlılık göstergeleridir. Geliştirme aşamasında seçilen model <b id="pick"></b>.</footer></main>
<script>
const D=REPLACEDATA, $=id=>document.getElementById(id), fmt=(x,n=2)=>Number(x).toLocaleString('tr-TR',{minimumFractionDigits:n,maximumFractionDigits:n}), name=t=>({'v14-gru':'V1.4 GRU · 2 sn','v14-recal':'V1.4 yeni pay','trend':'Sönümlü eğim'}[t]||t.replace('gru96','GRU-96').replace('cnn2','CNN-2×').replace('cnn4','CNN-4×').replace('-2s',' · 2 sn').replace('-4s',' · 4 sn').replace('-8s',' · 8 sn')),labels={prior:'Bu dalgalı grupta fırsat sayısı düşüktür. Ön onay ve zamanında doğru öneriyi ayrı inceleyin.',seen:'Daha önceden bilinen iki seyirdeki hareket ölçümü. Doppler arşiv deneyi ayrıdır.',mito:'Hızlar yönelim değişiminden türetilmiştir. Tek araç üzerinde üç kayıt var.',fresh:'Aynı dört seyrin daha sonraki bölümleri. Bunlar yeni dört farklı tekne değildir.',legacy:'V1.4’teki 3.286 isteğin sekiz saniyelik geçmişi bulunan kısmı. Bu tablo resmî kart ölçümünden farklı bir örneklem kullanır.'};
let selected='gru96-4s';
$('pick').textContent=name(D.preselected);
function draw(){
const g=$('group').value,s=$('sort').value,get=t=>D.metrics[t][g],base=get('v14-gru');
$('n').textContent=fmt(base.n,0)+' istek · '+fmt(base.possible,0)+' zamanında fırsat';$('note').textContent=labels[g];
const tags=Object.keys(D.metrics); if(s==='model')tags.sort((a,b)=>a.localeCompare(b,'tr'));if(s!=='model')tags.sort((a,b)=>(get(b)[s]-get(a)[s])*(['first_mae','wait_ms'].includes(s)?-1:1));
if(s==='model')tags.splice(0,tags.length,'v14-gru','v14-recal','trend',...['gru96','cnn2','cnn4'].flatMap(m=>[2,4,8].map(x=>m+'-'+x+'s')));
$('rows').innerHTML=tags.map(t=>{let r=get(t);return '<tr class="'+(t==='v14-gru'?'base':t===selected?'sel':'')+'"><td><button data-tag="'+t+'">'+name(t)+'</button></td><td><div class="bar"><i><b style="width:'+Math.min(100,Math.abs(r.gain)*5)+'%;background:'+(r.gain<0?'#b34824':'#0a867d')+'"></b></i><span>%'+fmt(r.gain)+'</span></div></td>'+[r.approved,r.correct_ontime,r.wrong,r.late_yes,Math.round(r.wait_ms),fmt(r.first_mae,3)].map(x=>'<td>'+x+'</td>').join('')+'</tr>'}).join('');
const a=get(selected),meta=D.info[selected],p=D.pairs[g+'_'+selected];
$('detail').innerHTML='<h2>'+name(selected)+(meta?'　·　'+fmt(meta.parameters,0)+' parametre':'')+'</h2><p>V1.4’e göre hareket azalmasındaki fark <b>'+fmt(a.gain-base.gain)+' yüzde puan</b>. Doğru ve zamanında öneri farkı <b>'+fmt(a.correct_ontime-base.correct_ontime,0)+'</b>.</p>'+(p?'<p>Son adımı seçtiği istek sayısı '+p.last_step+'. Son adımda '+p.late_at_end+' geç öneri var. Tüm geç önerilerin '+p.late_under_one_ms+' tanesinde aşım 1 ms altında. Hareket farkının seyir bazlı %95 aralığı '+fmt(p.p025)+' ile '+fmt(p.p975)+' yüzde puan.</p>':'')+(meta?'<p class="warn">Seçilen tur '+meta.best_epoch+' / 15. Tüm gruplardaki geçiş koşullarından '+D.failures[selected].length+' tanesi karşılanmadı.</p>':'<p>Bu satır karşılaştırma amacıyla eklenmiştir.</p>');
}
$('group').onchange=draw;$('sort').onchange=draw;$('rows').onclick=e=>{if(e.target.dataset.tag){selected=e.target.dataset.tag;draw()}};draw();
</script></html>"""
Path('STABIL-V15.html').write_text(html.replace('REPLACEDATA',json.dumps(data,separators=(',',':'))))
