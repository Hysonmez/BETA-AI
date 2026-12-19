(()=>{
'use strict';
const el=id=>document.getElementById(id),ship=vessel(el('ship'));
const f=(v,n=2)=>v==null?'—':v.toFixed(n).replace('.',',');
const txt=(id,v)=>el(id).textContent=v;
let run=false,session=0,step=0,series=[],timer,controller;
const items=['water','therm','wet'],ink=['#3cc6ff','#ffb369','#5de2c2'];
function plot(id,i){
 const canvas=el(id),w=canvas.clientWidth,h=canvas.clientHeight;
 canvas.width=w*2;canvas.height=h*2;
 const ctx=canvas.getContext('2d');ctx.scale(2,2);
 const vals=series.slice(-300).map(r=>[r.water.cm,r.air?.temp,r.air?.rh][i]);
 const ok=vals.filter(x=>x!=null),lo=Math.min(...ok),delta=Math.max(.1,Math.max(...ok)-lo);
 ctx.fillStyle='#223d4b';for(let j=0;j<=3;j++)ctx.fillRect(0,4+j*(h-8)/3,w,.8);
 ctx.beginPath();let active=false;
 vals.forEach((v,j)=>{
  if(v==null){active=false;return}
  const x=(j+300-vals.length)*w/299,y=h-6-(v-lo)*(h-12)/delta;
  if(active)ctx.lineTo(x,y);else ctx.moveTo(x,y);
  active=true;
 });
 ctx.strokeStyle=ink[i];ctx.lineWidth=2;ctx.stroke()
}
function status(id,value){
 txt(id,value==null?'Askıda':value?'Çalışıyor':'Beklemede');
 el(id).classList.toggle('on',!!value)
}
function show(r){
 const a=r?.air,w=r?.water, risk=r?.risk;
 ship(r,el('case').value);
 const t=r?.t??0;
 txt('clock',String(Math.floor(t/60)).padStart(2,'0')+':'+(t%60).toFixed(1).padStart(4,'0'));
 txt('verdict',risk?.title||'Veri bekleniyor');
 const missing=risk?.missing||[];
 el('missing').hidden=!missing.length;
 txt('missing',missing.join(' · '));
 txt('why',risk?.details.filter(v=>!missing.includes(v)).join(' · ')||(missing.length?'Eksik kanalda karar verilemiyor.':r?'Deney eşiklerinin altında':'Başlat ile deneyi çalıştır.'));
 document.documentElement.style.setProperty('--accent',['#5ce1c1','#ffc067','#ff8c75'][risk?.severity||0]);
 txt('level',f(w?.cm));txt('temp',f(a?.temp));txt('rh',f(a?.rh));
 const sim=r?.sim, hint=w?.conditional;
 el('hint73').hidden=!hint;
 txt('hint73',hint?'Ölçüm yok. Son hız sürerse '+(hint.possible?'eşik aşılmış olabilir.':'eşiğe yaklaşık '+f(hint.remaining_s,1)+' sn kalır.')+' Pompa askıda.':'');
 txt('balance',sim?'Giriş '+f(sim.flow)+' · Tahliye '+f(sim.drain)+' cm/sn':'Sanal tank · 3,20 cm başlangıç');
 txt('peak',sim?'Tepe '+f(sim.peak_cm)+' cm'+(sim.capped?' · Üst sınır':''):'Tepe —');
 txt('truth',sim?'Simülasyon '+f(w.true_cm)+' cm · Mutlak hata '+(w.error_cm==null?'—':f(w.error_cm,3)+' cm'):'Simülasyon ve ölçüm karşılaştırması');
 txt('dew','Çiy noktası '+(a?.dew==null?'—':f(a.dew,1)+' °C'));
 txt('gap',a?.dew_gap==null?'Doyuma uzaklık —':(a.near_saturation?'Doyuma yakın · ':'Hava ve çiy noktası farkı ')+f(a.dew_gap,1)+' °C');
 const outside=a?.outside_training||[];
 el('range73').hidden=!outside.length;
 txt('range73',outside.map(k=>k==='temp'?'Sıcaklık':'Nem').join(' ve ')+' eğitim aralığı dışında. Tahmin deneysel.');
 txt('eta',w?.eta!=null?(w.eta===0?'12 cm eşiği aşıldı':'Eşiğe yaklaşık '+f(w.eta,1)+' sn'):w?.note||'Eşik 12 cm');
 txt('tp',a?.pred72?'30 sn sonra '+f(a.pred72[0],3)+' °C':'30 sn tahmini bekleniyor');
 txt('hp',a?.pred72?'Deneysel · 30 sn sonra %'+f(a.pred72[1],3):'30 sn tahmini bekleniyor');
 status('fan',a?.fan);status('pump',!r||r.pump.durum==='askıda'?null:r.pump.durum==='çalışıyor');
 const lagging=a?.mae72 && a.mae72[1]>a.baseline[1];
 txt('story',lagging?'Nem tahmininde son ölçüm daha başarılı':a?.mismatch?'Tahmin uyumsuzluğu · '+a.note:(a?.note||'Ortam ölçümü bekleniyor'));
 const pair=v=>f(v[0],3)+' °C / '+f(v[1],3)+' puan';
 txt('err',a?.mae72?a.n+' hedefte ortalama mutlak hata · Uyarlamalı '+pair(a.mae72)+' · V7 '+pair(a.mae)+' · Son ölçüm '+pair(a.baseline):
   a?.pred?'Uyarlamalı tahmin 30 saniye sonra ölçümle karşılaştırılır.':'İlk tahmin için 10 ardışık ölçüm gerekir.');
 txt('origin','Su görüntüsü yapay. '+({hdc:'Ortam O1 sensöründen canlı. ',sim:'Ortam simülasyonu. ',archive:'Ortam önceki O1 kaydından. '}[el('source').value])+(el('source').value!=='sim'?'Senaryo ortamı değiştirmez. ':'')+(el('loop').value==='open'?'Pompa seviyeyi etkilemez. ':'')+'Fiziksel komut gönderilmez.');
 txt('engine','AQUA-Net · '+(r?.engine?.toUpperCase()||'Beklemede')+'   /   Ortam · ONNX CPU   /   Grafikler · Son 60 sn');
 el('save').disabled=!series.length;
 items.forEach(plot)
}
function pause(){
 run=false;clearTimeout(timer);txt('play',step?'▶ Devam':'▶ Başlat')
}
function controls(){
 const onlySim=['sensor','doygun'].includes(el('case').value);
 if(onlySim)el('source').value='sim';
 el('source').disabled=onlySim;
 el('capacity').disabled=el('loop').value==='open';
}
function reset(){
 controls();
 pause();controller?.abort();step=0;series=[];session=Date.now()*1000+Math.floor(Math.random()*1000);show(null);txt('play','▶ Başlat')
}
async function tick(){
 const uid=session, start=performance.now();
 controller=new AbortController();
 const ctl=controller,timeout=setTimeout(()=>ctl.abort(),4000);
 try{
  const res=await fetch('/ida',{method:'POST',signal:ctl.signal,headers:{'Content-Type':'application/json'},
   body:JSON.stringify({case:el('case').value,source:el('source').value,closed:el('loop').value==='closed',capacity:Number(el('capacity').value),id:uid,step})});
  if(!res.ok)throw Error();
  const r=await res.json();
  if(session!==uid)return;
  step++;series.push(r);show(r);
  if(step===3000){pause();txt('play','↺ Tekrar');return}
  if(run)timer=setTimeout(tick,Math.max(0,200-(performance.now()-start)));
  else txt('play','▶ Devam')
 }catch(e){
  if(session!==uid)return;
  pause();show(null);txt('verdict','Bağlantı kesildi');txt('why','Son ölçümler geçersiz. Deneyi yeniden başlat.');
  step=-1;txt('play','↺ Tekrar')
 }finally{clearTimeout(timeout);if(session===uid)controller=null}
}
function go(){
 if(run){pause();return}
 if(step<0||step>=3000)reset();
 run=true;txt('play','Ⅱ Duraklat');if(!controller)tick()
}
el('reset').onclick=reset;el('play').onclick=go;
for(const id of ['case','source','loop','capacity'])el(id).onchange=()=>{const was=run;reset();if(was)go()};
el('save').onclick=()=>{
 const blob=new Blob([JSON.stringify({water:'sim',air:el('source').value,scenario:el('case').value,closed:el('loop').value==='closed',capacity:Number(el('capacity').value),series})],{type:'application/json'});
 const a=document.createElement('a');a.download='aqua-ida.json';a.href=URL.createObjectURL(blob);a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
};
window.addEventListener('resize',()=>items.forEach(plot));
reset();
fetch('/kaynak').then(r=>r.json()).then(r=>{
 if(r.hdc){const opt=el('source').options[2];opt.disabled=false;opt.textContent='HDC2010 · Canlı';if(!step&&!run){el('source').value='hdc';reset()}}
}).catch(()=>txt('why','Sunucuya erişilemiyor.'));

})();
