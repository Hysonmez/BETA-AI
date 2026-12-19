'use strict';
const $ = id => document.getElementById(id);
const view = $('view'), ctx=view.getContext('2d'), video=$('video');
const frame=document.createElement('canvas'), draw=frame.getContext('2d',{willReadFrequently:true});
const crop=document.createElement('canvas'), cut=crop.getContext('2d',{willReadFrequently:true});
crop.width=160; crop.height=192;
const box={x:282,y:62,w:396,h:416};
const mint='#53ebd1', amber='#ffaf69';
let mode='sample', boxNow=box, selection=null, data=[], id, sourceID=0, running=false;
let refPhase='off', method='v42';
let warp=null, fileT=0, misses=0;
const original=document.createElement('canvas'), full=original.getContext('2d',{willReadFrequently:true});
let lostFrames=0,inputURL,stream, last, sampleT=0, timer, busy=false, ready=false;
const num=(n,places=1)=>n==null?'—':n.toFixed(places).replace('.',',');
function settings(){
 const span=+$('span').value, limit=+$('limit').value;
 return (span>=1 && span<=200 && limit>0 && limit<span)?{span,limit}:null;
}
function duration(seconds){
 if(seconds==null)return '—';
 return seconds>120?num(seconds/60)+' dk':num(seconds)+' sn';
}
function instruments(r){
 const air=r?.air, strip=$('air');
 strip.hidden=!r?.risk;
 strip.textContent=!air?'Canlı HDC2010 · Ölçüm yok · '+(r?.risk?.title||'') :[
   'HDC2010 · Canlı ortam',num(air.temp,2)+' °C',num(air.rh,2)+' %BN',
   air.pred72?'Deneysel tahmin, 30 sn sonra '+num(air.pred72[0],2)+' °C · '+num(air.pred72[1],2)+' %BN':'Geçmiş birikiyor',
   (mode==='camera'?'Kamera':'Ortam ile eşzamanlı olmayan kaynak')+' · '+r.risk.title+(r.risk.missing?.length?' · '+r.risk.missing.join(' · '):''),
   air.dew==null?'Çiy noktası —':'Çiy noktası '+num(air.dew,1)+' °C'+(air.near_saturation?' · Doyuma yakın':''),
   air.in_range?'Eğitim aralığında':'Eğitim aralığı dışında',
   'Sanal fan '+(air.fan?'açık':'kapalı')
 ].join('   |   ');
 const p=r?.profil, a=r?.ongoru, pump=r?.pompa, sys=r?.sistem;
 $('motion').textContent=r?.hareket||'—';
 $('sides').textContent=p?.available?p.side.map(v=>num(v,2)).join('  ·  ')+' cm':'Sol · Orta · Sağ';
 $('angle').textContent=p?.available?'Görüntü eğimi '+num(p.angle,1)+'°':'Görüntü düzlemindeki eğim';
 const votes=r?.kanit?.oylar||[], mask=r?.kanit?.maske||[];
 const bars=$('votes');bars.replaceChildren();
 for(let i=0;i<10;i++){
  const val=votes[i],bar=document.createElement('i');
  bar.className=mask[i]?'reject':val==null?'empty':'';
  bar.style.setProperty('--h',Math.round((val||0)*100)+'%');
  bar.title=(i+1)+'. şerit · '+(mask[i]?'Optik ret':num(val,2));
  bars.appendChild(bar);
 }
 $('counts').textContent=votes.length? votes.filter(v=>v>=.6).length+'/10 güçlü oy · '+mask.filter(Boolean).length+' ret':'Şerit verisi yok';
 $('forecast').textContent=a?(a.sure_sn>=30?'≥ 30 sn':duration(a.sure_sn)):'—';
 const different=a&&r.eta!=null&&Math.abs(a.sure_sn-r.eta)>Math.max(3,.3*r.eta);
 $('prob').textContent=a?(different?'Tahminler ayrışıyor · ':'')+'15 sn puanı '+num(a.gecis_puani,2):'Uygun yükseliş bekleniyor';
 $('prob').style.color=different?amber:'';
 $('pump').textContent=pump?.durum||'—';
 $('pump').dataset.active=pump?.durum==='çalışıyor'?'on':'off';
 $('litres').textContent=pump?num(pump.litre,2)+' L · 4 L/dk':'4 L/dk simülasyon';
 $('health').textContent=!r?'Akış bekleniyor':r.health||(!r.pompa?'Akış durdu':({sample:'Yapay deney',file:'Kayıtlı video',camera:'Kamera'})[mode]+' · '+(r.cm==null?'Ana ölçüm yok':'Ölçüm var'));
 $('system').textContent=sys?.fps!=null?[num(sys.fps,1)+' kare/sn','İşlemci '+num(sys.cpu,1)+'%',sys.ram!=null?'RAM '+num(sys.ram)+' MB':'',sys.sicaklik!=null?num(sys.sicaklik)+' °C':''].filter(Boolean).join('   ·   '):'Kaynak ölçümleri bekleniyor';
}
function status(r){
 instruments(r);
 $('quality').textContent=r?'Çizgi belirginliği '+num(r.score,3)+' · Ana ölçüm yok '+misses+'/'+data.length+(r.kayit?' · '+r.kayit:''):'';
 $('quality').classList.toggle('miss',!!r&&r.cm==null);
 $('device').textContent=r?({cpu:'AQUA-Net · CPU',tidl8:'TIDL 8 bit',tidl16:'TIDL 16 bit',lr:'Lojistik',edge:'Kenar'}[r.motor]||r.motor):'Model bekleniyor';
 if(r?.paired){
  $('device').textContent='Çift görüntü · '+(r.motor==='tidl8'?'TIDL8':'CPU')+' · '+r.pair_calls+' çağrı';
  if(r.destek_cm!=null)$('quality').textContent+=' · Ağ ve şablon uyumlu · Yardımcı değer alarm dışında';
  if(r.surface?.ag_pay!=null)$('quality').textContent+=' · Konum düzeltmesinde ağ payı %'+Math.round(100*r.surface.ag_pay);
 }
 $('timing').textContent=r?.ms!=null?'İşlem '+num(r.ms,2)+' ms · Gidiş dönüş '+num(r.rtt,0)+' ms':'Ölçüm bekleniyor';
 $('range').textContent=r?.lo!=null?'Hız değişimine göre '+duration(r.lo)+' – '+duration(r.hi):'';
 const a=+$('area').value;
 $('flow').textContent=a>0&&a<=100000&&r?.speed!=null&&['near','rising'].includes(r.state)?num(r.speed*a*.06,2)+' L/dk':'—';
 $('cm').textContent=r?.ek_cm!=null?'≈ '+num(r.destek_cm??r.ek_cm):num(r?.cm);
 $('eta').textContent=duration(r?.eta);
 $('speed').textContent=r?.speed!=null?num(r.speed,3)+' cm/sn':'—';
 $('status').textContent=r?.ek_cm!=null?'Yardımcı okuma · Alarm hesabı dışında':r?.note||'Ölçüm bekleniyor';
 $('status').dataset.state=r?.state||'';
 const hint=r?.advisory;
 if(hint)$('status').textContent+=' · Son hız sürerse '+(hint.possible?'eşik aşılmış olabilir':'eşiğe yaklaşık '+num(hint.remaining_s,1)+' sn')+' · Pompa askıda';
 if(r?.latched && r.state==='unseen'){
   $('status').textContent='Ana ölçüm yok · Önceki eşik uyarısı sürüyor';
   $('status').dataset.state='limit';
 }
}
function dryState(phase, message){
 refPhase=phase;
 if(phase==='off')method='v42';
 $('signals').textContent='';
 $('dryPanel').hidden=mode==='sample';
 $('dryPanel').dataset.phase=phase;
 $('dry').disabled=!ready||!boxNow||mode==='sample'||phase==='collect'||phase==='start';
 $('paired').disabled=phase!=='off';
 $('partial').disabled=$('dry').disabled;
 $('classic').disabled=$('dry').disabled||$('paired').checked;
 $('quick').hidden=mode!=='file';
 $('quick').disabled=mode!=='file'||$('dry').disabled;
 $('dryClear').disabled=phase==='off';
 $('dryInfo').textContent=message||'Boş kap için ilk 5 saniye kuru olmalı. Kısmen dolu modunda su alt yarıda, üst benekler sabit ve görünür olmalı.';
}
function reset(){
 dryState('off');
 $('signals').textContent='';
 lostFrames=0;id=crypto.getRandomValues(new Uint32Array(1))[0]; data=[];last=null;misses=0;
 status(); $('save').disabled=true; plot();
}
function resize(w,h){
 frame.width=view.width=w;frame.height=view.height=h;view.style.maxWidth=(h>w ? "min(100%, "+(62*w/h)+"vh)" : "100%");
 view.style.cursor="default";
}
function demo(t){
 // Actual input pixels. The detector receives no simulated level or time schedule.
 const cm=3+Math.min(Math.max(t-4,0),16)*.62;
 const y=478-26*cm;
 const bg=draw.createLinearGradient(0,0,0,540);
 bg.addColorStop(0,'#f3f7f8');bg.addColorStop(1,'#cedfe3');
 draw.fillStyle=bg;draw.fillRect(0,0,960,540);
 draw.fillStyle='#b1c7ce';draw.fillRect(0,496,960,44);
 draw.fillStyle='#eaf3f5';draw.fillRect(192,43,576,444);
 draw.fillStyle='#5b889a';draw.fillRect(169,33,622,9);
 draw.strokeStyle='#7999a9';draw.lineWidth=7;draw.beginPath();
 draw.moveTo(184,47);draw.lineTo(184,491);draw.lineTo(776,491);draw.lineTo(776,47);draw.stroke();
 draw.beginPath();draw.moveTo(192,486);
 for(let x=192;x<=768;x+=2)draw.lineTo(x,y+1.6*Math.sin(t*4+x/43));
 draw.lineTo(768,486);draw.closePath();
 const lake=draw.createLinearGradient(0,y,0,486);
 lake.addColorStop(0,'#6fc2d9');lake.addColorStop(1,'#4798bc');
 draw.fillStyle=lake;draw.fill();
 draw.fillStyle='#fff';draw.fillRect(205,52,52,434);
 draw.font='bold 15px Arial';draw.fillStyle='#132f44';
 for(let i=0;i<=16;i++){draw.fillRect(239,477-i*26,18,2);if(i%2===0)draw.fillText(i,212,483-i*26)}
 draw.fillStyle='#19394b';draw.fillRect(16,16,132,31);
 draw.fillStyle='#fff';draw.fillText('YAPAY DENEY',27,37);
}
function snapshot(){
 if(mode==='sample')demo(sampleT);
 else if(video.readyState>=2){
  draw.clearRect(0,0,frame.width,frame.height);
  draw.drawImage(video,0,0,frame.width,frame.height);
  if(!draw.getImageData(frame.width/2,frame.height/2,1,1).data[3])return false;
 }
 else return false;
 return true;
}
function overlay(){
 ctx.clearRect(0,0,view.width,view.height);
 ctx.drawImage(frame,0,0);
 const s=settings(),b=boxNow,k=view.width/960;
 if(selection){
  if(selection.length){
   const [x,y]=selection;ctx.strokeStyle=mint;ctx.lineWidth=3*k;
   ctx.beginPath();ctx.arc(x,y,8*k,0,Math.PI*2);ctx.stroke();
  }
  return;
 }
 if(!b||!s)return;
 // Values refer to the aligned crop. Project lines back onto the source view.
 const vertical=(last?.surface?.dy||0)/192;
 if(last?.profil?.available){
  ctx.save();ctx.fillStyle='#ffda75';ctx.strokeStyle='#ffda75';ctx.lineWidth=2*k;
  const project=(u,v)=>warp?warp.point(u,v).map((z,j)=>z*(j?view.height:view.width)):[b.x+b.w*u,b.y+b.h*v];
  const p=last.profil;
  ctx.beginPath();
  for(const j of [0,9]){
   const [x,y]=project((j+.5)/10,1-p.side[j?2:0]/s.span+vertical);
   if(j===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);
  }
  ctx.stroke();
  p.rows.forEach((v,j)=>{if(v!=null){const [x,y]=project((j+.5)/10,v/192);ctx.beginPath();ctx.arc(x,y,3.4*k,0,Math.PI*2);ctx.fill()}});
  ctx.restore();
 }
 if(warp){
  const line=(u,v)=>{const [x,y]=warp.point(u,v);return [x*view.width,y*view.height]};
  ctx.lineWidth=2*k;ctx.strokeStyle='#193e5277';ctx.beginPath();
  ctx.moveTo(...line(0,0));for(const pair of [[1,0],[1,1],[0,1]])ctx.lineTo(...line(...pair));
  ctx.closePath();ctx.stroke();
  for(const [cm,color] of [[s.limit,amber],[last?.cm,mint]]){
   if(cm==null)continue;
   const v=1-cm/s.span+vertical;
   ctx.lineWidth=3*k;ctx.strokeStyle=color;ctx.beginPath();ctx.moveTo(...line(0,v));ctx.lineTo(...line(1,v));ctx.stroke();
  }
  return;
 }
 ctx.lineWidth=Math.max(1,k*2);ctx.strokeStyle='#193e5277';ctx.strokeRect(b.x,b.y,b.w,b.h);
 function mark(cm,color,dashed){
  const y=b.y+b.h*(1-cm/s.span+vertical);
  ctx.setLineDash(dashed?[10*k,6*k]:[]);
  ctx.strokeStyle=color;ctx.lineWidth=3*k;
  ctx.beginPath();ctx.moveTo(b.x,y);ctx.lineTo(b.x+b.w,y);ctx.stroke();ctx.setLineDash([]);
  const width=105*k,left=Math.max(0,Math.min(view.width-width,b.x+b.w+6*k));
  const top=Math.max(0,Math.min(view.height-30*k,y-15*k));
  ctx.fillStyle='#102536';ctx.fillRect(left,top,width,30*k);
  ctx.fillStyle=color;ctx.font='bold '+17*k+'px Arial';
  ctx.fillText(num(cm)+' cm',left+8*k,top+21*k);
 }
 mark(s.limit,amber,true);if(last?.cm!=null)mark(last.cm,mint,false);
}
function plot(){
 const el=$('history'),c=el.getContext('2d'),s=settings();
 const w=el.width,h=el.height;c.clearRect(0,0,w,h);
 if(!s)return;
 const end=Math.max(30,data.at(-1)?.t||0);
 const y=v=>h-7-(h-14)*v/s.span;
 for(let i=0;i<=4;i++){c.fillStyle='#284455';c.fillRect(0,y(i*s.span/4),w,1)}
 c.strokeStyle=amber;c.setLineDash([9,8]);c.beginPath();c.moveTo(0,y(s.limit));c.lineTo(w,y(s.limit));c.stroke();c.setLineDash([]);
 c.strokeStyle=mint;c.lineWidth=3;c.beginPath();let prev=null;
 for(const r of data.slice(-200)){
  if(r.t<end-30)continue;
  if(r.cm==null){prev=null;continue}
  const x=w*(1-(end-r.t)/30);
  if(!prev||r.t-prev.t>1.2)c.moveTo(x,y(r.cm));else c.lineTo(x,y(r.cm));
  prev=r;
 }
 c.stroke();
}
function pause(){
 running=false;clearTimeout(timer);video.pause();
 $('play').textContent='▶ Başlat';
}
function clock(t){
 $('time').textContent=[Math.floor(t/60),Math.floor(t%60)].map(x=>String(x).padStart(2,'0')).join(':');
}
function fail(msg){pause();if(refPhase!=='off')dryState('error',msg);last=null;status({note:msg,state:'unseen'});overlay();$('hint').textContent=msg}
function pixels(rgba){
 const rgb=new Uint8Array(192*160*3);
 for(let i=0,j=0;i<rgba.length;i+=4){
  rgb[j++]=rgba[i];rgb[j++]=rgba[i+1];rgb[j++]=rgba[i+2];
 }
 return rgb;
}
async function step(){
 if(!running)return;
 if(busy){timer=setTimeout(step,35);return}
 const key=id, start=performance.now();
 busy=true;
 try{
  const seekFile=mode==='file'&&(warp||refPhase!=='off');
  if(seekFile&&(video.seeking||Math.abs(video.currentTime-fileT)>.0001)){
   await new Promise((resolve,reject)=>{
    const done=()=>{clearTimeout(guard);video.removeEventListener('seeked',done);resolve()};
    const guard=setTimeout(()=>{video.removeEventListener('seeked',done);reject(Error('Video zamanı okunamadı.'))},4000);
    video.addEventListener('seeked',done);video.currentTime=fileT;
   });
   if(key!==id||!running)return;
  }
  if(!snapshot()){
   if(mode==='camera' && ++lostFrames>=10){fail('Kameradan kare alınamadı. Bağlantıyı ve izni kontrol et.');return}
   last=null;status({note:'Geçerli kare bekleniyor',state:'unseen'});overlay();return
  }
  const s=settings(),b=boxNow;
  lostFrames=0;
  if(!s||!b)throw Error('Ölçüm alanını ve eşiği kontrol et.');
  const t=mode==='sample'?sampleT:seekFile?fileT:video.currentTime;
  const src=mode==='sample'?frame:video;
  const sx=mode==='sample'?1:video.videoWidth/frame.width,sy=mode==='sample'?1:video.videoHeight/frame.height;
  let body;
  if(warp){
   full.drawImage(video,0,0);
   body=warp.pixels(full.getImageData(0,0,original.width,original.height).data);
  }else{
  cut.clearRect(0,0,160,192);
  cut.imageSmoothingQuality='high';
  cut.drawImage(src,b.x*sx,b.y*sy,b.w*sx,b.h*sy,0,0,160,192);
  body=pixels(cut.getImageData(0,0,160,192).data);
  }
  const begin=performance.now();
  const res=await fetch('/frame',{method:'POST',signal:AbortSignal.timeout(3500),
    headers:{'X-Aqua':JSON.stringify({...s,t,id:key,source:mode,ref:refPhase,method,paired:method!=='v42'&&$('paired').checked,cycles:!!$('cycles').checked,koseler:warp?.q})},body});
  if(!res.ok){const reason=await res.json();if(id===key)fail(reason.error||'Ölçüm alınamadı.');return}
  const r=await res.json();r.rtt=performance.now()-begin;
  if(id!==key)return;
  if(r.calibration){
   const label=method==='v57'?'Hızlı başlangıç':method==='v51'?'Üst desen':method==='v5'?'Boş kap':'V4.2';
   dryState(r.ref,label+' · '+(r.ref==='active'?'10/10 kare sabitlendi. Ölçüm başladı.':r.calibration+'/10 kare. Kabı ve kamerayı oynatma.'));
   clock(t);overlay();
  }else{
  if(r.surface){
   const f=r.surface;
   $('signals').textContent=(f.desen?'Benekli':'Düz')+' zemin · Görüntü kayması '+f.dx+' / '+f.dy+' px'+
      (f.cnn==null?'':r.paired?' · Ağ desteği '+num(f.cnn,2):' · CNN desteği '+Math.round(f.cnn*10)+'/10 şerit');
  }
  if(r.cm==null)misses++;
  last=r;data.push(r);status(r);clock(t);overlay();plot();
  $('save').disabled=false;
  }
  if(seekFile){
   fileT=method==='v57' && t<1 ? Math.round((t+.1)*10)/10 : Math.round((t+.2)*5)/5;
   if(fileT>=video.duration-.0001){if(!data.length)fail('Video çok kısa. Referanstan sonra ölçüm karesi gerekli.');
    else{pause();$('hint').textContent='Oynatma tamamlandı. CSV kaydını indirebilirsin.'}}
  }
  if(mode==='sample'){
   sampleT=Math.round((t+.2)*10)/10;
   if(sampleT>24){pause();$('hint').textContent='Yapay deney bitti. Kaydı indirebilir veya baştan oynatabilirsin.'}
  }
 }catch(e){if(id===key)fail('Görüntü veya yerel sunucu bağlantısı kesildi.')}
 finally{busy=false;if(running) {clearTimeout(timer);timer=setTimeout(step,Math.max(0,(method==='v57' && fileT<=1 ? 100 : 200)-(performance.now()-start)))}}
}
async function play(){
 if(running){pause();return}
 if(refPhase==='error'){$('hint').textContent='Önce referansı kapat veya referansı yeniden al.';return}
 if(!ready||!boxNow||!settings()){ $('hint').textContent='Önce alanı seç ve eşik değerini kontrol et.';return }
 if(mode==='sample'&&sampleT>24||mode==='file'&&(video.ended||(warp||refPhase!=='off')&&fileT>=video.duration-.0001))await rewind();
 if(mode!=='sample' && refPhase==='off' && $('paired').checked){
  $('hint').textContent='Çift görüntü için Boş kap veya Kısmen dolu düğmesini kullan.';return;
 }
 if(mode==='camera'||(mode==='file'&&!warp&&refPhase==='off')){
  try{await video.play()}catch{fail('Video başlatılamadı. MP4 (H.264) dene.');return}
 }
 running=true;$('play').textContent='Ⅱ Duraklat';step();
}
async function rewind(){
 pause();reset();sampleT=0;fileT=0;
 if(mode==='file'&&video.currentTime!==0){
  await new Promise(resolve=>{video.onseeked=()=>{video.onseeked=null;resolve()};video.currentTime=0});
 }
 snapshot();overlay();clock(0);
}
function calibrate(){
 pause();reset();warp=null;selection=[];$('quad').hidden=mode!=='file';boxNow=null;dryState('off');
 $('play').disabled=true;view.style.cursor='crosshair';
 $('hint').textContent='1/2 · Cetvelin hemen sağında, iç taban (0 cm) hizasına tıkla.';
 overlay();
}
view.onclick=e=>{
 if(!selection)return;
 const r=view.getBoundingClientRect(),x=(e.clientX-r.left)*view.width/r.width,y=(e.clientY-r.top)*view.height/r.height;
 if(selection.length===0){
  selection=[x,y];overlay();
  $('hint').textContent='2/2 · Sağ iç kenara yakın, üst cetvel değerinin ('+$('span').value+' cm) hizasına tıkla. Çerçeveye cetvel ve duvar girmesin.';
 }else{
  const [left,base]=selection;
  if(x-left<64||base-y<64){$('hint').textContent='İkinci nokta ilk noktanın sağında ve yukarısında olmalı. Daha geniş bir alan seç.';return}
  boxNow={x:left,y,w:x-left,h:base-y};selection=null;dryState('off');
  view.style.cursor="default";overlay();$('play').disabled=false;
  $('hint').textContent=$('paired').checked?'Alan seçildi. Boş kap veya benekli kısmi başlangıç düğmesini kullan.':'Alan seçildi. Turuncu çizgi deney eşiği, yeşil çizgi ölçülen seviye. Başlat’a bas.';
 }
};
function release(){
 pause();warp=null;fileT=0;$('quad').hidden=true;ready=false;sourceID++;selection=null;boxNow=null;dryState('off');
 if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;
 video.onloadeddata=video.onerror=video.onended=null;
 video.srcObject=null;video.removeAttribute('src');video.load();
 if(inputURL)URL.revokeObjectURL(inputURL);inputURL=null;
 cut.clearRect(0,0,320,288);reset();clock(0);sampleT=0;
}
async function choose(next,file){
 release();mode=next;dryState('off');const current=sourceID;
 for(const button of ['sample','file','camera'])$(button).classList.toggle('active',button===mode);
 $('camera').textContent=mode==='camera'?'Kamerayı kapat':'Kamera aç';
 $('play').disabled=$('cal').disabled=$('again').disabled=true;
 $('span').disabled=next==='sample';
 $('source').textContent=file?.name||(next==='sample'?'Yapay deney':'Yerel kamera');
 if(next==='sample'){
  $('span').value=16;$('limit').value=12;boxNow=box;ready=true;
  resize(960,540);snapshot();overlay();plot();$('play').disabled=$('again').disabled=false;
  $('hint').textContent='Yapay görüntü · Gerçek kamera kaydı içermez. Başlat’a bas veya kendi videonu seç.';
  return;
 }
 resize(960,540);$('hint').textContent='İlk kare bekleniyor…';
 let attempts=0;
 video.onloadeddata=()=>{
  if(current!==sourceID||ready||!video.videoWidth)return;
  const k=Math.min(1,960/video.videoWidth,840/video.videoHeight);
  resize(Math.round(video.videoWidth*k),Math.round(video.videoHeight*k));
  if(!snapshot()){
   if(++attempts>40){fail('İlk kare çözülemedi. H.264 MP4 dene.');return}
   if(attempts===1&&file)video.play().catch(()=>{});
   setTimeout(()=>{if(current===sourceID&&video.onloadeddata)video.onloadeddata()},100);return}
  if(file){video.pause();video.currentTime=0}
  ready=true;
  $('cal').disabled=false;$('again').disabled=mode==='camera';calibrate();
 };
 video.onended=()=>{pause();$('hint').textContent='Video tamamlandı. CSV’yi indirebilirsin.'};
 video.onerror=()=>{if(current===sourceID)fail('Dosya açılamadı. H.264 biçiminde MP4 dene.')};
 if(file){inputURL=URL.createObjectURL(file);video.src=inputURL;video.load()}
 else{
  try{
   const media=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:1280},height:{ideal:720}},audio:false});
   if(current!==sourceID){media.getTracks().forEach(t=>t.stop());return}
   stream=media;video.srcObject=media;
   media.getVideoTracks()[0].onended=()=>{if(current===sourceID){reset();fail('Kamera bağlantısı kesildi.')}};
   await video.play();
  }catch{if(current===sourceID)fail('Kameraya erişilemedi. Tarayıcı iznini kontrol et veya video seç.')}
 }
}
$('quad').onclick=()=>$('metadata').click();
$('metadata').onchange=async e=>{
 const f=e.target.files[0], token=sourceID;e.target.value='';
 if(!f||mode!=='file'||!ready)return;
 pause();
 try{
  const m=JSON.parse(await f.text());
  if(token!==sourceID)return;
  if(!(m.ust_cm>=1&&m.ust_cm<=200&&m.esik_cm>0&&m.esik_cm<m.ust_cm))throw Error();
  const transform=projection(m.koseler,video.videoWidth,video.videoHeight);
  original.width=video.videoWidth;original.height=video.videoHeight;
  $('span').value=m.ust_cm;$('limit').value=m.esik_cm;
  warp=transform;selection=null;boxNow=box;view.style.cursor='default';
  await rewind();if(token!==sourceID)return;
  $('play').disabled=false;$('hint').textContent='Dört köşe hazır. Turuncu çizginin cetvelde deney eşiğiyle aynı hizada olduğunu kontrol et. Örnekleme aralığı 0,2 sn.';
 }catch{$('hint').textContent='Aynı video için hazırlanan dört köşeli etiket JSON dosyasını kontrol et.'}
};
async function startReference(version){
 if(!ready||!boxNow||mode==='sample'||!settings())return;
 const partial=version==='v51';
 const question=version==='v57'?'İlk saniyede kap boş ve kamera sabit mi? İlk saniyeden 10 kare alınır. Sonraki ölçümler 5 Hz hızındadır. Video başa sarılır ve panel geçmişi temizlenir.':partial?'Su seviyesi alt yarıda ve üstteki benekler görünür mü? İlk 10 karede kamera sabit olmalı. Panel geçmişi temizlenecek.':mode==='file'?'İlk 5 saniye tamamen boş mu? Video başa sarılacak ve panel geçmişi temizlenecek.':'Kap şu anda tamamen boş mu? Panel geçmişi temizlenecek. Onaydan sonra 5 saniye boş tut.';
 if(!confirm(question))return;
 const token=sourceID;
 await rewind();
 if(token!==sourceID||!ready||!boxNow)return;
 method=version;
 dryState('start',partial?'Üst desen · 0/10 kare':'Boş kap · 0/10 kare');
 $('hint').textContent=partial?'Benekli fon gerekli. Başlangıç seviyesi, yeni bir yüzey hareketi görülene kadar ölçülemeyebilir.':'Sabit izler bastırılır. Sonradan gelen gölge ve çizgiler yanıltabilir.';
 await play();
};
$('dry').onclick=()=>startReference('v5');
$('quick').onclick=()=>startReference('v57');
$('partial').onclick=()=>startReference('v51');
$('classic').onclick=()=>startReference('v42');
$('dryClear').onclick=async()=>{
 await rewind();
 $('hint').textContent='Referans kapalı. Standart ölçüm için Başlat’a bas.';
};
$('sample').onclick=()=>choose('sample');
$('file').onclick=()=>$('pick').click();
$('pick').onchange=e=>{const f=e.target.files[0];if(f)choose('file',f);e.target.value=''};
$('camera').onclick=()=>choose(mode==='camera'?'sample':'camera');
$('play').onclick=play;$('again').onclick=rewind;$('cal').onclick=calibrate;
for(const k of ['span','limit'])$(k).onchange=()=>{
 pause();reset();overlay();
 if(!settings())$('hint').textContent='Eşik sıfırdan büyük ve üst çizgiden küçük olmalı.';
 else if(selection||k==='span'&&ready)calibrate();
 else $('hint').textContent='Eşik güncellendi. Yeni kayıt için Başlat’a bas.';
};
$('paired').onchange=()=>{
 pause();dryState('off');
 $('hint').textContent=$('paired').checked?'Boş kap veya benekli kısmi başlangıç düğmesini kullan. Standart mod için kutuyu kaldır.':'Çift görüntü kapalı. V5.9 başlangıç yöntemi seç.';
};
$('cycles').onchange=async()=>{
 await rewind();
 $('hint').textContent=$('cycles').checked?'Döngü tahmini açık. Sonraki dolum iptal edilirse yanlış ön uyarı gelebilir. Başlangıç modunu seç.':'Döngü tahmini kapalı. Başlangıç modunu seç.';
};
$('save').onclick=()=>{
 const header='kaynak,cift_goruntu,ag_payi,kosullu,esik_kilidi,zaman_sn,seviye_cm,hiz_cm_sn,kalan_sn,durum,cizgi_belirginligi,islem_ms,ust_cm,esik_cm,motor,cnn_ms,gidis_donus_ms,alt_sn,ust_sn,bos_referans,yontem,kayma_x,kayma_y,desen,cnn_destek,yardimci_cm,ret_nedeni,uyumlu_yardimci_cm,duraklama,egim_deg,hareket,ongoru_sn,gecis_puani,pompa,litre';
 const body=data.map(r=>[mode,r.paired?1:0,r.surface?.ag_pay,r.conditional?1:0,r.latched?1:0,r.t,r.cm,r.speed,r.eta,r.state,r.score,r.ms,$('span').value,$('limit').value,r.motor,r.cnn_ms,r.rtt,r.lo,r.hi,r.ref,r.method,r.surface?.dx,r.surface?.dy,r.surface?.desen,r.surface?.cnn,r.ek_cm,r.cm==null?'"'+r.note.replaceAll('"','""')+'"':'',r.destek_cm,r.plateau?1:0,r.profil?.angle,r.hareket,r.ongoru?.sure_sn,r.ongoru?.gecis_puani,r.pompa?.durum,r.pompa?.litre].join(','));
 const a=document.createElement('a');a.download='aqua-'+mode+'.csv';
 a.href=URL.createObjectURL(new Blob([[header,...body].join('\n')],{type:'text/csv'}));
 a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
};
$('area').oninput=()=>status(last);
window.addEventListener('pagehide',release);
choose('sample');
