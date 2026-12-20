import {motion,lab,notes,saveSimulation} from './lab.js'
import {explanation} from './explain.js'
import {world} from './world.js'
import {Track,D,liveRow} from './track.js'
import records from './tracks.json'
import {icon} from './icons.js'
import {$,decimal,mmss,mini,trace} from './charts.js'

const elms=s=>Array.from(document.querySelectorAll(s));
elms('[data-ic]').forEach(e=>e.innerHTML=icon(e.dataset.ic));
const menu=elms('[data-view]'),viewMode=m=>{menu.forEach(b=>b.classList.toggle('selected',b.dataset.view===m));$('orbit').setAttribute('aria-pressed',String(m==='orbit'))};
const test=!!document.documentElement.dataset.rehearsal;let showPin=false;
let scene;
try{scene=world($('view'),viewMode)}
catch(err){$('error').hidden=false;$('error').textContent='3B sahne açılamadı. WebGL 2 destekleyen bir tarayıcıda donanım hızlandırmasını etkinleştirin. Ölçüm kayıtları aşağıda çalışmaya devam ediyor.';console.error(err)}
const tracks=records.map(r=>new Track(r));
let track=tracks[0],t=7.82,speed=1,playing=!matchMedia('(prefers-reduced-motion: reduce)').matches;
let last=0,dirty=true,uiStamp=-1,previous='',origin=null,connection=null,seq=null,lastPacket=0,disconnected=false,opening=false;
const timeFmt=v=>decimal(v)+' °/s';
const set=(id,v)=>{if($(id).textContent!==String(v))$(id).textContent=v};
const statuses={y:'Ölçüm için uygun',w:'Daha iyi an bekleniyor',n:'Temkinli kal',i:'Hareket izleniyor',x:'Veri güvenilir değil'};
const circle=Array.from({length:36},(_,i)=>'<path d="M38 4v'+(i%9===0?8:i%3===0?6:3)+'" stroke="#d9f5fd" opacity="'+(i%3?'.56':'1')+'" stroke-width="1.3" transform="rotate('+i*10+' 38 38)"/>').join('');
$('dial').innerHTML=circle+'<g id="needle"><path d="m38 3 5 15-5-3-5 3Z" fill="#ff9664"/><path d="m38 73 4-11-4 3-4-3Z" fill="#dcf8fd"/></g>';
const experiment=lab(fresh=>{if(track.sim){track=fresh;chrome();last=0}});
let saved=null,labTime=0;
function switchLab(){
  if(track.live)return;
  if(track.sim){
    labTime=t;
    ({track,t,playing}=saved);
  }else{
    saved={track,t,playing};
    track=experiment();t=labTime;
    playing=!matchMedia('(prefers-reduced-motion: reduce)').matches;
  }
  last=0;chrome();
}
$('lab').onclick=switchLab;
function details(){
  if(!track.sim)return;
  pop('Dalga ve gövde',notes(track));
  $('saveSim').onclick=()=>saveSimulation(track);
}
$('physics').onclick=details;
function chrome(){
  const live=track.live,sim=!!track.sim;
  $('needle').style.visibility=sim&&!track.params.height?'hidden':'visible';
  document.body.classList.toggle('hydro',sim);
  for(const id of ['seaLab','poses','physics','simLegend'])$(id).hidden=!sim;
  for(const id of ['decision','dvl','axes','label'])$(id).hidden=sim;
  document.querySelector('.legend').hidden=sim;
  $('lab').hidden=live;
  $('lab').setAttribute('aria-pressed',String(sim));
  $('lab').querySelector('span').textContent=sim?'Kayda dön':'Simülasyon';
  for(const k of ['title','aria-label']){
    $('lab').setAttribute(k,sim?'Kayda dön':'Dalga simülasyonu');
    $('next').setAttribute(k,sim?'5 saniye ileri':'Sonraki karar');
    $('prev').setAttribute(k,sim?'5 saniye geri':'Önceki karar');
  }
  $('seek').setAttribute('aria-label',sim?'Simülasyon zamanı':'Kayıt zamanı');
  set('movement',sim?'Gövde tepkisi':'Gövde hareketi');
  $('track').disabled=live||sim;
  $('trackbox').style.display=live||sim?'none':'';
  $('live').title=live?'Kayıtlı seyre dön':'Canlı kart bağlantısı';
  $('live').setAttribute('aria-label',$('live').title);
  $('play').innerHTML=icon(playing?'pause':'play');
  $('play').setAttribute('aria-label',playing?'Duraklat':'Oynat');
  for(let id of ['play','prev','next','speed','seek'])$(id).disabled=live;
  $('seek').max=track.len||1;
  $('live').setAttribute('aria-pressed',String(live));
  $('live').querySelector('span').textContent=live?'Kayda dön':'Canlı O1';
  set('length',live?'/ CANLI':'/ '+mmss(track.len));
  set('feed',live?(disconnected?'KESİNTİ':opening?'BAĞLANIYOR':test?'SİNYAL TESTİ':'CANLI'):playing?'KAYIT':'KAYIT · DURAKLATILDI');
  set('feedextra',track.name);
  document.querySelector('.compass').title=track.live||track.key==='board'?'Kısa süreli bağıl dönüş · 5 sn sönüm':'Başlangıca göre dönüş · Coğrafi kuzey değildir';
  document.querySelector('.point').style.background=live?(disconnected?'#ff8176':opening?'#ffc15e':'#57e7b0'):'#ffad59';
  set('foot',live?(test?'BAĞLANTI TESTİ · Yapay sinyal · Sensör bağlı değil':'O1 · ICM-20948  /  GRU · Kart CPU'):track.key==='board'?'Kayıt · O1-05 / ICM-20948 · Kart CPU':'Kayıt · DMIAN / IMU 1 · Önceden hesaplanmış GRU');
  set('orient',(track.live||track.key==='board'?'Kısa süreli bağıl hareket · 5 sn sönüm':'Jiroskop + ivmeölçer · Bağıl yönelim')+' · Temsili sahne');
  if(sim){
    set('feed','SİMÜLASYON');set('feedextra',playing?'Dalga deneyi':'Duraklatıldı');
    set('foot','Hidrodinamik simülasyon · Sensör ve yapay zekâ kapalı');
    set('orient','Temsili gövde · Başa göre dalga geliş açısı');
    document.querySelector('.compass').title='Dalganın geldiği yön · Baş 0°';
    dirty=true;return;
  }
  if(!track.dvl.length){
    $('dvl').querySelector('b').textContent='Kaynak bilgisi';set('dvltext',live?'Canlı sensör durumu':track.key==='board'?'O1-05 · Sabit IMU kaydı':'IMU 1 · Manevra kaydı');
  }else $('dvl').querySelector('b').textContent='Doppler seçimi';
  dirty=true;
}
function redraw(s){
  if(track.sim){
    const angle=track.params.bearing;
    $('needle').setAttribute('transform','rotate('+angle+' 38 38)');
    set('bearing',track.params.height===0?'—':angle+'°');
    set('power',decimal(s.r[4]));set('time',mmss(t));$('seek').value=t;
    $('seek').setAttribute('aria-valuetext',mmss(t));
    motion(track,s);trace(track,t);return;
  }
  const blocked=disconnected||opening||!s;
  const e=blocked?null:s.e;
  const state=disconnected?'x':e?.[0]||'i';
  if(state!==previous){$('decision').dataset.type=state;$('lamp').innerHTML=icon(state);previous=state}
  set('advice',opening?'Bağlantı bekleniyor':statuses[state]);
  const available=e&&state!=='x',upper=available?e[3]:0;
  set('up',available?timeFmt(upper):'—');
  const scale=upper<=3?3:Math.ceil(upper*1.12);
  $('fill').style.width=(100*upper/scale)+'%';$('tick').style.left=(150/scale)+'%';set('max',scale);
  set('delay',available?e[1]*100+' ms':'—');
  set('observed',available&&s.measured!=null?timeFmt(s.measured):'—');
  $('observed').style.color=available&&s.measured>1.5?'var(--red)':'';
  set('power',blocked?'—':decimal(s.r[4]));
  set('time',mmss(t));$('seek').setAttribute('aria-valuetext',mmss(t));
  if(!track.live)$('seek').value=t;
  let angle=blocked?0:s.rot[2]/D;angle=((angle%360)+360)%360;if(angle>180)angle-=360;
  $('needle').setAttribute('transform','rotate('+angle+' 38 38)');set('bearing',blocked?'—':Math.round(angle)+'°');
  if(track.dvl.length){
    const q=track.packet(t);
    set('dvltext',q?'Paket '+(q[2]+1)+' / '+q[3].length+'  ·  '+Math.round(q[3][q[2]]*1000)+' ms':'İlk pencere bekleniyor');
  }
  mini(blocked?null:track,s?.i||0);trace(blocked?null:track,t)
}
function frame(now,freeze=false){
  const delta=last?Math.min(.25,Math.max(0,(now-last)/1000)):0;last=now;
  if(track.live&&!disconnected&&performance.now()-lastPacket>(opening?6500:1500))drop();
  if(playing&&!track.live&&!freeze&&!document.hidden&&!$('pop').open){
    t+=delta*speed;
    if(t>=track.len){t=track.len;playing=false;chrome()}
  }
  const s=track.rows.length?track.at(t):null;
  if(dirty||now-uiStamp>65||freeze){
    redraw(s);dirty=false;uiStamp=now;
  }
  const cam=scene?.draw(t,delta,s?.rot||[0,0,0],1,freeze,track.sea,s?.heave||0);
  const pin=$('pin'),kind=s?.e?.[0],age=s&&s.j>=0?t-track.rows[s.j][0]:Infinity;
  const pulse=!opening&&!disconnected&&age<1.40&&['w','y','n'].includes(kind);
  pin.hidden=!!track.sim||(!showPin&&!pulse);
  if(cam&&!pin.hidden){
    pin.classList.toggle('pulse',pulse&&playing||pulse&&track.live);
    pin.style.setProperty('--signal',pulse?({y:'#75ffd1',n:'#ffad9e',w:'#ffdd91'})[kind]:'#b7f3ff');
    set('pintxt',pulse?({y:'Ölçüm önerisi',n:'Öneri yok',w:'Bekle'})[kind]:'IMU · Temsili konum');
    const [x,y]=cam.project(-.18,1.34,0);
    $('pin').style.transform='translate('+Math.round(x)+'px,'+Math.round(y-75)+'px)';
  }
}
let drawn=0;
function loop(now){
  if(dirty||((playing||track.live||scene?.awake())&&now-drawn>=1000/55)){drawn=now;frame(now)}
  else if(!playing&&!track.live&&!scene?.awake())last=now;
  requestAnimationFrame(loop);
}
function jump(seconds){if(!track.live){t=Math.max(0,Math.min(track.len,seconds));dirty=true;last=0}}
function toggle(){if(track.live)return;if(t>=track.len)t=0;playing=!playing;chrome()}
function step(dir){
  if(track.live)return;
  if(track.sim){playing=false;jump(t+dir*5);chrome();return}
  const pick=dir>0?track.choices.find(q=>q[0]>t+.025):track.choices.filter(q=>q[0]<t-.27).at(-1);
  playing=false;jump(pick?pick[0]+.24:dir>0?track.len:0);chrome();
}
function selectTrack(key){
  if(connection){connection.close();connection=null}
  track=tracks.find(r=>r.key===key)||tracks[0];
  $('track').value=track.key;opening=disconnected=false;
  t=0;playing=true;last=0;chrome();
}
function pop(title,body){
  set('popTitle',title);$('detail').innerHTML=body;
  if(!$('pop').open)$('pop').showModal()
}
function about(){
  if(track.sim)return details();
  pop('Veri ve gösterim','<p><strong>Bahrirota STABIL · İDA dijital ikizi</strong><br>Bir sonraki ölçüm için daha sakin bir an bulunabilir mi? Sistem son 2 saniyeyi değerlendirir. Her 5 saniyede bir istek oluşturur. 100 ms hazırlıktan sonra en çok 900 ms ek beklemeye izin verir.</p>'+
  '<p><strong>Kaynaklar</strong><br>Seyir 12 ve 13 gerçek H2OmniX kayıtlarıdır. Seyir 01 yoğun manevra örneğidir. O1-05 sabit kartın kayıtlı jiroskop verisidir. Canlı kip yalnız bağlı karttan veri alır.</p>'+
  '<p><strong>Yönelim</strong><br>Tekne kayıtlarında jiroskop üç eksende tümleştirilir. Yalpa ve yunuslama için ivmeölçerle kayma azaltılır. Kadran göreli dönüşü gösterir. O1 akışında yalnız jiroskop bulunduğundan yönelime 5 saniyelik sönüm uygulanır. Sensör değerleri ve GRU kararları bu görsel filtreden etkilenmez. Mutlak rota, konum ve dalga yüksekliği ölçülmez. Kayma oluşabilir. Tekne, deniz ve kıyı temsilidir. Çizgiler açısal hızdır. Küçük grafikler son 6 saniyede kendi ölçeğine, alt grafik karekök ölçeğine göre çizilir.</p>'+
  '<p><strong>Karar</strong><br>Üst tahmin 1,5 °/s eşiğini geçerse öneri verilmez. Gerçekleşen değer hedef blok tamamlandıktan sonra görünür. Son karar bir sonraki isteğe kadar gösterilir. Bu ekran fiziksel komut üretmez.</p>'+
  '<p><strong>Kontroller</strong><br>Sürükle ve yakınlaştır · 1–4 kamera · Boşluk oynat / duraklat · Oklar önceki / sonraki karar · F tam ekran.</p>'+
  '<p><a href="https://huggingface.co/datasets/matkodu/dmian-dataset" target="_blank" rel="noreferrer">DMIAN · Batoš ve Nađ</a> · Apache 2.0 · Three.js MIT</p>');
}
function packets(){
  if(!track.dvl.length)return about();
  const a=track.packet(t);
  if(!a)return pop('Doppler seçimi','Henüz tamamlanmış 900 ms pencere yok. İlk pencere yaklaşık 3. saniyede kapanır.');
  const [end,n,pick,times,err,v]=a;
  pop('Doppler seçimi','<p>'+track.name+' · İstek '+n+' · '+mmss(end)+'</p><p>900 ms boyunca kaydedilen hız paketlerinden <strong>'+(pick+1)+'. paket</strong> saklandı. Modelin seçimi yeşil renkle işaretlendi.</p>'+
    '<table><tr><th>Paket</th><th>An (ms)</th><th>Hız</th><th>Hata</th></tr>'+times.map((a,i)=>'<tr class="'+(i===pick?'pick':'')+'"><td>'+(i+1)+(i===pick?' ✓':'')+'</td><td>'+Math.round(a*1000)+'</td><td>'+decimal(v[i],4)+'</td><td>'+decimal(err[i],4)+'</td></tr>').join('')+'</table>'+
    '<p>İlk ve seçilen paketin hatası<br><strong>'+decimal(err[0],5)+' → '+decimal(err[pick],5)+' m/s</strong></p><p>Hata, seçim sonrası referans hızla hesaplandı. Hız birimi m/s kabul edildi. Bu ağ kayıt sonrasında çalışır. Ana GRU ise ölçüm öncesi zaman önerir.</p>');
}
$('explain').onclick=()=>{
  if(disconnected||opening||!track.rows.length)return pop('Karar açıklaması','<p>Güvenilir ölçüm verisi bekleniyor.</p>');
  pop('Karar açıklaması',explanation(track,t));
};
function drop(){
  if($('pop').open)$('pop').close();
  if(connection)connection.close();
  connection=null;opening=false;disconnected=true;chrome();
  set('feedextra','Veri akışı kesildi');set('dvltext','Canlı O1 akışı durdu');
}
function goLive(){
  if(track.live)return selectTrack($('track').value);
  if(!/^https?:$/.test(location.protocol)||!['127.0.0.1','localhost'].includes(location.hostname)){
    pop('Canlı O1 bağlantısı','<p>Şu anda çevrimdışı kayıt sürümündesin. Canlı görünüm için O1 kartının sensör akışına bağlı yerel sunucu gerekir.</p><p>Kart açıkken STABIL klasöründeki <strong>src.demo10</strong> akışını yerel <strong>bridge.py</strong> uygulamasına bağla. Ardından yerel ekranı aç ve Canlı O1’i seç.</p><p>Bu dosya kart verisi olmadan canlı duruma geçmez.</p>');return;
  }
  if(track.sim)labTime=t;
  opening=true;playing=false;t=0;lastPacket=performance.now();origin=null;seq=null;
  track=new Track({rows:[],dvl:[],name:test?'Yapay sinyal':'ICM-20948',key:'live'});chrome();
  const conn=connection=new EventSource('/stream');
  conn.onmessage=event=>{
    if(conn!==connection)return;
    try{
      const m=JSON.parse(event.data);
      if(m.end||Boolean(m.rehearsal)!==test)throw Error('end');
      const row=liveRow(m);
      if(seq!==null&&(m.seq!==seq+1||m.t-origin-t>.16||m.t-origin-t<.04))throw Error('gap');
      seq=m.seq;origin??=m.t;row[0]-=origin;
      track.append(row);t=row[0];lastPacket=performance.now();dirty=true;
      if(opening){opening=false;chrome()}
    }catch{drop()}
  };
  conn.onerror=()=>{if(conn===connection)drop()};
}
$('track').onchange=e=>selectTrack(e.target.value);
$('live').onclick=goLive;$('play').onclick=toggle;
$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);
$('speed').onchange=e=>{speed=+e.target.value};
$('seek').oninput=e=>jump(+e.target.value);
$('seek').onpointermove=e=>{if(track.live)return;let b=e.currentTarget.getBoundingClientRect();let f=(e.clientX-b.left)/b.width;
  $('tip').hidden=false;$('tip').style.left=Math.max(0,Math.min(b.width-58,b.width*f-30))+'px';set('tip',mmss(Math.max(0,track.len*f)))};
$('seek').onpointerleave=()=>$('tip').hidden=true;
$('info').onclick=about;$('close').onclick=()=>$('pop').close();$('dvl').onclick=packets;
$('pop').onclick=e=>{if(e.target===$('pop')){const a=e.target.getBoundingClientRect();if(e.clientX<a.left||e.clientX>a.right||e.clientY<a.top||e.clientY>a.bottom)e.target.close()}};
$('full').onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else if(document.documentElement.requestFullscreen)await document.documentElement.requestFullscreen();else document.documentElement.webkitRequestFullscreen()}catch{pop('Tam ekran','Tarayıcı penceresinin tam ekran denetimini kullanabilirsin.')}};
menu.forEach(b=>b.onclick=()=>scene?.setView(b.dataset.view));
$('minus').onclick=()=>scene?.scale(.87);$('plus').onclick=()=>scene?.scale(1.15);
$('orbit').onclick=()=>scene?.orbitCam();
$('reset').onclick=()=>scene?.setView('free');
$('label').onclick=()=>{showPin=!showPin;$('label').setAttribute('aria-pressed',String(showPin));dirty=true};
document.addEventListener('keydown',e=>{
  if($('pop').open||e.metaKey||e.altKey||e.ctrlKey||e.target.matches('input,select'))return;
  if(['1','2','3','4'].includes(e.key))menu[Number(e.key)-1].click();
  if(e.code==='Space'){e.preventDefault();toggle()}
  if(e.key==='ArrowLeft')step(-1);if(e.key==='ArrowRight')step(1);
  if(e.key.toLowerCase()==='f')$('full').click();
});
document.addEventListener('visibilitychange',()=>{last=0;dirty=true});
window.addEventListener('resize',()=>dirty=true);
if(location.hash==='#sim'||document.documentElement.hasAttribute('data-sea-start'))switchLab();
chrome();frame(performance.now(),true);requestAnimationFrame(loop)
