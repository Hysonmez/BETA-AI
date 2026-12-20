import {world} from '../web/ikiz/src/world.js'
import {Track,D} from '../web/ikiz/src/track.js'
import {icon} from '../web/ikiz/src/icons.js'
import {tracks as raw,archive} from './trace.json'

const $=id=>document.getElementById(id),all=s=>Array.from(document.querySelectorAll(s))
const text=(id,v)=>{$(id).textContent=String(v)}
const fmt=(x,n=2)=>Number.isFinite(x)?x.toFixed(n).replace('.',','):'—'
const percent=n=>100*n+'%'
const time=t=>[Math.floor(t/60),Math.floor(t%60)].map(n=>String(n).padStart(2,'0')).join(':')
const tracks=raw.map(o=>new Track(o))
const keys=tracks.map(o=>o.key)
const options=Object.fromEntries(tracks.map(o=>[o.key,o]))
all('[data-icon]').forEach(el=>el.innerHTML=icon(el.dataset.icon))
for(const track of tracks)$('source').add(new Option(track.name,track.key))
for(let n=0;n<9;n++)$('slots').append(document.createElement('i'))

let track, scene, t=0, playing=false, last=0, lastFrame='', azBase=0, dirty=true
const views=all('[data-view]')
const active=k=>views.forEach(el=>el.classList.toggle('active',el.dataset.view===k))
try {
  scene=world($('viewer'),active)
  views.forEach(el=>el.onclick=()=>el.dataset.view==='orbit'?scene.orbitCam():scene.setView(el.dataset.view))
}catch{
  text('viewer','3B görüntü için WebGL 2 gerekli.')
  views.forEach(el=>el.disabled=true)
}

function history(i){
  const canvas=$('chart'),w=canvas.clientWidth,h=canvas.clientHeight
  if(!w||!h)return
  const scale=Math.min(devicePixelRatio,2)
  if(canvas.width!==Math.round(w*scale)||canvas.height!==Math.round(h*scale)){
    canvas.width=Math.round(w*scale);canvas.height=Math.round(h*scale)
  }
  const ctx=canvas.getContext('2d')
  ctx.setTransform(scale,0,0,scale,0,0)
  ctx.clearRect(0,0,w,h)
  const rows=track.rows,end=rows[i][0]
  const begin=track.find(end-8),x0=34,x1=w-12
  const x=n=>x0+(x1-x0)*(n-end+8)/8.22
  // Only use timestamps up to the current block. Future markers are nominal.
  const target=j=>j+2<=i?rows[j+2][0]:end+(j+2-i)*.1
  const marks=[],forecast=[]
  let peak=2
  for(let j=Math.max(0,begin-2);j<=i;j++){
    const r=rows[j]
    if(r[0]>=end-8){marks.push([r[0],r[4]]);peak=Math.max(peak,r[4])}
    if(r[7]!=null&&target(j)>=end-8){forecast.push([target(j),r[7]]);peak=Math.max(peak,r[7])}
  }
  const step=peak<5?1:peak<15?2:peak<60?10:20
  const cap=Math.ceil(peak*1.08/step)*step, y=a=>h-11-(h-20)*a/cap
  ctx.font='11px ui-monospace, monospace'
  ctx.lineWidth=1
  ctx.textAlign='left'
  for(const value of [0,cap]){
    ctx.fillStyle='#a6bacd';ctx.fillText(value,2,y(value)+4)
    ctx.strokeStyle='#2b4052';ctx.beginPath();ctx.moveTo(x0,y(value));ctx.lineTo(x1,y(value));ctx.stroke()
  }
  for(let a=0;a<=8;a+=2){
    const v=x(end-a)
    ctx.beginPath();ctx.moveTo(v,7);ctx.lineTo(v,h-10);ctx.stroke()
  }
  ctx.strokeStyle='#ffb965';ctx.setLineDash([4,4])
  ctx.beginPath();ctx.moveTo(x0,y(1.5));ctx.lineTo(x1,y(1.5));ctx.stroke()
  ctx.setLineDash([])
  const path=(data,c,fill)=>{
    if(!data.length)return
    ctx.strokeStyle=c;ctx.lineWidth=1.8;ctx.lineJoin='round';ctx.beginPath()
    data.forEach(([a,b],j)=>ctx[j?'lineTo':'moveTo'](x(a),y(b)))
    ctx.stroke()
    if(fill){
      const grad=ctx.createLinearGradient(0,0,0,h)
      grad.addColorStop(0,c+'55');grad.addColorStop(1,c+'02');ctx.fillStyle=grad
      ctx.lineTo(x(data.at(-1)[0]),y(0));ctx.lineTo(x(data[0][0]),y(0))
      ctx.closePath();ctx.fill()
    }
    const [a,b]=data.at(-1)
    ctx.beginPath();ctx.arc(x(a),y(b),3.7,0,Math.PI*2);ctx.fillStyle=c;ctx.fill()
  }
  path(forecast,'#b3a2ff',false)
  path(marks,'#60f5cc',true)
}

function decision(i){
  const rows=track.rows
  const requests=track.requests
  let qi=requests.findLastIndex(q=>q.start<=i)
  const q=requests[qi],shown=q&&i>=q.pick,reached=shown&&i>=q.pick+2
  const s=shown?q.pick:i
  const good=reached&&q.yes&&q.aiOK, bad=reached&&q.yes&&!q.aiOK
  $('decision').dataset.state=good?'good':bad?'bad':'wait'
  text('req',q?'İstek '+(qi+1)+' / '+requests.length:'İlk 2 saniye')
  text('choice',!q?'Hazırlık':!shown?'Bekle':q.yes?'Önerildi':'Çekimser')
  text('outcome',!q?'Veri toplanıyor':!shown?'Aday '+(i-q.start+1)+' / 9':!reached?'Hedef bekleniyor':good?'Doğru öneri':bad?'Hatalı öneri':'Öneri verilmedi')
  const delay=q?(rows[s][0]-rows[q.start][0])*1000:null
  Array.from($('slots').children).forEach((el,k)=>el.className=!q||k>s-q.start?'':k===s-q.start?'on':'past')
  text('estimate',shown?fmt(q.mu):'—')
  text('actual',reached?fmt(rows[q.pick+2][4]):'—')
  text('delay',fmt(delay,0))
  text('closed',(q?.closed||0)+' önceki istek')
  for(const key of ['mild','rough']){
    const n=q?.[key]||0
    $(key).style.width=percent(n/48)
    text(key==='mild'?'mn':'rn',n+' / 48')
  }
  const completed=requests.filter(a=>a.start+10<=i)
  text('progress',completed.length+' tamamlandı')
  const total={ay:0,ax:0,an:0,by:0,bx:0,bn:0}
  for(const f of completed){
    total[!f.yes?'an':f.aiOK?'ay':'ax']++
    total[f.base==null?'bn':f.baseOK?'by':'bx']++
  }
  for (const [id,n] of Object.entries(total))text(id,n)
}

function frame(dt=0,snap=false){
  const v=track.at(t)
  if(scene&&(playing||dirty||snap||scene.awake()))scene.draw(t,dt,[v.rot[0],v.rot[1],v.rot[2]-azBase],1,snap)
  const k=track.key+'.'+v.i
  if(k!==lastFrame||dirty||snap){
    lastFrame=k
    history(v.i)
    decision(v.i)
    text('current',fmt(v.r[4]))
    text('forecast',fmt(v.r[7]))
    const [roll,pitch]=v.rot.map(r=>r/D)
    text('roll',fmt(roll,1)+'°')
    text('pitch',fmt(pitch,1)+'°')
    $('horizon').setAttribute('transform','rotate('+(-roll)+') translate(0 '+Math.max(-24,Math.min(24,pitch*1.7))+')')
    dirty=false
  }
  text('clock',time(t));$('time').value=t
  $('time').style.setProperty('--done',percent(t/track.len))
}
function play(flag){
  playing=flag;last=0
  $('play').innerHTML=icon(playing?'pause':'play')
  $('play').setAttribute('aria-label',playing?'Duraklat':'Oynat')
}
function seek(seconds,pause=true){
  t=Math.max(0,Math.min(seconds,track.len))
  if(pause)play(false)
  azBase=track.at(t).rot[2]
  dirty=true;frame(0,true)
}
function load(key){
  track=options[key]
  $('time').max=track.len
  $('source').value=key
  text('length',time(track.len))
}
function jump(caseName){
  const [k,select]=caseName==='error'?[4,q=>q.yes&&!q.aiOK]:caseName==='cal'?[5,q=>q.mild>=12]:[1,q=>q.yes&&q.aiOK]
  load(keys[k])
  const request=track.requests.find(select)||track.requests.at(-1)
  seek(track.rows[request.start+10][0]+.001)
}
function step(direction){
  const times=track.requests.map(q=>track.rows[q.start+10][0]+.001)
  const other=direction>0?times.find(n=>n>t+.05):times.findLast(n=>n<t-.05)
  seek(other??(direction>0?track.len:0))
}
$('time').oninput=()=>seek(Number($('time').value))
$('prev').onclick=()=>step(-1)
$('next').onclick=()=>step(1)
$('play').onclick=()=>{if(t>=track.len)seek(0);play(!playing)}
$('source').onchange=()=>{load($('source').value);seek(0);play(true)}
all('[data-jump]').forEach(el=>el.onclick=()=>jump(el.dataset.jump))
$('info').onclick=()=>{play(false);$('method').showModal()}
$('full').onclick=async()=>{
  if(document.fullscreenElement)await document.exitFullscreen()
  else await document.documentElement.requestFullscreen()
}
if(!document.fullscreenEnabled)$('full').hidden=true
document.addEventListener('keydown',e=>{
  if(e.target.closest('input,select,button,dialog,a')||$('method').open)return
  if(e.key===' '){e.preventDefault();$('play').click()}
  if(e.key==='ArrowRight')step(1)
  if(e.key==='ArrowLeft')step(-1)
})
new ResizeObserver(()=>dirty=true).observe($('chart'))
function animate(now){
  const dt=last?Math.min(.25,(now-last)*.001):0
  last=now
  if(playing){
    t+=dt*Number($('rate').value)
    if(t>=track.len){t=track.len;dirty=true;play(false)}
  }
  if(playing||dirty||scene?.awake())frame(dt)
  requestAnimationFrame(animate)
}

function instruments(){
  const hardware=m=>{
    text('cpu',fmt(m?.cpu,1));text('rss',fmt(m?.rss,1));text('temp',fmt(m?.temp,1))
  }
  if(!document.documentElement.hasAttribute('data-input')||location.protocol!=='http:'||!['127.0.0.1','localhost'].includes(location.hostname)||location.pathname!=='/'){
    hardware(archive);return
  }
  text('boardName','O1 · V2.1')
  text('cpuTitle','CPU sistem');text('rssTitle','Süreç RSS');text('tempTitle','En sıcak')
  let lastMetric=null,lastImu=null,ended=false
  const status=()=>{
    const now=performance.now()
    const live=lastMetric&&now-lastMetric<6000
    $('board').dataset.state=live?'live':'off'
    text('archive',ended?'Akış bitti':live?'Canlı telemetri':lastMetric?'Akış kesildi':'Veri bekleniyor')
    if(!live)hardware(null)
    if(!lastImu||now-lastImu>1500)text('sensor','Ayrı IMU · Sinyal yok')
  }
  const feed=new EventSource('/stream')
  status()
  feed.onmessage=e=>{
    const m=JSON.parse(e.data)
    if(m.end){ended=true;feed.close();lastMetric=lastImu=null;status();text('archive','Akış bitti');return}
    if(m.source==='O1-21'){lastMetric=performance.now();hardware(m)}
    if(m.source==='ICM-20948'){lastImu=performance.now();text('sensor','Ayrı canlı IMU · '+fmt(m.rms)+' °/s')}
    status()
  }
  setInterval(status,500)
}
instruments()
jump('good')
requestAnimationFrame(animate)
