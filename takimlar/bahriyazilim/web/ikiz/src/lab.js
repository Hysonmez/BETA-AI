import {simulate,defaults,vesselParams} from './hydro.js'
import {$,decimal,context} from './charts.js'

const presets={still:{...defaults,height:0},head:{...defaults,bearing:0},cross:defaults,beam:{...defaults,bearing:90}};
const fields=[['Yalpa','#68e1cf',1,180/Math.PI,'°'],['Yunuslama','#79bdf8',2,180/Math.PI,'°'],['Düşey','#ffb076',0,100,' cm']];
const signed=v=>(v<-.005?'−':v>=.005?'+':'')+decimal(Math.abs(v));
$('poses').innerHTML=fields.map(([name,col],j)=>'<div class="axis" style="--c:'+col+'"><label><i></i>'+name+'</label><canvas id="plot'+j+'"></canvas><b id="pose'+j+'"></b></div>').join('');

export function motion(track,s){
  const recent=track.poses.slice(Math.max(0,s.i-59),s.i+1);
  fields.forEach(([,col,index,factor,unit],j)=>{
    const {c,w,h}=context($('plot'+j));
    const a=recent.map(p=>p[index]*factor);
    const peak=Math.max(.1,...a.map(Math.abs));
    $('pose'+j).textContent=signed([s.heave,...s.rot][index]*factor)+unit;
    c.strokeStyle='#334253';c.lineWidth=1;c.beginPath();c.moveTo(0,h/2);c.lineTo(w,h/2);c.stroke();
    c.strokeStyle=col;c.lineWidth=1.45;c.lineJoin='round';c.beginPath();
    a.forEach((v,k)=>c.lineTo(w*(60-a.length+k)/59,h/2-v/peak*h*.43));c.stroke();
  });
}
export function lab(onChange){
  let current=null,next=defaults,update=0;
  const buttons=Array.from(document.querySelectorAll('[data-sea]'));
  function labels(p){
    $('hSea').value=Math.round(p.height*100);$('tSea').value=Math.round(p.period*10);$('dSea').value=p.bearing;
    const direction=({0:'Baş',90:'Sancak',[-90]:'İskele',180:'Kıç',[-180]:'Kıç'})[p.bearing]||(p.bearing>0?'Sancak':'İskele');
    $('hVal').textContent=decimal(p.height)+' m';$('tVal').textContent=decimal(p.period,1)+' s';
    $('dVal').textContent=direction+' · '+Math.abs(p.bearing)+'°';
    $('dSea').setAttribute('aria-valuetext',$('dVal').textContent);
    $('tSea').setAttribute('aria-valuetext',$('tVal').textContent);
    for(const b of buttons){
      const q=presets[b.dataset.sea];
      b.setAttribute('aria-pressed',String(p.height===0?q.height===0:q.height===p.height&&q.period===p.period&&q.bearing===p.bearing));
    }
  }
  function choose(p){
    labels(next=p);
    if(!update)update=requestAnimationFrame(()=>{update=0;current=simulate(next);onChange(current)});
  }
  for(const id of ['hSea','tSea','dSea'])$(id).oninput=()=>choose({height:+$('hSea').value/100,period:+$('tSea').value/10,bearing:+$('dSea').value});
  buttons.forEach(b=>b.onclick=()=>choose(presets[b.dataset.sea]));
  $('restore').onclick=()=>choose(defaults);
  labels(defaults);
  return ()=>current??=simulate(next);
}
export function notes(track){
  const p=track.params,v=vesselParams;
  const peak=[0,1,2].map(j=>Math.max(...track.poses.map(q=>Math.abs(q[j]))));
  return '<p><strong>Simülasyon · Fiziksel ölçüm yok</strong><br>Bağıl su seviyesi, her gövdede 12 noktada kaldırma kuvvetini değiştirir. Ağırlık merkezi, ek kütle ve sönüm, gövdenin tepki hızını belirler. Model, ileri yol almayan bir teknenin düşey hareketini, yalpasını ve yunuslamasını hesaplar.</p>'+
  '<p>Dalga yönü başa göre ölçülür. 0° baştan, +90° sancaktan, −90° iskeleden gelir. Yükseklik üç dalganın toplam tepe ile çukur arasındaki kuramsal üst sınırıdır.</p>'+
  '<div class="compare"><div>Varsayılan kütle<b>'+decimal(v.mass/1000,2)+' t</b></div><div>Ana dalga boyu<b>'+decimal(9.81*p.period**2/(2*Math.PI),1)+' m</b></div></div>'+
  '<p><strong>90 saniye boyunca en büyük mutlak değerler</strong><br>Yalpa '+decimal(peak[1]*180/Math.PI)+'° · Yunuslama '+decimal(peak[2]*180/Math.PI)+'° · Düşey '+decimal(peak[0]*100,1)+' cm</p>'+
  directionTable(track)+'<button id="saveSim">Simülasyon verisini indir · CSV</button>'+
  '<p>Yaklaşık 6,05 m boy, 2,22 m gövde merkezleri arası mesafe ve 0,55 m su çekimi varsayıldı. Model fiziksel tekneyle kalibre edilmedi. Akıntı, çarpma, kırılan dalgalar ve itki hesaplanmaz. Açısal hız iki dönme ekseninin 100 ms içindeki bileşke RMS değeridir.</p>'+
  '<p>100 Hz çözüm · 10 Hz gösterim · Model kararları, canlı IMU ve yarışma ölçümlerinden bağımsız.</p>';
}

function directionTable(track){
  const base=track.params;
  const angles=Array.from(new Set([0,base.bearing,90]));
  const rows=angles.map(angle=>{
    const s=angle===base.bearing?track:simulate({...base,bearing:angle});
    const maximum=j=>Math.max(...s.poses.map(row=>Math.abs(row[j])))*180/Math.PI;
    const rms=Math.sqrt(s.rows.slice(1).reduce((acc,r)=>acc+r[4]**2,0)/(s.rows.length-1));
    return '<tr class="'+(angle===base.bearing?'pick':'')+'"><td>'+angle+'°</td><td>'+decimal(maximum(1))+'°</td><td>'+decimal(maximum(2))+'°</td><td>'+decimal(rms)+'</td></tr>';
  });
  return '<table><thead><tr><th>Geliş</th><th>Yalpa</th><th>Yunuslama</th><th>RMS</th></tr></thead><tbody>'+rows.join('')+'</tbody></table>'+
    '<p class="stamp">Aynı yükseklik ve periyotta en büyük mutlak açılar ve 90 saniyelik açısal hız RMS değeri (°/s). Seçili yön renkli gösterilir.</p>';
}
export function saveSimulation(track){
  if(!track.sim)return;
  const p=track.params,lines=['source,time_s,height_envelope_m,main_period_s,wave_from_deg,heave_m,roll_deg,pitch_deg,roll_rate_deg_s,pitch_rate_deg_s,rms_100ms_deg_s'];
  for(let i=0;i<track.rows.length;i++){
    const r=track.rows[i],a=track.poses[i];
    lines.push('SIMULATION,'+[r[0],p.height,p.period,p.bearing,a[0],a[1]*180/Math.PI,a[2]*180/Math.PI,r[1],r[2],r[4]].map(v=>v.toFixed(6)).join(','));
  }
  const link=document.createElement('a');
  link.href=URL.createObjectURL(new Blob([lines.join('\n')+'\n'],{type:'text/csv;charset=utf-8'}));
  link.download='STABIL-SIMULASYON-'+Math.round(100*p.height)+'cm-'+p.period+'s-'+p.bearing+'deg.csv';
  link.click();setTimeout(()=>URL.revokeObjectURL(link.href),3000);
}
