export const $=id=>document.getElementById(id);
export const decimal=(v,n=2)=>Number(v).toFixed(n).replace('.',',');
export const mmss=s=>[Math.floor(s/60),Math.floor(s)%60].map(v=>String(v).padStart(2,'0')).join(':');
export function context(canvas){
  const {clientWidth:w,clientHeight:h}=canvas;
  const r=Math.min(2,devicePixelRatio);
  if(canvas.width!==Math.round(w*r)||canvas.height!==Math.round(h*r)){
    canvas.width=Math.round(w*r);canvas.height=Math.round(h*r)
  }
  const c=canvas.getContext('2d');
  c.setTransform(r,0,0,r,0,0);c.clearRect(0,0,w,h);return {c,w,h}
}
const axes=[['Yalpa','#68e1cf'],['Yunuslama','#79bdf8'],['Sapma','#ffa46f']];
$('axes').innerHTML=axes.map(([name,col],i)=>'<div class="axis" style="--c:'+col+'"><label><i></i>'+name+'</label><canvas id="a'+i+'"></canvas><b id="v'+i+'"></b></div>').join('');
export function mini(track,i){
  axes.forEach(([name,col],k)=>{
    const {c,w,h}=context($('a'+k));
    const rows=track?.rows.slice(Math.max(i-59,0),i+1).map(r=>r[k+1])||[],s=rows.at(-1);
    $('v'+k).textContent=rows.length?((s>=0?'+':'')+decimal(s)+' °/s'):'—';
    c.strokeStyle='#334253';c.lineWidth=1;c.beginPath();c.moveTo(0,h/2);c.lineTo(w,h/2);c.stroke();
    const peak=Math.max(.35,...rows.map(Math.abs));
    c.strokeStyle=col;c.lineWidth=1.45;c.lineJoin='round';c.beginPath();
    rows.forEach((a,j)=>c.lineTo(w*(60-rows.length+j)/59,h/2-a/peak*h*.43));c.stroke();
  });
}
export function trace(track,t){
  const {c,w,h}=context($('wave'));
  if(!track||h<10||!track.rows.length)return;
  const live=track.live,span=live?30:track.len,start=live?Math.max(0,t-span):0;
  const x=a=>(a-start)/span*(w-4)+2;
  const baseline=h-21;
  const steps=w>880?10:w>590?6:4;
  c.font='10.5px Menlo, monospace';
  c.lineWidth=1;
  for(let i=0;i<=steps;i++){
    const q=start+span*i/steps,p=x(q);
    c.strokeStyle='#263443';c.beginPath();c.moveTo(p,8);c.lineTo(p,baseline+1);c.stroke();
    c.fillStyle='#8ea6bc';c.textAlign=i===0?'left':i===steps?'right':'center';c.fillText(mmss(q),p,h-3)
  }
  const rows=live?track.rows.slice(-320):track.rows;
  const ceiling=Math.sqrt(track.max);
  let path=new Path2D();path.moveTo(0,baseline);
  for(const r of rows)path.lineTo(x(r[0]),baseline-(baseline-12)*Math.sqrt(r[4])/ceiling);
  const px=x(t);
  const area=new Path2D(path);area.lineTo(x(rows.at(-1)[0]),baseline);area.closePath();
  for(let k=0;k<2;k++){
    c.save();c.beginPath();c.rect(k?px:0,0,k?w:w-(w-px),h);c.clip();
    const gradient=c.createLinearGradient(0,8,0,baseline);
    gradient.addColorStop(0,k?'#689add72':'#53d5cb9a');gradient.addColorStop(1,k?'#4573a126':'#378b992d');
    c.fillStyle=gradient;c.fill(area);c.strokeStyle=k?'#71afe3':'#68e1d1';c.lineWidth=1.15;c.stroke(path);c.restore();
  }
  for(const [a,b] of track.choices){
    if(a<start)continue;
    c.beginPath();c.arc(x(a),6,Math.min(2.9,w/(live?40:track.choices.length*3)),0,Math.PI*2);
    c.fillStyle=b==='y'?'#57e7b0':'#ff8176';c.fill()
  }
  c.strokeStyle='#ecfaff';c.lineWidth=1.4;c.beginPath();c.moveTo(px,4);c.lineTo(px,baseline+3);c.stroke();
  c.fillStyle='#ecfaff';c.beginPath();c.arc(px,5,4,0,Math.PI*2);c.fill()
}
