'use strict';
// Orthographic mesh renderer. Coordinates: bow +x, starboard +y, deck +z.
function vessel(canvas){
 const g=canvas.getContext('2d'),pi=Math.PI,sin=Math.sin,cos=Math.cos;
 let yaw=.55, tilt=.59,drag=null,frame=null,caseName='birlikte',zoom=1;
 let W,H,scale,roll,pitch,heave,queue,stamp=0;
 const clamp=(x,a,b)=>Math.min(Math.max(x,a),b);
 function project([x,y,z],sea=false){
  if(!sea){
   [y,z]=[y*cos(roll)-z*sin(roll),y*sin(roll)+z*cos(roll)];
   [x,z]=[x*cos(pitch)-z*sin(pitch),z*cos(pitch)+x*sin(pitch)+heave];
  }
  const v=y*cos(yaw)-x*sin(yaw);
  return [W/2+(x*cos(yaw)+y*sin(yaw))*scale,H*.56+(v*sin(tilt)-z*cos(tilt))*scale,v*cos(tilt)+z*sin(tilt)];
 }
 function trace(P,fill,edge,width=.6){
  g.beginPath();for(let i=0;i<P.length;i++){const [x,y]=P[i];if(i)g.lineTo(x,y);else g.moveTo(x,y)}
  if(fill){g.closePath();g.fillStyle=fill;g.fill()}
  if(edge){g.strokeStyle=edge;g.lineWidth=width;g.lineJoin='round';g.stroke()}
 }
 function face(P,color,edge='#1b405477',width=.6,offset=0){
  const p=P.map(q=>project(q));
  queue.push([p.reduce((s,t)=>s+t[2],0)/p.length+offset,p,color,edge,width]);
 }
 function line(a,b,c,w){face([a,b],null,c,w,.02)}
 function flush(){queue.sort((a,b)=>a[0]-b[0]);for(const [,p,c,e,w] of queue)trace(p,c,e,w);queue=[]}
 function shade(hex,k){
  const n=parseInt(hex.slice(1),16);return 'rgb('+[16,8,0].map(t=>Math.min(255,Math.round(((n>>t)&255)*k))).join(',')+')'
 }
 function prism(poly,z,h,c,inset=1){
  const X=poly.reduce((s,p)=>s+p[0],0)/poly.length,Y=poly.reduce((s,p)=>s+p[1],0)/poly.length;
  const low=poly.map(([x,y])=>[x,y,z]),high=poly.map(([x,y])=>[X+(x-X)*inset,Y+(y-Y)*inset,z+h]);
  for(let j=0;j<low.length;j++){
   const k=(j+1)%low.length,dx=low[k][0]-low[j][0],dy=low[k][1]-low[j][1];
   if((dy*sin(yaw)+dx*cos(yaw))<0){
    face([low[j],low[k],high[k],high[j]],shade(c,.7+.13*dy/Math.hypot(dx,dy)),null);
   }
  }
  // Convex tops are drawn after their own sides.
  flush();trace(high.map(q=>project(q)),c,'#203b5055');
 }
 function box(x,y,z,l,w,h,c,inset){
  prism([[x-l/2,y-w/2],[x+l/2,y-w/2],[x+l/2,y+w/2],[x-l/2,y+w/2]],z,h,c,inset)
 }
 function cyl(x,y,z,r,h,c){
  prism(Array.from({length:16},(_,i)=>[x+r*cos(i*pi/8),y+r*sin(i*pi/8)]),z,h,c)
 }
 function floor(t){
  for(let j=-22;j<=22;j++){
   const ink=j%5===0?'#6cb5c329':'#86c7d411';
   for(let a=0;a<2;a++)trace([-22,22].map(i=>project(a?[i,j,0]:[j,i,0],true)),null,ink,.7);
  }
  for(let j=0;j<105;j++){
   const x=((j*17.341-t*.3)%16+16)%16-8,y=(j*7.219%14)-7;
   const ripple=u=>project([u,y+.06*sin(4*u+t),.05*sin(u+t+y)],true);
   trace([ripple(x),ripple(x+.16),ripple(x+.35)],null,'rgba(127,211,224,'+(.1+.08*sin(j+t))+')',1);
  }
  for(const s of [-1,1]){
   for(let j=0;j<4;j++){
    const p=[];
    for(let i=0;i<=55;i++){
     const x=3.9-i*.19;
     p.push(project([x,s*(.15+Math.min(1.45,(3.9-x)*.77)+.1*(3-x)+.085*j+.035*sin(i*2+t*4)),.03],true));
    }
    trace(p,null,['#6ddcdd6e','#65cbd34a','#9ef2fa33','#9ef2fa1f'][j],1.4);
   }
  }
  g.save();g.translate(W*.5,H*.56+scale*.24);g.rotate(-Math.atan2(sin(yaw)*sin(tilt),cos(yaw)));
  g.scale(scale*Math.hypot(cos(yaw),sin(yaw)*sin(tilt)),scale*sin(tilt));g.beginPath();g.ellipse(0,0,4.25,1.98,0,0,pi*2);g.fillStyle='#032131aa';g.fill();g.restore();
 }
 function boat(t){
  const hull=[[-3.5,-1.43],[1.8,-1.43],[2.84,-1.05],[4,0],[2.84,1.05],[1.8,1.43],[-3.5,1.43]];
  for(const s of [-1,1]){
   box(-3.59,s*.98,-.08,.77,.5,.47,'#253f50',.86);
   box(-3.72,s*.98,.39,.51,.42,.12,'#ff954c');
   for(let j=0;j<4;j++)box(-3.73+j*.08-.12,s*.98,.51,.034,.3,.015,'#314757');
  }
  prism(hull.map(([x,y])=>[x*.94,y*.89]),-.24,.63,'#223e50',1.09);
  prism(hull,.38,.1,'#19c5c7');prism(hull,.48,.28,'#dae7e7',1.015);
  prism(hull.map(([x,y])=>[x*1.015,y*1.015]),.76,.085,'#455e6a');
  prism(hull,.845,.045,'#cfdee0');
  const electronics=frame?.air, hot=electronics?.fan;
  const cm=frame?.water?.cm;
  // Open well, graduated gauge, plus the electronics compartment and warning light.
  function bilge(){
   box(-1.99,0,.89,2.51,2.19,.045,'#213949');
   const z=.94+(cm??0)*.031;
   if(cm!=null){
    box(-1.99,0,.94,2.32,2.01,z-.94,'#119dc7');
    for(let j=-3;j<=3;j++){
     const x=-2+j*.29;
     line([x,-.9,z+.01],[x+.08,.92,z+.01],'#81e9fc',1.4);
    }flush();
   }
   for(const s of [-1,1]){
    box(-1.99,s*1.07,.93,2.53,.08,.11,'#8da6b1');
    box(-1.99,s*1.29,.89,2.38,.07,.07,'#244155');
   }
   for(let j=0;j<4;j++)box(-3.34,-.76+.49*j,.9,.07,.29,.05,'#6d8795');
  }
  function cabin(){
   box(.42,0,.89,2.15,1.98,.32,'#acc1c8',.91);
   box(.42,0,1.21,1.95,1.82,.39,'#234956',.78);
   box(.42,0,1.6,1.65,1.56,.075,'#f7f8ee');
   for(const s of [-1,1]){
    box(.49,s*1.095,.89,1.86,.14,.10,hot?'#ff5848':'#ffab50');
    box(.45,s*1.31,.89,2,.08,.06,'#2f5163');
    for(let j=0;j<3;j++)box(.06+j*.32,s*.866,1.23,.027,.04,.31,'#91aab8');
   }
   box(.36,0,1.68,1.21,1.15,.075,hot?'#ff5848':'#ffa251');
   cyl(.36,0,1.76,.36,.025,'#293f4e');
   for(let j=0;j<5;j++){
    const a=2*pi*j/5+(hot?7*t:0);
    line([.36,0,1.8],[.36+.29*cos(a),.29*sin(a),1.8],'#9cb5b9',scale*.082)
   }flush();cyl(.36,0,1.8,.09,.04,'#e3edee');
   for(const s of [-1,1]){
    cyl(-.23,s*.64,1.67,.05,s===1?.77:1.14,'#29414e');
    cyl(-.23,s*.64,s===1?2.44:2.81,.07,.09,s===1?'#47efb5':'#ff8361')
   }
   cyl(-.18,0,1.74,.097,.62,'#607988');
   cyl(-.18,0,2.36,.25,.15,'#f3f8f7');
   cyl(-.18,0,2.51,.19,.075,'#315464');
  }
  function bow(){
   prism([[1.68,-1.07],[2.43,-.93],[3.58,0],[2.43,.93],[1.68,1.07]],.89,.075,'#f4f6ed');
   box(2.08,0,.97,.63,1.38,.065,'#29455b');
   for(let j=0;j<5;j++)box(2.08,-.54+j*.27,1.04,.54,.018,.01,'#8daeb8');
   cyl(2.94,0,.97,.13,.13,'#324956');cyl(2.94,0,1.1,.11,.06,'#6bffe2');
   for(const s of [-1,1]){
    for(const [x,y] of [[1.69,1.26],[2.73,.93],[3.61,.2]])line([x,s*y,.89],[x,s*y,1.12],'#afc6cb',1.7);
    line([1.69,s*1.26,1.12],[2.73,s*.93,1.12],'#f4faf8',1.8);
    line([2.73,s*.93,1.12],[3.61,s*.2,1.12],'#f4faf8',1.8)
   }flush()
  }
  for(const f of (sin(yaw)>0?[bow,cabin,bilge]:[bilge,cabin,bow]))f();
 }
 function draw(now){
  requestAnimationFrame(draw);
  if(now-stamp<32||document.hidden)return;
  stamp=now;W=canvas.clientWidth;H=canvas.clientHeight;
  if(!W||!H)return;
  const d=Math.min(devicePixelRatio||1,2);
  if(canvas.width!==Math.round(W*d)||canvas.height!==Math.round(H*d)){
   canvas.width=Math.round(W*d);canvas.height=Math.round(H*d)
  }
  g.setTransform(d,0,0,d,0,0);g.clearRect(0,0,W,H);
  const t=frame?.t||0, wave=caseName==='dalga'?1:.11;
  roll=wave*.15*sin(t*3);pitch=.05*wave*sin(t*2.1);heave=.1*wave*sin(t*2.7);
  scale=zoom*Math.min(W/10,H/(4.9+3.5*Math.abs(sin(yaw))*sin(tilt)));
  queue=[];floor(t);boat(t)
 }
 canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY,yaw,tilt];canvas.setPointerCapture(e.pointerId)};
 canvas.onpointermove=e=>{if(drag){yaw=drag[2]+(e.clientX-drag[0])/135;tilt=clamp(drag[3]+(e.clientY-drag[1])/165,.24,1.55)}};
 canvas.onlostpointercapture=()=>drag=null;
 canvas.onkeydown=e=>{
  if(!e.key.startsWith('Arrow'))return;
  e.preventDefault();yaw+=(e.key==='ArrowLeft'?-.15:e.key==='ArrowRight'?.15:0);
  tilt=clamp(tilt+(e.key==='ArrowUp'?.12:e.key==='ArrowDown'?-.12:0),.24,1.55)
 };
 document.getElementById('home').onclick=()=>{yaw=.55;tilt=.59};
 document.getElementById('top').onclick=()=>{yaw=0;tilt=pi/2};
 requestAnimationFrame(draw);
 return (r,c)=>{frame=r;caseName=c};
}
