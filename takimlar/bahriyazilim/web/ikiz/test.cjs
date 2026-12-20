const fs=require('node:fs'),assert=require('node:assert/strict'),os=require('node:os'),path=require('node:path');
const temp=fs.mkdtempSync(path.join(os.tmpdir(),'stabil-test-'));
const outfile=path.join(temp,'track.cjs');
require('esbuild').buildSync({entryPoints:['src/track.js'],bundle:true,platform:'node',format:'cjs',outfile});
const {Track,comparison,stats,D,liveRow}=require(outfile);
fs.unlinkSync(outfile);fs.rmdirSync(temp);
const data=require('./src/tracks.json');
assert.deepEqual(data.map(t=>t.key),['d12','d13','d1','board']);
const totals=[0,0,0];
for(const [n,item] of data.entries()){
  const a=new Track(item);
  assert.equal(a.selections.length,[56,126,18,60][n]);
  assert.equal(a.dvl.length,[56,126,0,0][n]);
  assert(a.att.flat().every(Number.isFinite));
  assert(a.att.every(r=>Math.abs(r[0]/D)<45&&Math.abs(r[1]/D)<45));
  for(const j of a.selections){
    const [type,slot,mu,upper,forecast]=a.rows[j][5];
    assert.equal(type,upper>1.5?'n':'y');
    assert.ok(mu>=0&&upper>=mu&&forecast.length===10-slot);
    assert.equal(a.at(a.rows[j+2][0]-.0001).measured,null);
    assert.equal(a.at(a.rows[j+2][0]).measured,a.rows[j+2][4]);
    assert.equal(comparison(a,j,j+1),null);
    assert.deepEqual(comparison(a,j,j+2),{first:a.rows[j-slot+2][4],chosen:a.rows[j+2][4]});
  }
  for(const [k,p] of a.dvl.entries()){
    assert.equal(a.packet(p[0]-.0001),a.dvl[k-1]||null);
    assert.equal(a.packet(p[0]),p);
    assert(p[2]>=0&&p[2]<p[3].length&&p[4].every(x=>x>=0)&&p[3].every(x=>x>=0&&x<=.9001));
  }
  const count=stats(a,a.rows.length-1);
  assert.equal(count.reduce((x,y)=>x+y),a.selections.length);
  count.forEach((num,i)=>totals[i]+=num);
  console.log(a.name,a.rows.length,'satır',count,'en büyük eğimler',...[0,1].map(k=>Math.max(...a.att.map(x=>Math.abs(x[k]/D))).toFixed(2)));
}
assert.deepEqual(totals,[90,107,63]);
const m={source:'ICM-20948',seq:1,g:[0,0,0],rms:0,t:0,event:{state:'idle'}};
assert.throws(()=>liveRow({...m,source:'preview'}));
assert.throws(()=>liveRow({...m,event:{state:'selected',slot:1,decision:'oner',upper:.9,estimate:.2,forecast:[.2]}}));
const live=new Track({key:'live',rows:[],dvl:[]});
live.append(liveRow(m));
assert.throws(()=>live.append(liveRow(m)));
assert.throws(()=>live.append(liveRow({...m,t:.1,g:[0,NaN,0]})));
assert.equal(live.rows.length,1);
console.log('OK · 260 karar · 182 Doppler penceresi');

const work=fs.mkdtempSync(path.join(os.tmpdir(),'hydro-test-')),script=path.join(work,'hydro.cjs');
require('esbuild').buildSync({entryPoints:['src/hydro.js'],bundle:true,platform:'node',format:'cjs',outfile:script});
const {simulate,waves,defaults,vesselParams,waterAt}=require(script);
fs.unlinkSync(script);fs.rmdirSync(work);
const maxAbs=(a,k)=>Math.max(...a.poses.map(q=>Math.abs(q[k])));
assert.equal(vesselParams.stations,24);
assert(vesselParams.stiffness.every(v=>v>0));
const flat={...defaults,height:0};
const calm=simulate(flat);
assert(calm.poses.every(q=>q.every(v=>v===0)));
assert(calm.rows.every(r=>r[4]===0));
const free=simulate(flat,20,100,[.09,.06,.05]);
assert(free.poses.at(-1).every(v=>Math.abs(v)<1e-6));
const head=simulate({...defaults,bearing:0}),beam=simulate({...defaults,bearing:90});
assert(maxAbs(head,1)<1e-9&&maxAbs(head,2)>.01);
assert(maxAbs(beam,2)<1e-9&&maxAbs(beam,1)>.01);
const cross=simulate(),opposite=simulate({...defaults,bearing:-defaults.bearing});
assert.deepEqual(cross.poses,simulate().poses);
for(const [j,q] of cross.poses.entries()){
  for(let k=0;k<3;k++)assert(Math.abs(q[k]-(k===1?-1:1)*opposite.poses[j][k])<1e-9);
  assert.equal(cross.at(j/10).e,null);
  assert.equal(cross.at(j/10).heave,q[0]);
}
assert.equal(cross.choices.length+cross.dvl.length,0);
assert(cross.rows.every(r=>r[5]===null));
for(const sea of [head,cross,beam]){
  const rms=Math.sqrt(sea.rows.slice(1).reduce((s,r)=>s+r[4]**2,0)/900);
  console.log('Direction',sea.params.bearing,'RMS',rms.toFixed(3),'peaks cm / deg / deg',...[0,1,2].map(k=>(maxAbs(sea,k)*(k?180/Math.PI:100)).toFixed(3)));
}
for(const bad of [{height:1},{height:NaN},{period:0},{bearing:-185}])assert.throws(()=>simulate({...defaults,...bad}));
let cases=0,worst=0;
for(const bearing of [-180,-120,-90,-55,0,35,55,90,130,180])for(const height of [.1,.42,.60])for(const period of [2.6,3.4,6]){
  const config={height,period,bearing},a=simulate(config,90,100);
  assert.equal(a.rows.length,901);
  assert(a.rows.every(r=>r.slice(0,5).every(Number.isFinite)));
  for(let t=0;t<90;t+=.25)assert(Math.abs(waterAt(a.sea,-2.31,1.11,t))<=height/2+1e-8);
  if(height===.6){
    const b=simulate(config,90,200);
    for(const [i,q] of b.poses.entries())for(let j=0;j<3;j++)worst=Math.max(worst,Math.abs(q[j]-a.poses[i][j]));
  }
  cases++;
}
console.log('hydro',cases,'cases · max |100 Hz - 200 Hz| m or rad',worst);
assert(worst<.001);
