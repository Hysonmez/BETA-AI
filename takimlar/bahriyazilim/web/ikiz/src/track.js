import {Vector3,Quaternion,Euler} from 'three'
export const D=Math.PI/180;
export class Track{
  constructor(item){
    Object.assign(this,item);
    this.live=this.key==='live';this.rows=[];this.att=[];this.choices=[];this.selections=[];this.last=[];this.max=3;
    this.down=new Vector3(0,-1,0);this.level=new Quaternion();this.neutral=new Quaternion();
    this.q=new Quaternion();this.axis=new Vector3();this.inc=new Quaternion();this.angles=new Euler(0,0,0,'YZX');
    for(const row of item.rows)this.append(row);
  }
  append(r) {
    const n=this.rows.length,prev=this.rows[n-1],dt=prev?r[0]-prev[0]:0;
    if(!r.slice(0,5).every(Number.isFinite)||r[4]<0||n&&dt<=0)throw Error('Geçersiz zaman veya sensör değeri');
    const e=r[5],gap=e?.[0]==='x'||dt>.16;
    if(gap)this.q.identity();
    if(!gap&&n){
      const v=this.axis.set(r[1],-r[3],r[2]),rad=v.length()*D*dt;
      if(rad>1e-12)this.q.multiply(this.inc.setFromAxisAngle(v.normalize(),rad)).normalize()
    }
    if(r[6]){
      // Accelerometer correction in world space, limited to near-gravity readings.
      const acc=r[6],gravity=this.axis.set(acc[0],-acc[2],acc[1]),force=gravity.length();
      if(force>8.7&&force<10.9){
        gravity.normalize().applyQuaternion(this.q);
        this.level.setFromUnitVectors(gravity,this.down);
        if(n&&!gap)this.level.slerp(this.neutral,Math.exp(-dt/1.8));
        this.q.premultiply(this.level).normalize()
      }
    }else if(n&&!gap){
      // No accelerometer in the O1 telemetry. A washout filter prevents drift at rest.
      this.q.slerp(this.neutral,1-Math.exp(-dt/5));
    }
    const a=this.angles.setFromQuaternion(this.q,'YZX');
    let yaw=-a.y;
    if(n&&!gap)yaw+=Math.round((this.att[n-1][2]-yaw)/(2*Math.PI))*Math.PI*2;
    this.att.push([a.x,a.z,yaw]);
    this.last.push(e?n:n?this.last[n-1]:-1);
    if(e?.[0]==='y'||e?.[0]==='n'){
      this.selections.push(n);this.choices.push([r[0],e[0]]);
    }
    this.max=Math.max(this.max,r[4]);this.rows.push(r);
    this.len=r[0];
  }
  find(t){
    let lo=0,hi=this.rows.length;
    while(lo<hi){const mid=(lo+hi)>>1;if(this.rows[mid][0]<=t+1e-7)lo=mid+1;else hi=mid}
    return Math.max(0,lo-1);
  }
  at(t){
    const i=this.find(t),r=this.rows[i],j=this.last[i];
    const next=this.rows[i+1],k=next?Math.max(0,Math.min(1,(t-r[0])/(next[0]-r[0]))):0;
    const a=this.att[i],b=this.att[i+1]||a;
    const rot=a.map((x,idx)=>x+(b[idx]-x)*k);
    const e=j<0?null:this.rows[j][5];
    const measured=e&&['y','n'].includes(e[0])&&i>=j+2?this.rows[j+2][4]:null;
    return {i,r,j,e,rot,measured};
  }
  packet(t){
    for(let j=this.dvl.length-1;j>=0;j--)if(t>=this.dvl[j][0])return this.dvl[j];
    return null;
  }
}
export function liveRow(m){
  if(m.source!=='ICM-20948'||!Array.isArray(m.g)||m.g.length!==3||!Number.isInteger(m.seq)||m.seq<1)throw Error('Kaynak geçersiz');
  let x=m.event,decision=null;
  if(x.fallback||x.state==='reset')decision=['x'];
  else if(x.state==='selected'||x.state==='wait'){
    if(!['oner','temkinli','bekle'].includes(x.decision)||![x.slot,x.estimate,x.upper].every(Number.isFinite)||!Number.isInteger(x.slot)||x.slot<0||x.slot>9||!Array.isArray(x.forecast)||x.forecast.length!==10-x.slot||!x.forecast.every(v=>Number.isFinite(v)&&v>=0))throw Error('Karar verisi geçersiz');
    decision=[x.state==='wait'?'w':x.decision==='oner'?'y':'n',x.slot,x.estimate,x.upper,x.forecast,x.cause];
  }else if(x.state!=='idle')throw Error('Beklenmeyen durum');
  return [m.t,...m.g,m.rms,decision];
}

// Compare only events whose first and selected targets have already finished.
// A live subscription can begin in the middle of a request. Skip that incomplete pair.
export function comparison(track,index,limit){
  const row=track.rows[index],e=row?.[5];
  if(!['y','n'].includes(e?.[0])||index+2>limit||!track.rows[index+2])return null;
  const start=index-e[1];
  if(track.rows[start]?.[5]?.[1]!==0)return null;
  return {first:track.rows[start+2][4],chosen:track.rows[index+2][4]};
}
export function stats(track,limit){
  const count=[0,0,0];
  for(const index of track.selections){
    if(index+2>limit)break;
    const pair=comparison(track,index,limit);
    if(pair)count[1+Math.sign(pair.chosen-pair.first)]++;
  }
  return count;
}
