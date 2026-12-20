// SI. X forward, Y up, Z starboard. The centre of flotation is the motion origin.
// This module has no access to recordings, trained models, O1 or the scoring path.
const g=9.81,rho=1025,rad=Math.PI/180;
const stations=[[-2.91,.4],[-2.65,.46],[-1,.475],[1.30,.475],[2,.396],[2.63,.232],[3.14,.044]];
const sum=(a,f)=>a.reduce((s,p)=>s+f(p),0);
const cells=[];
for(let j=1;j<stations.length;j++){
  const [x0,w0]=stations[j-1],[x1,w1]=stations[j];
  for(const f of [.25,.75])for(const z of [-1.11,1.11]){
    const area=(x1-x0)*.5*2*.83*(w0+f*(w1-w0));
    cells.push({x:x0+f*(x1-x0),z,area});
  }
}
const waterplane=sum(cells,p=>p.area),xc=sum(cells,p=>p.x*p.area)/waterplane;
const mass=rho*waterplane*.55*.78;
const inertia=[1.45*mass,1.24*mass*1.22**2,1.32*mass*1.76**2];
const bg=.58,correct=mass*g*bg;
const stiffness=[rho*g*waterplane,...[p=>p.z,p=>p.x-xc].map(f=>rho*g*sum(cells,p=>p.area*f(p)**2)-correct)];
const damping=stiffness.map((k,i)=>2*[.32,.23,.28][i]*Math.sqrt(k*inertia[i]));
export const vesselParams={xc,mass,waterplane,inertia,stiffness,damping,stations:cells.length};
export const defaults={height:.42,period:3.4,bearing:55};
// Deterministic, co-directional train with two sidebands. H is the upper
// crest-to-trough envelope, not significant wave height.
export function waves({height:H,period:T,bearing:beta}){
  if(![H,T,beta].every(Number.isFinite)||H<0||H>.60||T<2.6||T>6||Math.abs(beta)>180)throw RangeError('Dalga girdisi aralık dışında');
  return [[1,.72,.4],[.79,.18,1.8],[1.21,.1,-.82]].map(([r,w,phase])=>{
    const omega=2*Math.PI*r/T,k=omega**2/g;
    return {kx:-k*Math.cos(beta*rad),kz:-k*Math.sin(beta*rad),a:H*.5*w,phase,omega};
  });
}
export function waterAt(sea,x,z,t){
  return sum(sea,w=>w.a*Math.cos(w.kx*x+w.kz*z+w.phase-w.omega*t));
}
export function simulate(params=defaults,duration=90,hz=100,initial=null){
  if(!Number.isInteger(hz)||hz<50||hz%10||!Number.isFinite(duration)||duration<=0||duration>180)throw RangeError('Zaman ayarı');
  const sea=waves(params),dt=1/hz,steps=hz/10;
  const points=cells.map(p=>({...p,x:p.x-xc,ph:sea.map(w=>p.x*w.kx+p.z*w.kz+w.phase)}));
  const q=[...(initial??[0,0,0]),0,0,0],mid=[0,0,0,0,0,0],deriv=mid.slice();
  function rates(s,t){
    const [h,roll,pitch,v,pitchX,pitchZ]=s;
    let f=-damping[0]*v,mx=correct*roll-damping[1]*pitchX,mz=correct*pitch-damping[2]*pitchZ;
    for(let j=0;j<points.length;j++){
      const {x,z,area,ph}=points[j];
      let eta=0,waterSpeed=0;
      for(let l=0;l<sea.length;l++){
        const w=sea[l],angle=ph[l]-t*w.omega;
        eta+=w.a*Math.cos(angle);
        waterSpeed+=w.a*w.omega*Math.sin(angle);
      }
      const depth=Math.max(-.55,Math.min(.65,eta-h+z*roll-x*pitch));
      const dv=waterSpeed-(v-z*pitchX+x*pitchZ);
      // Hydrostatic perturbation around trimmed equilibrium and relative drag.
      const force=rho*area*(g*depth+.5*.95*dv*Math.abs(dv));
      f+=force;mx-=z*force;mz+=x*force;
    }
    deriv[0]=v;deriv[1]=pitchX;deriv[2]=pitchZ;
    deriv[3]=f/inertia[0];deriv[4]=mx/inertia[1];deriv[5]=mz/inertia[2];
  }
  // Explicit midpoint. Fixed physical time step independent of display FPS.
  const rows=[],poses=[],n=Math.round(duration*10);
  let max=1;
  // Use a 12 s pre-roll unless an explicit initial condition is tested.
  const first=initial?0:-120;
  for(let i=first;i<=n;i++){
    let power=0;
    if(i>first)for(let k=0;k<steps;k++){
      const t=((i-1)*steps+k)*dt;
      rates(q,t);
      for(let j=0;j<6;j++)mid[j]=q[j]+deriv[j]*dt*.5;
      rates(mid,t+.5*dt);
      for(let j=0;j<6;j++)q[j]+=deriv[j]*dt;
      power+=mid[4]**2+mid[5]**2;
    }
    if(i<0)continue;
    const rms=Math.sqrt(power/steps)/rad;
    max=Math.max(max,rms);
    rows.push([i/10,q[4]/rad,q[5]/rad,0,rms,null]);
    poses.push([q[0],q[1],q[2]]);
  }
  return {sim:true,live:false,key:'sim',name:'Dalga deneyi',params:{...params},sea,poses,rows,len:n/10,max,choices:[],dvl:[],
    at(t){
      const u=Math.max(0,Math.min(t*10,n)),i=Math.floor(u),next=Math.min(i+1,n);
      const [h,roll,pitch]=poses[i].map((v,k)=>v+(u-i)*(poses[next][k]-v));
      return {r:rows[i],i,j:-1,e:null,rot:[roll,pitch,0],heave:h};
    }
  };
}
