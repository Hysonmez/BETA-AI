import * as T from 'three';
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js';
import {mergeGeometries} from 'three/addons/utils/BufferGeometryUtils.js';

// X forward, Y up and Z starboard. Local dimensions are design units, not survey data.
export function vessel() {
  const root=new T.Group(),batches=new Map(),V=(...v)=>new T.Vector3(...v);
  const mat=(color,metalness=.12,roughness=.44,other={})=>new T.MeshStandardMaterial({color,metalness,roughness,...other});
  const ice=mat(0xf2f4ee,.20,.29),pearl=mat(0xd6e2e4,.32),carbon=mat(0x182832,.36),
    rub=mat(0x101a20,.1,.78),black=mat(0x080f15,.2,.34),slate=mat(0x32404b,.38,.37),
    orange=mat(0xff5410,.08,.34),gold=mat(0xf68d12),steel=mat(0xabc0c9,.85,.23),navy=mat(0x122a43),
    glass=mat(0x0a263a,.65,.11),pv=mat(0x0b203e,.55,.23),grid=mat(0x607584,.64),
    led=(c)=>mat(c,0,.2,{emissive:c,emissiveIntensity:1.18}),
    red=led(0xff3216),green=led(0x15ffaa),white=led(0xfff9db);
  function add(geo,m,x=0,y=0,z=0,rot=null){
    const mesh=new T.Mesh(geo,m);mesh.position.set(x,y,z);
    if(rot instanceof T.Quaternion)mesh.quaternion.copy(rot);
    else if(rot)mesh.rotation.set(...rot);
    mesh.updateMatrix();
    const g=geo.index?geo.toNonIndexed():geo;
    g.applyMatrix4(mesh.matrix);
    if(!g.attributes.uv)g.setAttribute('uv',new T.BufferAttribute(new Float32Array(g.attributes.position.count*2),2));
    if(!batches.has(m))batches.set(m,[]);
    batches.get(m).push(g);
  }
  function box(m,x,y,z,a,b,c,r=0,rot=null){
    add(r>0?new RoundedBoxGeometry(a,b,c,2,r):new T.BoxGeometry(a,b,c),m,x,y,z,rot);
  }
  const cyl=(m,x,y,z,r,h,top=r,rot=null,n=24)=>add(new T.CylinderGeometry(top,r,h,n),m,x,y,z,rot);
  function rod(m,a,b,r=.018){
    const v=V(...a),w=V(...b),diff=w.clone().sub(v),q=new T.Quaternion().setFromUnitVectors(V(0,1,0),diff.clone().normalize());
    add(new T.CylinderGeometry(r,r,diff.length(),10),m,...v.lerp(w,.5).toArray(),q);
  }
  function pline(m,pts,r=.016){ for(let i=1;i<pts.length;i++)rod(m,pts[i-1],pts[i],r); }
  function pattern(draw,w=1024,h=128){
    const cn=document.createElement('canvas');cn.width=w;cn.height=h;draw(cn.getContext('2d'),w,h);
    const t=new T.CanvasTexture(cn);t.colorSpace=T.SRGBColorSpace;t.anisotropy=8;
    return mat(0xffffff,.05,.54,{map:t,transparent:false,alphaTest:.36,side:T.DoubleSide});
  }
  function decal(m,x,y,z,w,h,rot){add(new T.PlaneGeometry(w,h),m,x,y,z,rot)}
  const logo=pattern((c,w,h)=>{
    c.fillStyle='#102435';c.font='italic 900 112px Helvetica,Arial';c.textBaseline='middle';c.fillText('BAHRİROTA',163,67);
    c.fillStyle='#fb5316';c.beginPath();c.moveTo(0,108);c.lineTo(137,8);c.lineTo(113,105);c.lineTo(90,61);c.closePath();c.fill();
    c.fillStyle='#102435';c.beginPath();c.moveTo(43,110);c.lineTo(90,77);c.lineTo(100,110);c.fill()
  });
  const tag=pattern(c=>{c.font='900 95px Helvetica,Arial';c.fillStyle='white';c.fillText('STABIL   /   01',12,103)},740,128);
  const pvMat=pattern((c,w,h)=>{
    c.fillStyle='#132740';c.fillRect(0,0,w,h);
    for(let i=0;i<12;i++)for(let j=0;j<6;j++){let x=86*i,y=j*86;c.fillStyle='#254663';c.fillRect(x+1,y+1,82,82);c.fillStyle='#0d213c';c.fillRect(x+3,y+3,78,78);c.fillStyle='#5a7997';c.fillRect(x+42,y+4,1,78);c.fillRect(x+4,y+38,78,1)}
  },1032,516)
  // Successive watertight trapezoid sections for the two wave-piercing bows.
  function loft(m,z,stations){
    const pts=[],tri=(a,b,c)=>pts.push(...a,...b,...c);
    const rings=stations.map(([x,b,y,wb,wt,dx=0])=>[[x,b,z-wb],[x,b,z+wb],[x+dx,y,z+wt],[x+dx,y,z-wt]]);
    for(let i=1;i<rings.length;i++)for(let k=0;k<4;k++){
      const a=rings[i-1],b=rings[i],j=(k+1)%4;
      tri(a[k],b[k],b[j]);tri(a[k],b[j],a[j]);
    }
    const a=rings[0],b=rings.at(-1);
    tri(a[0],a[1],a[2]);tri(a[0],a[2],a[3]);tri(b[0],b[2],b[1]);tri(b[0],b[3],b[2]);
    const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(pts,3));g.computeVertexNormals();
    add(g,m);
  }
  for(const s of [-1,1]){
    const z=s*1.11;
    const stations=[[-2.91,.4,.68],[-2.65,.46,.69],[-1,.475,.70],[1.30,.475,.71],[2.00,.396,.75],[2.63,.232,.82],[3.14,.044,.91]];
    const hull=(m,low,high,lo,hi,x0=0,x1=0)=>loft(m,z,stations.map(([x,w,h],i)=>{
      const d=i===0?-.35:i>3?1:0;
      return [x+x0*d,low(h),high(h),w*lo,w*hi,(x1-x0)*d];
    }));
    hull(carbon,h=>-.55,h=>.075,.47,.88,-.32,-.09);
    hull(orange,h=>.075,h=>.155,.881,.922,-.09,-.062);
    hull(ice,h=>.155,h=>h-.123,.922,.994,-.062,0);
    hull(rub,h=>h-.124,h=>h-.026,1.04,1.043,0,.012);
    hull(orange,h=>h-.025,h=>h,1.007,.997,.012,.012);
    hull(pearl,h=>h,h=>h+.042,.99,.92,.012,.00);
    const outer=z+.466*s;
    decal(logo,.17,.373,outer+s*.005,1.92,.246,[-.073*s,s===1?0:Math.PI,0]);
    for(let k=0;k<3;k++)box(orange,-1.65-k*.18,.367,outer+.004*s,.101,.418,.024,.002,[-s*.079,0,-.29]);
    for(let k=0;k<3;k++)box(carbon,1.23+.073*k,.38,outer-.006*s,.029,.132,.023,.001,[0,0,-.32]);
    for(let i=0;i<8;i++)cyl(steel,-2.58+i*.54,.644,z+.491*s,.013,.016,.013,[Math.PI/2,0,0],8);
    box(rub,-2.1,.737,z,1.12,.048,.67,.024);
    for(let i=0;i<11;i++)box(slate,-2.59+i*.097,.767,z,.064,.013,.58);
    box(carbon,1.66,.797,z,.79,.085,.52,.039,[0,0,.057]);
    box(orange,1.66,.843,z,.72,.036,.455,.017,[0,0,.057]);
    box(steel,1.45,.86,z,.08,.026,.128,.008,[0,0,.06]);
    for(let i=0;i<3;i++)box(black,1.72+i*.06,.87+i*.004,z,.022,.018,.25,.002);
    for(const x of [-2.69,2.39]){
      let h=x<0?.77:.875;
      for(let k of [-1,1])cyl(steel,x+k*.068,h+.042,z,.024,.09);
      box(steel,x,h+.084,z,.29,.046,.072,.019);
    }
    // Low gunwale rails and twin sealed propulsion pods.
    let line=[[-2.53,.99,z+.32*s],[-1.84,1.01,z+.32*s],[.05,1.02,z+.32*s],[1.51,1.03,z+.31*s],[2.06,1.03,z+.21*s]];
    pline(steel,line,.016);
    for(const [x,h,a] of line){rod(steel,[x,h,a],[x,h-.292,a],.017);cyl(carbon,x,h-.26,a,.041,.045)}
    box(carbon,-2.98,.307,z,.22,.52,.36,.045);
    cyl(slate,-3.12,.14,z,.178,.52,.18);
    cyl(black,-3.12,.46,z,.191,.154);
    cyl(orange,-3.12,.543,z,.175,.026);
    cyl(black,-3.04,-.249,z,.221,.5,.215,[0,0,Math.PI/2]);
    box(slate,-.42,.781,z,.86,.082,.63,.028);
    for(let i=0;i<5;i++)box(black,-.66+i*.115,.826,z,.06,.01,.38);
    box(carbon,.4,.814,z,.28,.095,.85,.017);
    for(let k of [-1,1])cyl(steel,.4+k*.085,.87,z+.32*s,.018,.024);
  }
  // Bridge, non-slip walking surface, hatches and sealed instrument compartment.
  for(let x of [-1.82,-.15,1.17])box(slate,x,.577,0,.335,.242,2.48,.035);
  loft(pearl,0,[[-2.29,.57,.83,.79,.94],[-2.02,.57,.83,.86,1.08],[1.22,.61,.83,.86,1.07],[1.69,.678,.83,.63,.849]]);
  box(slate,-.36,.84,0,3.67,.053,1.68,.024);
  for(let x of [-1.63,1.02]){
    box(steel,x,.896,0,.92,.084,1.405,.028);
    box(pv,x,.946,0,.874,.04,1.348,.01);
    decal(pvMat,x,.97,0,.85,1.33,[-Math.PI/2,0,0]);
  }
  loft(ice,0,[[-1.25,.85,1.24,.83,.682,.12],[.7,.85,1.24,.838,.682,-.17],[.944,.85,1.24,.627,.5,-.24]]);
  loft(carbon,0,[[-1.14,1.24,1.289,.685,.68],[.54,1.24,1.289,.685,.68],[.7,1.24,1.289,.5,.48]]);
  loft(glass,0,[[-1.10,1.289,1.539,.656,.56,.17],[.50,1.289,1.539,.656,.56,-.18],[.703,1.289,1.539,.465,.406,-.183]]);
  for(let s of [-1,1]){
    for(let x of [-1.09,-.47,.49])rod(ice,[x,1.272,.66*s],[x*.78,1.562,.571*s],.035);
    rod(carbon,[.683,1.274,.48*s],[.511,1.538,.412*s],.021);
    box(slate,-.343,1.047,.763*s,1.38,.229,.029,.012,[-.38*s,0,0]);
    decal(tag,-.325,1.05,.784*s,1.00,.172,[-.38*s,s===1?0:Math.PI,0]);
  }
  rod(carbon,[.718,1.273,0],[.524,1.553,0],.024);
  box(black,-.216,1.555,0,1.62,.066,1.247,.033);
  box(orange,-.22,1.615,0,1.641,.104,1.27,.05);
  box(ice,-.2,1.67,0,1.42,.042,1.108,.02);
  for(let s of [-1,1]){
    cyl(black,.344,1.701,s*.485,.073,.077);
    cyl(s===1?green:red,.344,1.763,s*.485,.059,.08,.05);
    cyl(carbon,.344,1.805,s*.485,.06,.016);
    for(let q of [-1,1]){
      const x=q>0?-.23:-.86;
      rod(carbon,[x,1.681,.45*s],[-.56,2.38,.276*s],.045);
      rod(steel,[x,1.707,.45*s],[-.56,2.38,-.276*s],.015);
      cyl(steel,x,1.714,.45*s,.073,.053);
    }
    box(slate,-.55,2.374,.277*s,.273,.085,.122,.018);
    rod(black,[-.57,2.367,.24*s],[-.57,2.37,.785*s],.036);
    cyl(steel,-.57,2.465,.737*s,.026,.175);
    cyl(ice,-.57,2.571,.737*s,.097,.066,.092);
    cyl(black,-.886,1.755,.45*s,.034,.124);
    rod(carbon,[-.886,1.764,.45*s],[-1.079,2.876,.488*s],.012);
  }
  box(carbon,-.55,2.375,0,.45,.089,.735,.025);
  cyl(black,-.55,2.465,0,.23,.108);
  cyl(ice,-.55,2.59,0,.255,.161,.234);
  cyl(orange,-.55,2.585,0,.26,.04);
  cyl(pearl,-.55,2.694,0,.232,.06,.18);
  cyl(slate,-.55,2.779,0,.029,.145);
  cyl(white,-.55,2.884,0,.048,.107,.042);
  cyl(black,.178,1.714,0,.174,.054);
  cyl(slate,.178,1.79,0,.14,.101);
  cyl(glass,.178,1.9,0,.139,.137);
  cyl(ice,.178,1.993,0,.145,.066,.127);
  for(let z of [-.41,.41]){
    rod(carbon,[-1.13,.91,z],[-1.55,1.135,z],.029);
    rod(carbon,[-1.55,1.135,z],[-1.891,.892,z],.029);
  }
  for(const [m,parts] of batches){
    const mesh=new T.Mesh(mergeGeometries(parts,false),m);
    mesh.castShadow=mesh.receiveShadow=true;
    root.add(mesh);
    parts.forEach(p=>p.dispose());
  }
  return root;
}
