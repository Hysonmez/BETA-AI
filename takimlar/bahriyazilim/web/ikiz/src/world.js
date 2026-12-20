import {vesselParams} from './hydro.js';
import * as T from 'three';
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js';
import {vessel} from './vessel.js';
import {ocean} from './sea.js';
export function world(host,onMode){
  const TAU=Math.PI*2;
  const render=new T.WebGLRenderer({antialias:true,alpha:true,powerPreference:'high-performance',preserveDrawingBuffer:true});
  host.prepend(render.domElement);
  const canvas=render.domElement;
  canvas.setAttribute('aria-label','Çift gövdeli İDA, deniz ve kıyı. Sürükleyerek bakış açısını değiştirin.');
  render.autoClear=false;render.localClippingEnabled=true;
  render.shadowMap.enabled=true;render.shadowMap.type=T.PCFSoftShadowMap;render.shadowMap.autoUpdate=false;
  const scene=new T.Scene(),cam=new T.PerspectiveCamera(33,1,.1,80);
  const pm=new T.PMREMGenerator(render),room=new RoomEnvironment();
  const env=pm.fromScene(room,.032);
  scene.environment=env.texture;scene.environmentIntensity=.61;pm.dispose();room.dispose();
  const boat=vessel(),reflectionRoot=new T.Group();
  reflectionRoot.add(boat);scene.add(reflectionRoot);
  const cut=new T.Plane(new T.Vector3(0,1,0),.013);
  const light=new T.DirectionalLight(0xfff0d5,2.18);light.position.set(4,7,-3.4);
  light.castShadow=true;light.shadow.mapSize.set(1536,1536);
  Object.assign(light.shadow.camera,{left:-4.7,right:4.7,top:4,bottom:-4,near:.3,far:25});
  light.shadow.bias=-.00038;light.shadow.normalBias=.014;
  const rim=new T.DirectionalLight(0xb7eafa,1.17);rim.position.set(-4,4,6);
  scene.add(light,rim,new T.HemisphereLight(0xf1faff,0x8fbed2,1.12));
  const {quad,u,patch,wavesAt}=ocean();scene.add(quad,patch);
  let lastSea=null;
  const mir=new T.WebGLRenderTarget(512,320,{depthBuffer:true});
  u.mirror.value=mir.texture;
  const V=(...v)=>new T.Vector3(...v);
  let w,h,ratio,dist=11,distTarget=11,elev=.196,elevTarget=elev,az=.672,azTarget=az,zoom=1,mode='free',touch=false,lastReflect=-1,quality=1;
  let ready=false,orbit=false;
  const look=V(0,.96,0);
  const presets={free:[.672,.196,1],top:[.0001,1.535,1.06],side:[.0001,.095,1.01],bow:[1.22,.31,1.12]};
  const resize=()=>{
    w=host.clientWidth;h=host.clientHeight;if(!w||!h)return;
    ratio=Math.min(1.85,devicePixelRatio,Math.sqrt(2073600/(w*h)))*quality;
    render.setPixelRatio(ratio);render.setSize(w,h,false);
    cam.aspect=w/h;cam.updateProjectionMatrix();
    mir.setSize(Math.round(w*ratio*.64),Math.round(h*ratio*.64));
    u.aspect.value=w/h;u.tanF.value=Math.tan(cam.fov*Math.PI/360);
    lastReflect=-1;
  }
  function setView(v){
    mode=v;orbit=false;const [a,e,z]=presets[v];azTarget=a+TAU*Math.round((az-a)/TAU);elevTarget=e;zoom=z;
    onMode(mode);
  }
  function scale(f){zoom=T.MathUtils.clamp(zoom*f,.58,1.65);}
  resize();const ro=new ResizeObserver(resize);ro.observe(host);
  const pts=new Map();
  const sep=()=>{let [a,b]=pts.values();return Math.hypot(a.x-b.x,a.y-b.y)};
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);pts.set(e.pointerId,{x:e.clientX,y:e.clientY});touch=true};
  canvas.onpointermove=e=>{
    if(!pts.has(e.pointerId))return;
    let prev=pts.get(e.pointerId),old=pts.size>1?sep():0;
    pts.set(e.pointerId,{x:e.clientX,y:e.clientY});
    if(pts.size>1){scale(sep()/Math.max(1,old));return}
    azTarget-=(e.clientX-prev.x)*.006;
    elevTarget=T.MathUtils.clamp(elevTarget+(e.clientY-prev.y)*.005,.042,1.551);
    mode='free';orbit=false;onMode(mode);
  };
  canvas.onpointercancel=canvas.onlostpointercapture=canvas.onpointerup=e=>{pts.delete(e.pointerId);touch=pts.size>0};
  canvas.ondblclick=()=>setView('free');
  canvas.onwheel=e=>{e.preventDefault();scale(Math.exp(-e.deltaY*.0011))};
  function draw(elapsed,dt,rot,boost,freeze,sea=null,heave=0){
    if(!w||!h)return;
    if(orbit)azTarget-=.105*dt;
    const f=freeze?1:1-Math.exp(-(touch?23:9)*dt);
    elev+=(elevTarget-elev)*f;az+=(azTarget-az)*f;
    distTarget=Math.max(9.6,15.85/(w/h))*1.04/zoom;
    if(!ready){dist=distTarget;ready=true;}
    dist+=(distTarget-dist)*f;
    const yaw=rot[2],pitch=rot[1]*boost,roll=rot[0]*boost;
    // In the scene axes X is forward, Z is starboard. Pitch rotates about Z.
    boat.rotation.set(roll,-yaw,pitch,'YZX');
    boat.position.y=sea?heave-vesselParams.xc*Math.sin(pitch):0;
    if(lastSea!==sea){lastReflect=-1;lastSea=sea}
    wavesAt(sea,elapsed);
    const bearing=az-yaw*.83;
    look.y=.99-.44*Math.min(1,elev*elev);
    cam.position.set(Math.sin(bearing)*Math.cos(elev)*dist,look.y+dist*Math.sin(elev),Math.cos(bearing)*Math.cos(elev)*dist);
    cam.lookAt(look);cam.updateMatrixWorld();
    u.eye.value.copy(cam.position);u.clock.value=elapsed;u.viewBasis.value.setFromMatrix4(cam.matrixWorld);
    u.heading.value=-yaw;
    if(lastReflect<0||Math.abs(lastReflect-elapsed)>.048||touch||freeze||Math.abs(az-azTarget)>.001||Math.abs(dist-distTarget)>.001||Math.abs(elev-elevTarget)>.001){
      lastReflect=elapsed;quad.visible=false;patch.visible=false;
      reflectionRoot.position.y=2*heave;
      reflectionRoot.scale.y=-1;
      render.clippingPlanes=[];render.setClearColor(0x000000,0);render.setRenderTarget(mir);render.clear();
      render.render(scene,cam);
      reflectionRoot.position.y=0;reflectionRoot.scale.y=1;quad.visible=true;patch.visible=!!sea;render.setRenderTarget(null);
    }
    // Clip only the hull. The full-screen sea writes no depth.
    render.clippingPlanes=sea?[]:[cut];render.setClearColor(0x173b50,1);
    render.clear();render.shadowMap.needsUpdate=true;
    render.render(scene,cam);
    const project=(x,y,z)=>{const v=boat.localToWorld(V(x,y,z)).project(cam);return [(1+v.x)*w*.5,(1-v.y)*h*.5]};
    return {direction:az+yaw*.17,project,mode};
  }
  function orbitCam(){
    orbit=!orbit;
    if(orbit){mode='free';elevTarget=.245;onMode('orbit')}
    else onMode('free');
  }
  const awake=()=>orbit||touch||lastReflect<0||Math.abs(az-azTarget)>.0001||Math.abs(dist-distTarget)>.0001||Math.abs(elev-elevTarget)>.0001||Math.abs(Math.max(9.6,15.85/(w/h))*1.04/zoom-distTarget)>.001;
  return {draw,setView,scale,resize,orbitCam,awake,canvas,quality:q=>{quality=q;resize()}};
}
