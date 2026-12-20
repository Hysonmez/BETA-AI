import * as T from 'three'
export const vertexShader=`
varying vec2 uv0;
void main(){uv0=uv;gl_Position=vec4(position.xy,1.0,1.0);}
`
export const fragmentShader=`
precision highp float;
varying vec2 uv0;
uniform float clock,aspect,tanF,heading;
uniform mat3 viewBasis;
uniform vec3 eye;
uniform sampler2D mirror;
uniform sampler2D grain;
#ifdef HYDRO_SURFACE
varying vec3 seaPos;
varying vec2 gradientWave;
uniform float textureGain;
#endif

float n(vec2 p){return texture2D(grain,p*.00390625).r;}
mat2 twist=mat2(.823,.568,-.568,.823);
float fbm(vec2 p){
 float a=.54*n(p);p=twist*p*2.03;
 a+=.26*n(p);p=twist*p*2.08;
 a+=.135*n(p);p=twist*p*2.13;
 return a+.065*n(p);
}
float hill(vec2 p,float height,float depth,float t){
 return smoothstep(-.001,.001,height*fbm(p*depth+t)-.012-p.y*0.);
}
vec3 sky(vec3 r){
 float k=max(0.,r.y);
 vec3 c=mix(vec3(.92,.922,.863),vec3(.34,.637,.813),1.-exp(-k*5.));
 vec3 sun=normalize(vec3(-.82,.24,-.49));
 float s=max(dot(r,sun),0.);
 c+=vec3(.087,.044,-.012)*pow(s,9.);
 c=mix(c,vec3(1.,.94,.83),.68*pow(s,150.));
 vec2 a=r.xz/(max(.06,k)+.028)*1.9;
 c=mix(c,vec3(.994,.968,.912),smoothstep(.49,.74,fbm(a*vec2(.95,1.9)+vec2(12.,3.)))*smoothstep(.01,.16,k)*.76);
 // Layered coastal relief in the distance
 vec2 p=r.xz;
 float farLine=fbm(p*9.+21.)*.101-.009;
 float midLine=fbm(p*12.5+5.2)*.080-.014;
 float nearLine=fbm(p*16.+38.8)*.065-.020;
 c=mix(c,vec3(.65,.737,.763)+.16*s+.12*k,smoothstep(k-.0015,k+.0015,farLine));
 c=mix(c,vec3(.444,.586,.64)+.19*s+1.3*k,smoothstep(k-.001,k+.001,midLine));
 c=mix(c,vec3(.243,.40,.458)+.142*s+.10*fbm(p*118.)+k*2.,smoothstep(k-.0008,k+.0008,nearLine));
 return mix(c,vec3(.84,.885,.872),.43*exp(-87.*k));
}
vec3 chop(vec2 p,float t){
 vec2 q=p*vec2(1.15,1.73);
 vec2 d=vec2(t*.50,t*.22);
 vec2 a=texture2D(grain,(q-d)*.00390625).rg-.5;
 q=twist*q*2.59;
 vec2 b=texture2D(grain,(q+a*1.7+d)*.00390625).gr-.5;
 q=twist*q*2.54;
 vec2 c=texture2D(grain,(q+b*2.2-d*2.)*.00390625).rg-.5;
 q=twist*q*2.30;
 vec2 e=texture2D(grain,(q+c*3.+d*3.)*.00390625).gr-.5;
 float h=sin(p.y*4.9+p.x*2.3+1.4*a.x-t*1.52);
 float w=sin(p.x*2.9-p.y*3.8+b.y*1.8+t*1.16);
 return vec3(.119*a+.116*b+.096*c+.069*e+vec2(.034*h+.026*w,.058*h-.033*w),a.x+b.y*.4+h*.26);
}
void main(){
 #ifdef HYDRO_SURFACE
 vec3 p=seaPos;
 float dist=length(p-eye);
 vec3 ray=(p-eye)/dist;
 #else
 vec3 ray=normalize(viewBasis*vec3((uv0*2.-1.)*vec2(aspect,1.)*tanF,-1.));
 if(ray.y>=-.0008){gl_FragColor=vec4(sky(ray),1.);return;}
 float dist=min(1400.,-eye.y/ray.y);
 vec3 p=eye+ray*dist;
 #endif
 vec2 x=p.xz;
 float t=clock;
 vec3 flow=chop(x,t);
 #ifdef HYDRO_SURFACE
 float blend=1.-smoothstep(10.,29.,length(x));
 flow.xy=mix(flow.xy,flow.xy*textureGain-gradientWave,blend);
 flow.z=mix(flow.z,flow.z*textureGain+p.y*1.8,blend);
 #endif
 vec3 norm=normalize(vec3(flow.x,1.,flow.y));
 vec3 look=reflect(ray,norm);
 vec3 sun=normalize(vec3(-.82,.24,-.49));
 float fres=.025+.975*pow(1.-clamp(dot(-ray,norm),0.,1.),4.2);
 vec3 skyRef=mix(vec3(.41,.594,.67),vec3(.76,.849,.87),smoothstep(-.18,.28,look.y));
 skyRef+=vec3(.14,.065,.01)*pow(max(dot(sun,look),0.),9.);
 float d=clamp(1.-exp(-dist*.032),0.,1.);
 float mainwave=clamp(.5+flow.z*.35+flow.x*.88,0.,1.);
 vec3 body=mix(vec3(.008,.129,.171),vec3(.049,.382,.436),mainwave);
 body=mix(body,vec3(.119,.32,.399),d*.70);
 body+=max(0.,-.25-ray.y)*vec3(.00,.095,.083);
 vec3 col=mix(body,skyRef,fres*.91);
 float s=max(0.,dot(sun,look));
 col+=vec3(1.,.939,.75)*(.125*pow(s,18.)+.48*pow(s,410.)+1.50*pow(s,2100.));
 vec2 local=mat2(cos(heading),sin(heading),-sin(heading),cos(heading))*x;
 float z=abs(local.y)-1.11;
 float halfw=.462-smoothstep(1.2,3.18,local.x)*.424;
 float sdf=length(max(vec2(abs(local.x-.08)-2.98,abs(z)-halfw),0.));
 float edge=sdf+flow.z*.082;
 float shadow=exp(-sdf*1.82)*.56+.38*exp(-.18*local.x*local.x-.46*local.y*local.y);
 col*=1.-shadow;
 #ifdef HYDRO_SURFACE
 // Darker troughs and a grazing highlight on the up-wave shoulder.
 float face=clamp(dot(gradientWave,vec2(.63,.78))*4.8,-.65,.65);
 col*=1.+blend*clamp(.38*p.y-.22*face,-.25,.25);
 col+=blend*max(face,0.)*vec3(.015,.09,.084);
 #endif
 // Planar reflection with wave distortion and a softer tail
 vec2 uv=uv0+vec2(flow.x*.31,flow.y*.37)*clamp(.24+sdf*.78,.23,1.)*min(1.,12./dist);
 vec4 rr=texture2D(mirror,clamp(uv,0.,1.));
 vec3 rc=pow(max(rr.rgb,vec3(0.)),vec3(.455));
 col=mix(col,rc*vec3(.62,.74,.78)+.17*body,rr.a*(.54+.29*fres)*exp(-.19*sdf));
 float froth=fbm(x*vec2(14.,20.)+.9*flow.xy+vec2(t*.69,0.));
 float line=exp(-abs(edge-.036)*11.5);
 #ifdef HYDRO_SURFACE
 line*=textureGain;
 #endif
 col=mix(col,vec3(.82,.966,.958),clamp((froth-.227)*line*1.47,0.,.78));
 col+=vec3(.014,.126,.116)*exp(-abs(edge)*3.5)*(.78+flow.z);
 col=mix(col,vec3(.69,.797,.821),1.-exp(-max(0.,dist-18.)*.0033));
 col+=.012*(texture2D(grain,gl_FragCoord.xy/256.).r-.5);
 gl_FragColor=vec4(col,1.);
}
`
export function ocean(){
  const data=new Uint8Array(256*256*4);
  let seed=12345;
  for(let j=0;j<data.length;j++){seed=(Math.imul(seed,1664525)+1013904223)>>>0;data[j]=seed>>>24;}
  const noise=new T.DataTexture(data,256,256,T.RGBAFormat);
  noise.wrapS=noise.wrapT=T.RepeatWrapping;noise.generateMipmaps=true;
  noise.minFilter=T.LinearMipMapLinearFilter;noise.magFilter=T.LinearFilter;noise.needsUpdate=true;
  const uni={clock:{value:0},aspect:{value:1},tanF:{value:.28},heading:{value:0},
    viewBasis:{value:new T.Matrix3()},eye:{value:new T.Vector3()},mirror:{value:null},grain:{value:noise}};
  const quad=new T.Mesh(new T.PlaneGeometry(2,2),new T.ShaderMaterial({uniforms:uni,vertexShader,fragmentShader,depthWrite:false,depthTest:false}));
  quad.frustumCulled=false;quad.renderOrder=-1000;
  // A displaced, depth-writing patch cuts the waterline against the tilted hull.
  // The distant sea remains a fullscreen background for both display modes.
  const spectrum=[new T.Vector4(),new T.Vector4(),new T.Vector4()];
  uni.spectrum={value:spectrum};uni.textureGain={value:1};
  const mat=new T.ShaderMaterial({uniforms:uni,defines:{HYDRO_SURFACE:1},
    vertexShader:hydroVertex,fragmentShader,side:T.DoubleSide,depthTest:true,depthWrite:true});
  const geometry=new T.PlaneGeometry(2,2,200,200);
  const pos=geometry.attributes.position;
  const spread=x=>x*(4.8+28*x*x);
  for(let i=0;i<pos.count;i++)pos.setXY(i,spread(pos.getX(i)),spread(pos.getY(i)));
  const patch=new T.Mesh(geometry,mat);
  patch.renderOrder=-999;patch.frustumCulled=false;patch.visible=false;
  function wavesAt(sea,t){
    patch.visible=!!sea;
    if(!sea)return;
    sea.forEach((w,i)=>spectrum[i].set(w.kx,w.kz,w.a,w.phase-w.omega*t));
    uni.textureGain.value=Math.min(.85,Math.sqrt(sea[0].a*4.5));
  }
  return {quad,u:uni,patch,wavesAt};
}

const hydroVertex=`
uniform vec4 spectrum[3];
varying vec3 seaPos;
varying vec2 gradientWave;
varying vec2 uv0;
void main(){
  vec2 x=position.xy;
  float height=0.;
  vec2 slope=vec2(0.);
  for(int i=0;i<3;i++){
    vec4 w=spectrum[i];
    float phase=dot(w.xy,x)+w.w;
    height+=w.z*cos(phase);
    slope-=w.xy*w.z*sin(phase);
  }
  seaPos=vec3(x.x,height,x.y);
  gradientWave=slope;
  gl_Position=projectionMatrix*viewMatrix*vec4(seaPos,1.);
  uv0=gl_Position.xy/gl_Position.w*.5+.5;
}
`;
