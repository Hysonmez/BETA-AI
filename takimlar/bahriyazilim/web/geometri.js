'use strict';
// Map the unit square to four normalized corners. Match kayit.py's nine samples.
function projection(q,w,h){
 if(!Array.isArray(q)||q.length!==4||q.some(p=>!Array.isArray(p)||p.length!==2||
    p.some(x=>!Number.isFinite(x)||x<0||x>1))) throw Error('Köşeleri kontrol et.');
 const edges=q.map(([x,y],i)=>[q[(i+1)%4][0]-x,q[(i+1)%4][1]-y]);
 if(edges.some(([x,y],i)=>x*edges[(i+1)%4][1]-y*edges[(i+1)%4][0]<.005))
   throw Error('Dörtgen sırasını kontrol et.');
 const [[x0,y0],[x1,y1],[x2,y2],[x3,y3]]=q;
 const dx=x0-x1+x2-x3,dy=y0-y1+y2-y3;
 const det=(x1-x2)*(y3-y2)-(x3-x2)*(y1-y2);
 const g=(dx*(y3-y2)-dy*(x3-x2))/det, k=((x1-x2)*dy-(y1-y2)*dx)/det;
 function point(u,v){
  const z=g*u+k*v+1;
  return [((x1*(1+g)-x0)*u+(x3*(1+k)-x0)*v+x0)/z,
          ((y1*(1+g)-y0)*u+(y3*(1+k)-y0)*v+y0)/z];
 }
 const grid=new Uint32Array(192*160*9);
 let j=0;
 for(let y=0;y<192;y++)for(let x=0;x<160;x++){
  for(let a=1;a<6;a+=2)for(let b=1;b<6;b+=2){
   const [u,v]=point((x+a/6)/160,(y+b/6)/192);
   grid[j++]=4*(Math.floor(v*h)*w+Math.floor(u*w));
  }
 }
 function pixels(data){
  const rgb=new Uint8Array(192*160*3);
  for(let i=0,j=0;i<grid.length;i+=9){
   let r=0,g=0,b=0;
   for(let n=i;n<i+9;n++){const s=grid[n];r+=data[s];g+=data[s+1];b+=data[s+2]}
   rgb[j++]=(r+4)/9;rgb[j++]=(g+4)/9;rgb[j++]=(b+4)/9;
  }
  return rgb;
 }
 return {point,pixels,q};
}
