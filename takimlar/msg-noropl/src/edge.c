static inline int cap(int x,int max){return x<0?0:x>max?max:x;}
void refine(const float *z,const unsigned char *lab,const unsigned char *band,float *out){
 const int dx[]={9,-9,0,0,7,7,-7,-7},dy[]={0,0,9,-9,7,-7,7,-7};
 for(int y=0;y<480;y++)for(int x=0;x<640;x++){
  int i=y*640+x;
  if(!band[i])continue;
  float a=0,b=0;int n=0;
  for(int k=0;k<8;k++){
   int j=cap(y+dy[k],479)*640+cap(x+dx[k],639);
   if(lab[i]==lab[j]){a+=z[j];n++;}else b+=z[j];
  }
  if(n<2||n>6)continue;
  a/=n;b/=8-n;
  float gap=__builtin_fabsf(a-b),d=a-z[i];
  if(gap>.12f&&gap<2.f&&__builtin_fabsf(d)<.6f){
   d*=.8f;out[i]=z[i]+(d>.25f?.25f:d<-.25f?-.25f:d);
  }
 }
}
