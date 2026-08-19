#include "dct_8x8.hpp"
#include <cstdio>
#include <cmath>
int main(){
  float b[64];
  for(int i=0;i<64;i++) b[i]=128.f;
  xvidgpu::dct_8x8_fwd(b);
  printf("DC of 128 = %f (expect ~4096 if 32x)\n", b[0]);
  xvidgpu::dct_8x8_inv(b);
  printf("IDCT const 128 -> %f\n", b[0]);

  for(int i=0;i<64;i++) b[i]=(float)((i*7)%256-128);
  float o[64]; for(int i=0;i<64;i++) o[i]=b[i];
  xvidgpu::dct_8x8_fwd(b);
  xvidgpu::dct_8x8_inv(b);
  float mx=0, sum=0;
  for(int i=0;i<64;i++){ float e=fabs(b[i]-o[i]); if(e>mx)mx=e; sum+=e; }
  printf("pattern max_err=%f mean_err=%f out0=%f orig0=%f\n", mx, sum/64, b[0], o[0]);
  float ratio=0; int n=0;
  for(int i=0;i<64;i++) if(fabs(o[i])>10){ ratio+=b[i]/o[i]; n++; }
  printf("mean gain %f\n", ratio/n);
  return 0;
}
