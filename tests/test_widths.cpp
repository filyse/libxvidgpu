#include "xvidgpu.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#ifdef _WIN32
#define popen _popen
#define pclose _pclose
#endif
static int dec(const char* path){
  char cmd[512];
  std::snprintf(cmd,sizeof(cmd),"ffmpeg -hide_banner -v info -f m4v -i \"%s\" -frames:v 1 -f null - 2>&1", path);
  FILE* p=popen(cmd,"r"); if(!p) return -2;
  char b[256]; int err=-1;
  while(fgets(b,sizeof(b),p)){ const char* s=strstr(b,"Error at MB:"); if(s) err=atoi(s+12); }
  pclose(p); return err;
}
int main(){
  unsigned ws[]={128,144,160,176,192,208,224,256,320,400,480,640,720};
  for(unsigned w: ws){
    unsigned h=16;
    xvidgpu_params p={}; p.width=w; p.height=h; p.bitrate_kbps=1500; p.fps_num=25; p.fps_den=1; p.keyint=1;
    auto* enc=xvidgpu_encoder_create(&p);
    std::vector<unsigned char> y(w*h),u(w/2*h/2,128),v(w/2*h/2,128);
    for(unsigned i=0;i<w*h;i++) y[i]=(unsigned char)((i*7+30)&255);
    xvidgpu_frame fr={}; fr.y=y.data(); fr.u=u.data(); fr.v=v.data();
    fr.stride_y=(int)w; fr.stride_u=(int)(w/2); fr.stride_v=(int)(w/2);
    xvidgpu_output out={}; xvidgpu_encode(enc,&fr,&out);
    FILE* f=fopen("w.bin","wb"); fwrite(out.data,1,out.size,f); fclose(f);
    int e=dec("w.bin");
    std::printf("w=%u mbs=%u bytes=%u err_mb=%d\n", w, w/16, out.size, e);
    xvidgpu_encoder_destroy(enc);
  }
  // 720x400 pattern again
  {
    unsigned w=720,h=400;
    xvidgpu_params p={}; p.width=w; p.height=h; p.bitrate_kbps=1500; p.fps_num=25; p.fps_den=1; p.keyint=1;
    auto* enc=xvidgpu_encoder_create(&p);
    std::vector<unsigned char> y(w*h),u(w/2*h/2,128),v(w/2*h/2,128);
    for(unsigned i=0;i<w*h;i++) y[i]=(unsigned char)((i*7+30)&255);
    xvidgpu_frame fr={}; fr.y=y.data(); fr.u=u.data(); fr.v=v.data();
    fr.stride_y=(int)w; fr.stride_u=(int)(w/2); fr.stride_v=(int)(w/2);
    xvidgpu_output out={}; xvidgpu_encode(enc,&fr,&out);
    FILE* f=fopen("pat720.bin","wb"); fwrite(out.data,1,out.size,f); fclose(f);
    std::printf("720x400 bytes=%u err_mb=%d\n", out.size, dec("pat720.bin"));
    xvidgpu_encoder_destroy(enc);
  }
  return 0;
}
