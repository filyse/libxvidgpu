#include "xvidgpu.h"
#include <cstdio>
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
  for(int y=0;y<=90;y++){
    xvidgpu_params p={}; p.width=16; p.height=16; p.bitrate_kbps=1500; p.fps_num=25; p.fps_den=1; p.keyint=1;
    auto* enc=xvidgpu_encoder_create(&p);
    std::vector<unsigned char> Y(256,(unsigned char)y),u(64,128),v(64,128);
    xvidgpu_frame fr={}; fr.y=Y.data(); fr.u=u.data(); fr.v=v.data();
    fr.stride_y=16; fr.stride_u=8; fr.stride_v=8;
    xvidgpu_output out={}; xvidgpu_encode(enc,&fr,&out);
    char path[32]; std::snprintf(path,32,"f%03d.bin",y);
    FILE* f=fopen(path,"wb"); fwrite(out.data,1,out.size,f); fclose(f);
    int e=dec(path);
    if(y==0 || y==80 || y==81 || y==84 || y==85 || e!=-1)
      std::printf("y=%d bytes=%u err=%d\n",y,out.size,e);
    xvidgpu_encoder_destroy(enc);
  }
  return 0;
}
