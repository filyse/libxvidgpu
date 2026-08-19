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
static void run(const char* name, unsigned w, unsigned h, int yval){
  xvidgpu_params p={}; p.width=w; p.height=h; p.bitrate_kbps=1500; p.fps_num=25; p.fps_den=1; p.keyint=1;
  auto* enc=xvidgpu_encoder_create(&p);
  std::vector<unsigned char> y(w*h,(unsigned char)yval),u(w/2*(h/2),128),v(w/2*(h/2),128);
  xvidgpu_frame fr={}; fr.y=y.data(); fr.u=u.data(); fr.v=v.data();
  fr.stride_y=(int)w; fr.stride_u=(int)(w/2); fr.stride_v=(int)(w/2);
  xvidgpu_output out={}; xvidgpu_encode(enc,&fr,&out);
  FILE* f=fopen("t.bin","wb"); fwrite(out.data,1,out.size,f); fclose(f);
  std::printf("%s %ux%u y=%d bytes=%u err=%d\n",name,w,h,yval,out.size,dec("t.bin"));
  xvidgpu_encoder_destroy(enc);
}
int main(){
  for(int y=0;y<=255;y+=5) run("flat",16,16,y);
  run("flat",16,16,1);
  run("flat",16,16,254);
  run("flat256",256,16,0);
  run("flat256",256,16,255);
  run("flat720",720,16,0);
  run("flat720",720,400,0);
  run("flat720",720,400,255);
  return 0;
}
