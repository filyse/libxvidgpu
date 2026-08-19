#include "xvidgpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>

#ifdef _WIN32
#define popen _popen
#define pclose _pclose
#endif

static int try_decode(const char *path, int expect_frames) {
  char cmd[512];
  std::snprintf(cmd, sizeof(cmd),
                "ffmpeg -hide_banner -v info -f m4v -i \"%s\" -frames:v %d -f null - 2>&1",
                path, expect_frames);
  FILE *p = popen(cmd, "r");
  if (!p) return -1;
  char buf[256];
  int err_mb = -1;
  int frames = -1;
  while (fgets(buf, sizeof(buf), p)) {
    int mb;
    if (sscanf(buf, "[%*[^]]] Error at MB: %d", &mb) == 1 ||
        sscanf(buf, "%*s Error at MB: %d", &mb) == 1)
      err_mb = mb;
    if (strstr(buf, "Error at MB:")) {
      const char *s = strstr(buf, "Error at MB:");
      if (s) err_mb = atoi(s + 12);
    }
    if (strncmp(buf, "frame=", 6) == 0)
      frames = atoi(buf + 6);
  }
  pclose(p);
  std::printf("  decode: frames=%d err_mb=%d\n", frames, err_mb);
  return err_mb;
}

static int encode_one(unsigned w, unsigned h, int pattern, const char *path) {
  xvidgpu_params p = {};
  p.width = w; p.height = h; p.bitrate_kbps = 1500; p.fps_num = 25; p.fps_den = 1; p.keyint = 1;
  xvidgpu_encoder *enc = xvidgpu_encoder_create(&p);
  if (!enc) { std::printf("%ux%u: create FAIL\n", w, h); return -1; }
  std::vector<unsigned char> y(w * h), u((w / 2) * (h / 2), 128), v((w / 2) * (h / 2), 128);
  for (unsigned i = 0; i < w * h; i++)
    y[i] = pattern ? (unsigned char)((i * 7 + 30) & 255) : 128;
  xvidgpu_frame fr = {};
  fr.y = y.data(); fr.u = u.data(); fr.v = v.data();
  fr.stride_y = (int)w; fr.stride_u = (int)(w / 2); fr.stride_v = (int)(w / 2);
  xvidgpu_output out = {};
  int r = xvidgpu_encode(enc, &fr, &out);
  FILE *f = fopen(path, "wb");
  if (f && out.data && out.size) fwrite(out.data, 1, out.size, f);
  if (f) fclose(f);
  std::printf("%ux%u pattern=%d encode_rc=%d bytes=%u\n", w, h, pattern, r, out.size);
  xvidgpu_encoder_destroy(enc);
  return try_decode(path, 1);
}

int main() {
  const unsigned sizes[][2] = {{16,16},{32,16},{48,16},{64,16},{32,32},{64,64},{160,128},{720,400}};
  for (auto &s : sizes) {
    encode_one(s[0], s[1], 0, "sz_gray.bin");
    encode_one(s[0], s[1], 1, "sz_pat.bin");
  }
  return 0;
}
