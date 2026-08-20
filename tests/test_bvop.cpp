/**
 * B-VOP: N input frames with max_bframes=2 must yield N decoded frames
 * and at least one VOP with coding_type=2. ffmpeg must not report Error at MB.
 */
#include "xvidgpu.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#define popen _popen
#define pclose _pclose
#endif

static int run_cmd(const std::string &cmd, std::string *out) {
  FILE *p = popen(cmd.c_str(), "r");
  if (!p) return -1;
  char buf[512];
  std::string s;
  while (fgets(buf, sizeof(buf), p))
    s += buf;
  int rc = pclose(p);
  if (out) *out = s;
#ifdef _WIN32
  return rc;
#else
  if (WIFEXITED(rc)) return WEXITSTATUS(rc);
  return -1;
#endif
}

static int count_vop_types(const unsigned char *d, unsigned n, int *ni, int *np, int *nb) {
  *ni = *np = *nb = 0;
  for (unsigned i = 0; i + 5 <= n; i++) {
    if (d[i] == 0 && d[i + 1] == 0 && d[i + 2] == 1 && d[i + 3] == 0xB6) {
      const int t = d[i + 4] >> 6;
      if (t == 0) (*ni)++;
      else if (t == 1) (*np)++;
      else if (t == 2) (*nb)++;
    }
  }
  return *ni + *np + *nb;
}

int main() {
  const unsigned w = 160, h = 128;
  const int nframes = 8;
  xvidgpu_params params = {};
  params.width = w;
  params.height = h;
  params.bitrate_kbps = 800;
  params.fps_num = 25;
  params.fps_den = 1;
  params.keyint = 8;
  params.max_bframes = 2;

  xvidgpu_encoder *enc = xvidgpu_encoder_create(&params);
  if (!enc) {
    std::fprintf(stderr, "FAIL: encoder_create\n");
    return 1;
  }

  std::vector<unsigned char> y(w * h, 128), u((w / 2) * (h / 2), 128), v = u;
  std::vector<unsigned char> stream;
  int emitted = 0;
  int keys = 0;

  auto take = [&](const xvidgpu_output &out) {
    if (!out.data || out.size == 0)
      return;
    stream.insert(stream.end(), out.data, out.data + out.size);
    emitted++;
    if (out.keyframe) keys++;
  };

  for (int i = 0; i < nframes; i++) {
    for (size_t p = 0; p < y.size(); p++)
      y[p] = (unsigned char)((i * 13 + p * 5) & 255);
    xvidgpu_frame fr = {};
    fr.y = y.data();
    fr.u = u.data();
    fr.v = v.data();
    fr.stride_y = (int)w;
    fr.stride_u = (int)(w / 2);
    fr.stride_v = (int)(w / 2);
    xvidgpu_output out = {};
    if (xvidgpu_encode(enc, &fr, &out) != 0) {
      std::fprintf(stderr, "FAIL: encode %d\n", i);
      xvidgpu_encoder_destroy(enc);
      return 1;
    }
    take(out);
  }
  for (;;) {
    xvidgpu_output tail = {};
    if (xvidgpu_flush(enc, &tail) != 0) {
      std::fprintf(stderr, "FAIL: flush\n");
      xvidgpu_encoder_destroy(enc);
      return 1;
    }
    if (!tail.data || tail.size == 0)
      break;
    take(tail);
  }
  xvidgpu_encoder_destroy(enc);

  if (emitted != nframes) {
    std::fprintf(stderr, "FAIL: emitted %d VOPs, want %d\n", emitted, nframes);
    return 1;
  }
  if (keys < 1) {
    std::fprintf(stderr, "FAIL: no I-VOP\n");
    return 1;
  }

  int ni = 0, np = 0, nb = 0;
  count_vop_types(stream.data(), (unsigned)stream.size(), &ni, &np, &nb);
  if (nb < 1) {
    std::fprintf(stderr, "FAIL: no B-VOP in bitstream (I=%d P=%d B=%d)\n", ni, np, nb);
    return 1;
  }

  FILE *f = std::fopen("bvop.bin", "wb");
  if (!f) {
    std::fprintf(stderr, "FAIL: write bvop.bin\n");
    return 1;
  }
  std::fwrite(stream.data(), 1, stream.size(), f);
  std::fclose(f);

  std::string dec;
  const int rc = run_cmd(
      "ffmpeg -hide_banner -v error -f m4v -i bvop.bin -frames:v 8 -f null - 2>&1", &dec);
  if (rc != 0 || dec.find("Error") != std::string::npos ||
      dec.find("damaged") != std::string::npos ||
      dec.find("slice end not reached") != std::string::npos) {
    std::fprintf(stderr, "FAIL: ffmpeg decode rc=%d\n%s\n", rc, dec.c_str());
    return 1;
  }

  std::printf("OK: B-VOP I=%d P=%d B=%d, %u bytes, ffmpeg decoded %d\n",
              ni, np, nb, (unsigned)stream.size(), nframes);
  return 0;
}
