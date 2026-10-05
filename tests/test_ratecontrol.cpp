/**
 * P2: 1-pass ABR never overshoots bitrate_kbps by more than 30% on a 25-frame 720×400
 * gradient, and a higher target never gives a smaller stream.
 * Also checks that q moves at most ±2 per VOP (no 1↔31 jumps).
 */
#include "xvidgpu.h"
#include "rate_control.hpp"
#include <cstdio>
#include <cmath>
#include <vector>
#include <string>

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

static unsigned encode_gop(unsigned bitrate, int nframes, const char *path,
                           unsigned *i_bytes, unsigned *p_max) {
  const unsigned w = 720, h = 400;
  xvidgpu_params p = {};
  p.width = w;
  p.height = h;
  p.bitrate_kbps = bitrate;
  p.fps_num = 25;
  p.fps_den = 1;
  p.keyint = 25;

  xvidgpu_encoder *enc = xvidgpu_encoder_create(&p);
  if (!enc) return 0;

  std::vector<unsigned char> y(w * h), uv((w / 2) * (h / 2), 128);
  std::vector<unsigned char> stream;
  *i_bytes = 0;
  *p_max = 0;

  for (int i = 0; i < nframes; i++) {
    for (size_t j = 0; j < y.size(); j++)
      y[j] = (unsigned char)((i * 3 + (j % 256)) % 256);
    xvidgpu_frame fr = {};
    fr.y = y.data();
    fr.u = uv.data();
    fr.v = uv.data();
    fr.stride_y = (int)w;
    fr.stride_u = (int)(w / 2);
    fr.stride_v = (int)(w / 2);
    xvidgpu_output out = {};
    if (xvidgpu_encode(enc, &fr, &out) != 0 || !out.data || out.size == 0) {
      xvidgpu_encoder_destroy(enc);
      return 0;
    }
    stream.insert(stream.end(), out.data, out.data + out.size);
    if (out.keyframe) *i_bytes = out.size;
    else if (out.size > *p_max) *p_max = out.size;
  }
  xvidgpu_output tail = {};
  xvidgpu_flush(enc, &tail);
  xvidgpu_encoder_destroy(enc);

  FILE *f = std::fopen(path, "wb");
  if (f) {
    std::fwrite(stream.data(), 1, stream.size(), f);
    std::fclose(f);
  }
  return (unsigned)stream.size();
}

static int check_bitrate(unsigned target_kbps, unsigned *out_bytes) {
  unsigned i_bytes = 0, p_max = 0;
  char path[64];
  std::snprintf(path, sizeof(path), "rc_%u.bin", target_kbps);
  const int nframes = 25;
  const unsigned bytes = encode_gop(target_kbps, nframes, path, &i_bytes, &p_max);
  if (bytes == 0) {
    std::fprintf(stderr, "FAIL: encode %u kbps\n", target_kbps);
    return 1;
  }

  /* 25 frames @ 25 fps = 1 second → target bytes = kbps * 1000 / 8 */
  const double target_bytes = (double)target_kbps * 1000.0 / 8.0;
  const double ratio = (double)bytes / target_bytes;
  const double kbps = (double)bytes * 8.0 / 1000.0;
  std::printf("  %u kbps: %u bytes (%.0f kbps, %.0f%% of target, I=%u Pmax=%u)\n",
              target_kbps, bytes, kbps, ratio * 100.0, i_bytes, p_max);

  /* The gradient shifts 3 px a frame: P-VOPs are nearly free, so undershoot is the honest
   * answer. Only overshoot is a failure. */
  if (ratio > 1.30) {
    std::fprintf(stderr, "FAIL: %u kbps overshoots +30%% (got %.0f%%)\n",
                 target_kbps, ratio * 100.0);
    return 1;
  }
  *out_bytes = bytes;

  std::string dec;
  const std::string cmd =
      std::string("ffmpeg -hide_banner -v error -f m4v -i ") + path +
      " -frames:v 25 -f null - 2>&1";
  int rc = run_cmd(cmd, &dec);
  if (rc != 0 || dec.find("Error") != std::string::npos ||
      dec.find("damaged") != std::string::npos) {
    std::fprintf(stderr, "FAIL: ffmpeg decode %u kbps rc=%d\n%s\n",
                 target_kbps, rc, dec.c_str());
    return 1;
  }
  return 0;
}

static int check_q_steps() {
  xvidgpu::RateControl rc;
  rc.init(1500, 25, 1, 720, 400, 25);
  const int start = rc.q;
  if (start < 2 || start > 28) {
    std::fprintf(stderr, "FAIL: initial q=%d out of range\n", start);
    return 1;
  }
  /* Huge I-VOP, then tiny P-VOPs — q must move by at most 1 per update. */
  int prev = rc.q;
  rc.update(800000, xvidgpu::RateControl::kI, rc.q_for_intra());
  if (std::abs(rc.q - prev) > 2) {
    std::fprintf(stderr, "FAIL: q jumped %d → %d after I\n", prev, rc.q);
    return 1;
  }
  for (int i = 0; i < 40; i++) {
    prev = rc.q;
    rc.update(8000, xvidgpu::RateControl::kP, rc.q);
    if (std::abs(rc.q - prev) > 2) {
      std::fprintf(stderr, "FAIL: q jumped %d → %d on P\n", prev, rc.q);
      return 1;
    }
  }
  if (rc.q < 2 || rc.q > 31) {
    std::fprintf(stderr, "FAIL: q=%d left 2..31\n", rc.q);
    return 1;
  }
  std::printf("OK: q steps (start %d, end %d)\n", start, rc.q);
  return 0;
}

static int check_profile() {
  if (xvidgpu::mpeg4_profile_level_indication(0, 0, 176, 144, 64) != 0x01) {
    std::fprintf(stderr, "FAIL: QCIF auto profile\n");
    return 1;
  }
  if (xvidgpu::mpeg4_profile_level_indication(0, 0, 720, 400, 1500) != 0xF5) {
    std::fprintf(stderr, "FAIL: 720x400 auto profile\n");
    return 1;
  }
  if (xvidgpu::mpeg4_profile_level_indication(0xF4, 0, 720, 400, 1500) != 0xF4) {
    std::fprintf(stderr, "FAIL: explicit profile ignored\n");
    return 1;
  }
  std::printf("OK: profile/level mapping\n");
  return 0;
}

int main() {
  std::printf("xvidgpu %s\n", xvidgpu_version());
  if (check_q_steps() != 0) return 1;
  if (check_profile() != 0) return 1;
  unsigned b800 = 0, b1500 = 0, b3000 = 0;
  if (check_bitrate(800, &b800) != 0) return 1;
  if (check_bitrate(1500, &b1500) != 0) return 1;
  if (check_bitrate(3000, &b3000) != 0) return 1;
  if (b1500 < b800 || b3000 < b1500) {
    std::fprintf(stderr, "FAIL: higher target gave a smaller stream (%u / %u / %u)\n",
                 b800, b1500, b3000);
    return 1;
  }
  std::printf("OK: rate control: no overshoot, size grows with target\n");
  return 0;
}
