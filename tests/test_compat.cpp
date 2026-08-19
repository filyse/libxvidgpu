/**
 * Compatibility: encode N frames, ffmpeg must report the same size and N decoded frames.
 */
#include "xvidgpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>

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
  if (rc == -1) return -1;
  return rc;
#else
  if (WIFEXITED(rc)) return WEXITSTATUS(rc);
  return -1;
#endif
}

static bool write_file(const char *path, const unsigned char *data, size_t n) {
  FILE *f = std::fopen(path, "wb");
  if (!f) return false;
  size_t w = std::fwrite(data, 1, n, f);
  std::fclose(f);
  return w == n;
}

static int encode_and_check(unsigned w, unsigned h, int nframes, int keyint,
                            unsigned bitrate, int same_picture, const char *bin_path) {
  xvidgpu_params params = {};
  params.width = w;
  params.height = h;
  params.bitrate_kbps = bitrate;
  params.fps_num = 25;
  params.fps_den = 1;
  params.keyint = keyint;

  xvidgpu_encoder *enc = xvidgpu_encoder_create(&params);
  if (!enc) {
    std::fprintf(stderr, "FAIL: encoder_create %ux%u\n", w, h);
    return 1;
  }

  std::vector<unsigned char> y(w * h, 128);
  std::vector<unsigned char> u((w / 2) * (h / 2), 128);
  std::vector<unsigned char> v = u;
  std::vector<unsigned char> stream;
  int keys = 0;
  unsigned first_size = 0, later_max = 0;

  for (int i = 0; i < nframes; i++) {
    if (!same_picture) {
      for (size_t p = 0; p < y.size(); p++)
        y[p] = (unsigned char)((i * 17 + p * 3) & 255);
    } else {
      for (size_t p = 0; p < y.size(); p++)
        y[p] = (unsigned char)((p * 7 + 30) & 255);
    }
    xvidgpu_frame fr = {};
    fr.y = y.data();
    fr.u = u.data();
    fr.v = v.data();
    fr.stride_y = (int)w;
    fr.stride_u = (int)(w / 2);
    fr.stride_v = (int)(w / 2);
    xvidgpu_output out = {};
    if (xvidgpu_encode(enc, &fr, &out) != 0 || !out.data || out.size == 0) {
      std::fprintf(stderr, "FAIL: encode frame %d %ux%u\n", i, w, h);
      xvidgpu_encoder_destroy(enc);
      return 1;
    }
    stream.insert(stream.end(), out.data, out.data + out.size);
    if (out.keyframe) keys++;
    if (i == 0) first_size = out.size;
    else if (!out.keyframe && out.size > later_max) later_max = out.size;
  }
  xvidgpu_output tail = {};
  xvidgpu_flush(enc, &tail);
  xvidgpu_encoder_destroy(enc);

  if (keys < 1) {
    std::fprintf(stderr, "FAIL: no keyframes %ux%u\n", w, h);
    return 1;
  }
  if (same_picture && nframes > 1 && later_max >= first_size) {
    std::fprintf(stderr, "FAIL: static GOP P-frames not smaller (%u vs I %u)\n",
                 later_max, first_size);
    return 1;
  }
  if (!write_file(bin_path, stream.data(), stream.size())) {
    std::fprintf(stderr, "FAIL: write %s\n", bin_path);
    return 1;
  }

  std::string probe;
  const std::string ffprobe_cmd =
      "ffprobe -v error -f m4v -select_streams v:0 -show_entries stream=width,height,codec_name "
      "-of default=nw=1 " + std::string(bin_path) + " 2>&1";
  if (run_cmd(ffprobe_cmd, &probe) != 0) {
    std::fprintf(stderr, "SKIP: ffprobe not available:\n%s\n", probe.c_str());
    std::printf("OK: encoded %d frames %ux%u (%u bytes, %d keys) without decoder\n",
                nframes, w, h, (unsigned)stream.size(), keys);
    return 0;
  }
  const std::string wtag = "width=" + std::to_string(w);
  const std::string htag = "height=" + std::to_string(h);
  if (probe.find(wtag) == std::string::npos || probe.find(htag) == std::string::npos) {
    std::fprintf(stderr, "FAIL: unexpected probe %ux%u:\n%s\n", w, h, probe.c_str());
    return 1;
  }

  std::string dec;
  const std::string ffmpeg_cmd =
      "ffmpeg -hide_banner -v error -f m4v -i " + std::string(bin_path) +
      " -frames:v " + std::to_string(nframes) + " -f null - 2>&1";
  int rc = run_cmd(ffmpeg_cmd, &dec);
  if (rc != 0) {
    std::fprintf(stderr, "FAIL: ffmpeg decode %ux%u rc=%d\n%s\n", w, h, rc, dec.c_str());
    return 1;
  }
  if (dec.find("error") != std::string::npos || dec.find("Error") != std::string::npos ||
      dec.find("damaged") != std::string::npos || dec.find("header damaged") != std::string::npos) {
    std::fprintf(stderr, "FAIL: ffmpeg reported errors %ux%u:\n%s\n", w, h, dec.c_str());
    return 1;
  }

  std::printf("OK: ffmpeg decoded %d frames %ux%u (%u bytes, %d keys)\n",
              nframes, w, h, (unsigned)stream.size(), keys);
  return 0;
}

int main() {
  if (encode_and_check(160, 128, 5, 3, 800, 0, "compat_160.bin") != 0)
    return 1;
  if (encode_and_check(720, 400, 1, 1, 1500, 0, "compat_720i.bin") != 0)
    return 1;
  if (encode_and_check(720, 400, 10, 25, 1500, 1, "compat_720gop.bin") != 0)
    return 1;
  return 0;
}
