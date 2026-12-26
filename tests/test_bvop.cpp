/**
 * B-VOP: N input frames with max_bframes=2 must yield N decoded frames
 * and at least one VOP with coding_type=2. ffmpeg must not report Error at MB.
 * A 29.97 fps case puts B-VOPs across second boundaries (modulo_time_base).
 * Harsh motion must pick P-VOPs adaptively; forced B there still has to decode.
 */
#include "xvidgpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#define popen _popen
#define pclose _pclose
#endif

/* Empty value removes the variable. */
static void set_env(const char *name, const char *value) {
#ifdef _WIN32
  _putenv_s(name, value);
#else
  if (*value)
    setenv(name, value, 1);
  else
    unsetenv(name);
#endif
}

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

struct Case {
  const char *name;
  unsigned fps_num, fps_den;
  int keyint;
  int nframes;
  bool smooth; /* small motion: B-VOPs instead of scene-cut I */
  bool force_b; /* harsh motion picks P adaptively; force B to test B next to cut I-VOPs */
  unsigned width = 160;
  unsigned height = 128;
  unsigned flags = 0;
  bool tones = false;
};

static int run_case(const Case &c, std::vector<unsigned char> *save = nullptr,
                    const std::vector<unsigned char> *reference = nullptr) {
  const unsigned w = c.width, h = c.height;
  xvidgpu_params params = {};
  params.width = w;
  params.height = h;
  params.bitrate_kbps = 800;
  params.fps_num = c.fps_num;
  params.fps_den = c.fps_den;
  params.keyint = c.keyint;
  params.max_bframes = 2;

  set_env("XVIDGPU_BT", c.force_b ? "1000000" : "");
  xvidgpu_encoder *enc = c.flags ? xvidgpu_encoder_create_ex(&params, c.flags)
                                 : xvidgpu_encoder_create(&params);
  set_env("XVIDGPU_BT", "");
  if (!enc) {
    std::fprintf(stderr, "FAIL[%s]: encoder_create\n", c.name);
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

  for (int i = 0; i < c.nframes; i++) {
    for (size_t p = 0; p < y.size(); p++) {
      if (c.tones) {
        // Moving dark ramp, light ramp, texture and sharp stripes. Stress
        // all four luma classes in both P and B pictures.
        const unsigned x = (unsigned)(p % w) + i, row = (unsigned)(p / w);
        switch (4 * row / h) {
        case 0: y[p] = (unsigned char)(18 + (x % 144) / 3); break;
        case 1: y[p] = (unsigned char)(120 + (x % 144) / 2); break;
        case 2: y[p] = (unsigned char)(90 + (x * 3 + row * 2) % 40); break;
        default: y[p] = (x & 4) ? 180 : 54; break;
        }
      } else if (c.smooth)
        y[p] = (unsigned char)(((p % w) * 3 + (p / w) + i * 2) & 255);
      else
        y[p] = (unsigned char)((i * 13 + p * 5) & 255);
    }
    xvidgpu_frame fr = {};
    fr.y = y.data();
    fr.u = u.data();
    fr.v = v.data();
    fr.stride_y = (int)w;
    fr.stride_u = (int)(w / 2);
    fr.stride_v = (int)(w / 2);
    xvidgpu_output out = {};
    if (xvidgpu_encode(enc, &fr, &out) != 0) {
      std::fprintf(stderr, "FAIL[%s]: encode %d\n", c.name, i);
      xvidgpu_encoder_destroy(enc);
      return 1;
    }
    take(out);
  }
  for (;;) {
    xvidgpu_output tail = {};
    if (xvidgpu_flush(enc, &tail) != 0) {
      std::fprintf(stderr, "FAIL[%s]: flush\n", c.name);
      xvidgpu_encoder_destroy(enc);
      return 1;
    }
    if (!tail.data || tail.size == 0)
      break;
    take(tail);
  }
  xvidgpu_encoder_destroy(enc);

  if (emitted != c.nframes) {
    std::fprintf(stderr, "FAIL[%s]: emitted %d VOPs, want %d\n", c.name, emitted, c.nframes);
    return 1;
  }
  if (keys < 1) {
    std::fprintf(stderr, "FAIL[%s]: no I-VOP\n", c.name);
    return 1;
  }

  int ni = 0, np = 0, nb = 0;
  count_vop_types(stream.data(), (unsigned)stream.size(), &ni, &np, &nb);
  if (save || reference) {
    if (np == 0 || (reference && stream != *reference)) {
      std::fprintf(stderr, "FAIL[%s]: P selection mismatch or no P frames (%d)\n", c.name, np);
      return 1;
    }
    if (reference)
      return 0;
    *save = stream;
  }
  if (!c.smooth && !c.force_b) {
    if (nb != 0) {
      std::fprintf(stderr, "FAIL[%s]: harsh motion should code P, got I=%d P=%d B=%d\n",
                   c.name, ni, np, nb);
      return 1;
    }
    std::printf("OK[%s]: adaptive B off on harsh motion I=%d P=%d\n", c.name, ni, np);
    return 0;
  }
  if (nb < 1) {
    std::fprintf(stderr, "FAIL[%s]: no B-VOP in bitstream (I=%d P=%d B=%d)\n", c.name, ni, np, nb);
    return 1;
  }

  const std::string bin = std::string("bvop_") + c.name + ".bin";
  FILE *f = std::fopen(bin.c_str(), "wb");
  if (!f) {
    std::fprintf(stderr, "FAIL[%s]: write %s\n", c.name, bin.c_str());
    return 1;
  }
  std::fwrite(stream.data(), 1, stream.size(), f);
  std::fclose(f);

  std::string dec;
  int rc = run_cmd("ffmpeg -hide_banner -v error -f m4v -i " + bin + " -f null - 2>&1", &dec);
  if (rc != 0 || dec.find("Error") != std::string::npos ||
      dec.find("damaged") != std::string::npos ||
      dec.find("slice end not reached") != std::string::npos) {
    std::fprintf(stderr, "FAIL[%s]: ffmpeg decode rc=%d\n%s\n", c.name, rc, dec.c_str());
    return 1;
  }

  std::string probe;
  rc = run_cmd("ffprobe -v error -f m4v -count_frames -select_streams v:0 "
               "-show_entries stream=nb_read_frames -of csv=p=0 " + bin + " 2>&1", &probe);
  const int decoded = std::atoi(probe.c_str());
  if (rc != 0 || decoded != c.nframes) {
    std::fprintf(stderr, "FAIL[%s]: ffmpeg decoded %d frames, want %d\n%s\n",
                 c.name, decoded, c.nframes, probe.c_str());
    return 1;
  }

  std::printf("OK[%s]: B-VOP I=%d P=%d B=%d, %u bytes, ffmpeg decoded %d\n",
              c.name, ni, np, nb, (unsigned)stream.size(), decoded);
  return 0;
}

int main() {
  const Case cases[] = {
    {"harsh25", 25, 1, 8, 8, false, true},
    {"harsh_adapt", 25, 1, 8, 8, false, false},
    {"ntsc", 2997, 100, 25, 90, true, false},
    // 45 MBs per row: B predictor state must cross a full warp and a partial tile.
    {"wide", 25, 1, 16, 32, true, true, 720},
  };
  for (const Case &c : cases) {
    if (run_case(c) != 0)
      return 1;
  }
  // Exercise both edges of the wavefront, its last active lane and the
  // taller fallback. An identical elementary stream also checks subsequent
  // B pictures and the reconstructed reference for the next P frame.
  const Case prediction[] = {
    {"p_sd", 25, 1, 16, 12, true, true, 720, 400},
    {"p_motion", 25, 1, 16, 12, true, true, 720, 400, XVIDGPU_MOTION_QUALITY},
    {"p_tones", 25, 1, 16, 16, true, true, 320, 160, XVIDGPU_MOTION_QUALITY, true},
    {"p_limit", 25, 1, 16, 12, true, true, 672, 512},
    {"p_tall", 25, 1, 16, 12, true, true, 320, 528},
  };
  for (const Case &c : prediction) {
    std::vector<unsigned char> stream;
    set_env("XVIDGPU_CPU_P_SELECT", "");
    if (run_case(c, &stream))
      return 1;
    set_env("XVIDGPU_CPU_P_SELECT", "1");
    const int rc = run_case(c, nullptr, &stream);
    set_env("XVIDGPU_CPU_P_SELECT", "");
    if (rc)
      return rc;
  }
  return 0;
}
