/**
 * xvidgpuC — NVEncC-style CLI for MPEG-4 Part 2 (XviD).
 *
 * Pipeline (MPW) parses the same tokens as NVEncC:
 *   [ 12.5%]   and   3/25 frames
 *
 * Example:
 *   xvidgpuC -i clip.y4m -o clip.avi --cbr 1500
 *   xvidgpuC -i clip.yuv -o clip.avi --output-res 720x400 --fps 25 --cbr 1500 -f 25
 */
#include "xvidgpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static void log_stderr(void *, const char *line) {
  std::fprintf(stderr, "%s\n", line);
  std::fflush(stderr);
}

static void usage() {
  std::fprintf(stderr,
    "xvidgpuC %s — MPEG-4 Part 2 (XviD) encoder (NVEncC-style CLI)\n"
    "usage: xvidgpuC -i <input> -o <output> [options]\n"
    "\n"
    "  -i, --input <path>        Y4M, raw I420 (.yuv), or video (mkv/mp4 via ffmpeg)\n"
    "  -o, --output <path>       AVI (default). Use .m4v for raw elementary\n"
    "  --output-res <WxH>        e.g. 720x400 (required for raw)\n"
    "  --fps <n> or <n>/<d>      default: same as source (Y4M / container)\n"
    "  --cbr <kbps>              target bitrate (1-pass ABR)\n"
    "  --vbr <kbps>              same as --cbr for this encoder\n"
    "  --gop-len <n>             I-VOP period (default 100)\n"
    "  --bframes <n>             B-VOP between refs (default 2, 0 = IPPP)\n"
    "  --motion-quality          tune motion and CUDA quantization, use Lanczos3 Y when downscaling in-process\n"
    "  --version                 print the linked encoder version and exit\n"
    "  --codec mpeg4|xvid        only MPEG-4 Part 2\n"
    "  -f, --frames <n>          frame count (raw input)\n"
    "\n"
    "H.264 / HEVC / AV1: use NVEncC. This tool is XviD only.\n",
    xvidgpu_version());
}

static bool eq(const char *a, const char *b) { return a && b && std::strcmp(a, b) == 0; }

int main(int argc, char **argv) {
  const char *input = nullptr;
  const char *output = nullptr;
  xvidgpu_params p = {};
  p.fps_num = 0;
  p.fps_den = 0;
  p.bitrate_kbps = 1500;
  p.keyint = 100;
  p.max_bframes = 2;
  unsigned frames = 0;
  unsigned flags = 0;

  for (int i = 1; i < argc; i++) {
    const char *a = argv[i];
    auto take = [&](const char *opt) -> const char * {
      if (!eq(a, opt)) return nullptr;
      if (i + 1 >= argc) return "";
      return argv[++i];
    };

    if (eq(a, "--version")) {
      std::printf("xvidgpuC %s\n", xvidgpu_version());
      return 0;
    }
    if (eq(a, "-h") || eq(a, "--help")) {
      usage();
      return 0;
    }
    if (const char *v = take("-i")) { input = v; continue; }
    if (const char *v = take("--input")) { input = v; continue; }
    if (const char *v = take("-o")) { output = v; continue; }
    if (const char *v = take("--output")) { output = v; continue; }
    if (const char *v = take("--output-res")) {
      unsigned w = 0, h = 0;
      if (std::sscanf(v, "%ux%u", &w, &h) != 2) {
        std::fprintf(stderr, "bad --output-res %s\n", v);
        return 2;
      }
      p.width = w;
      p.height = h;
      continue;
    }
    if (const char *v = take("--fps")) {
      unsigned n = 25, d = 1;
      if (std::strchr(v, '/'))
        std::sscanf(v, "%u/%u", &n, &d);
      else
        n = (unsigned)std::atoi(v);
      p.fps_num = n ? n : 25;
      p.fps_den = d ? d : 1;
      continue;
    }
    if (const char *v = take("--cbr")) { p.bitrate_kbps = (unsigned)std::atoi(v); continue; }
    if (const char *v = take("--vbr")) { p.bitrate_kbps = (unsigned)std::atoi(v); continue; }
    if (const char *v = take("--bitrate")) { p.bitrate_kbps = (unsigned)std::atoi(v); continue; }
    if (const char *v = take("--gop-len")) { p.keyint = std::atoi(v); continue; }
    if (const char *v = take("--keyint")) { p.keyint = std::atoi(v); continue; }
    if (const char *v = take("--bframes")) { p.max_bframes = std::atoi(v); continue; }
    if (eq(a, "--motion-quality")) { flags |= XVIDGPU_MOTION_QUALITY; continue; }
    if (const char *v = take("--codec")) {
      if (!eq(v, "mpeg4") && !eq(v, "xvid") && !eq(v, "mpeg4asp")) {
        std::fprintf(stderr, "xvidgpuC encodes MPEG-4 Part 2 only (got --codec %s). Use NVEncC for H.264/HEVC/AV1.\n", v);
        return 2;
      }
      continue;
    }
    if (const char *v = take("-f")) { frames = (unsigned)std::atoi(v); continue; }
    if (const char *v = take("--frames")) { frames = (unsigned)std::atoi(v); continue; }

    std::fprintf(stderr, "unknown option: %s\n", a);
    usage();
    return 2;
  }

  if (!input || !output) {
    usage();
    return 2;
  }

  xvidgpu_job job = {};
  job.input_path = input;
  job.output_path = output;
  job.params = p;
  job.frames = frames;
  job.log = log_stderr;
  job.progress = nullptr;
  job.user = nullptr;

  int rc = xvidgpu_encode_file_ex(&job, flags);
  if (rc != 0)
    std::fprintf(stderr, "xvidgpuC: encode failed (rc=%d)\n", rc);
  return rc == 0 ? 0 : 1;
}
