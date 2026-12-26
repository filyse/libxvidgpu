#include "xvidgpu.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#define popen _popen
#define pclose _pclose
#endif

static int g_progress_calls = 0;
static int g_log_lines = 0;
static int g_saw_encoded = 0;
static int g_saw_render = 0;
static char g_last_log[256];

static void on_progress(void *, double, unsigned, unsigned, double, double, unsigned long long) {
  g_progress_calls++;
}

static void on_log(void *, const char *line) {
  g_log_lines++;
  if (!line)
    return;
  std::snprintf(g_last_log, sizeof(g_last_log), "%s", line);
  if (std::strstr(line, "encoded"))
    g_saw_encoded = 1;
  if (std::strstr(line, "рендер:"))
    g_saw_render = 1;
}

static int stop_after_two(void *) { return g_progress_calls >= 2; }
static int stop_after_last(void *user) {
  return g_progress_calls >= *(const int *)user;
}

static int run_cmd(const std::string &cmd, std::string *out) {
  FILE *p = popen(cmd.c_str(), "r");
  if (!p) return -1;
  char buf[512];
  std::string s;
  while (fgets(buf, sizeof(buf), p))
    s += buf;
  if (out) *out = s;
  return pclose(p);
}

int main() {
  const unsigned w = 160, h = 128, nframes = 5;
  const size_t ysz = (size_t)w * h;
  const size_t uvsz = ysz / 4;
  std::vector<unsigned char> yuv((ysz + 2 * uvsz) * nframes, 128);
  for (unsigned f = 0; f < nframes; f++) {
    unsigned char *y = yuv.data() + f * (ysz + 2 * uvsz);
    for (size_t i = 0; i < ysz; i++)
      y[i] = (unsigned char)((f * 17 + i * 3) & 255);
  }
  FILE *fp = std::fopen("job_in.yuv", "wb");
  if (!fp) return 1;
  std::fwrite(yuv.data(), 1, yuv.size(), fp);
  std::fclose(fp);

  xvidgpu_job job = {};
  job.input_path = "job_in.yuv";
  job.output_path = "job_out.avi";
  job.params.width = w;
  job.params.height = h;
  job.params.bitrate_kbps = 800;
  job.params.fps_num = 25;
  job.params.fps_den = 1;
  job.params.keyint = 3;
  job.frames = nframes;
  job.progress = on_progress;
  job.log = on_log;

  if (xvidgpu_encode_file(&job) != 0) {
    std::fprintf(stderr, "FAIL: encode_file\n");
    return 1;
  }
  if (g_progress_calls != (int)nframes) {
    std::fprintf(stderr, "FAIL: progress calls %d (want %u)\n", g_progress_calls, nframes);
    return 1;
  }
  if (g_log_lines < 2 || !g_saw_encoded || !g_saw_render) {
    std::fprintf(stderr, "FAIL: log lines %d last='%s'\n", g_log_lines, g_last_log);
    return 1;
  }

  std::string probe;
  int prc = run_cmd(
      "ffprobe -hide_banner -v error -count_frames "
      "-show_entries format=format_name:stream=codec_name,nb_read_frames,width,height "
      "-of default=nw=1 job_out.avi 2>&1",
      &probe);
  if (prc != 0 || probe.find("format_name=avi") == std::string::npos ||
      probe.find("codec_name=mpeg4") == std::string::npos ||
      probe.find("nb_read_frames=5") == std::string::npos) {
    std::fprintf(stderr, "FAIL: ffprobe AVI\n%s\n", probe.c_str());
    return 1;
  }
  std::string dec;
  int rc = run_cmd("ffmpeg -hide_banner -v error -i job_out.avi -frames:v 5 -f null - 2>&1", &dec);
  if (rc != 0 || dec.find("Error") != std::string::npos || dec.find("damaged") != std::string::npos) {
    std::fprintf(stderr, "FAIL: ffmpeg AVI\n%s\n", dec.c_str());
    return 1;
  }
  std::printf("OK: job API %u frames, backend=%s, progress=%d\n",
              nframes, xvidgpu_backend_name(), g_progress_calls);

  g_progress_calls = 0;
  // Shorter than the lookahead window, including a B-frame reorder delay.
  job.params.max_bframes = 2;
  job.output_path = "job_quality.avi";
  if (xvidgpu_encode_file_ex(&job, 2u) != -1 ||
      xvidgpu_encode_file_ex(&job, XVIDGPU_MOTION_QUALITY) != 0 ||
      g_progress_calls != (int)nframes) {
    std::fprintf(stderr, "FAIL: file job flags or motion quality\n");
    return 1;
  }
  if (run_cmd("ffmpeg -hide_banner -v error -xerror -i job_quality.avi -f null - 2>&1", &dec)) {
    std::fprintf(stderr, "FAIL: motion quality AVI\n%s\n", dec.c_str());
    return 1;
  }
  // Wrap the queue, then drain both a limited job and a real EOF.
  xvidgpu_job ahead = job;
  ahead.input_path = "job_ahead.yuv";
  ahead.output_path = "job_ahead.avi";
  ahead.params.keyint = 100;
  fp = std::fopen(ahead.input_path, "wb");
  if (!fp) return 1;
  for (int i = 0; i < 8; ++i)
    std::fwrite(yuv.data(), 1, yuv.size(), fp);
  std::fclose(fp);
  for (unsigned limit : {1u, 16u, 17u, 31u, 43u}) {
    ahead.frames = limit;
    const int count = limit > 40 ? 40 : (int)limit;
    g_progress_calls = 0;
    if (xvidgpu_encode_file_ex(&ahead, XVIDGPU_MOTION_QUALITY) != 0 ||
        g_progress_calls != count ||
        run_cmd("ffprobe -v error -select_streams v:0 -count_frames "
                "-show_entries stream=nb_read_frames -of csv=p=0 job_ahead.avi 2>&1",
                &probe) != 0 || probe.substr(0, probe.find_first_of("\r\n")) != std::to_string(count)) {
      std::fprintf(stderr, "FAIL: lookahead limit=%u progress=%d probe=%s\n",
                   limit, g_progress_calls, probe.c_str());
      return 1;
    }
  }
  // Actual container decode and downscale. Reuse the process to cover
  // rebuilding the scale tables and returning to an earlier resolution.
  xvidgpu_job scaled = job;
  scaled.input_path = "job_quality.avi";
  scaled.output_path = "job_scaled.avi";
  scaled.params.fps_num = 0;
  scaled.params.fps_den = 0;
  scaled.params.height = 64;
  for (unsigned width : {96u, 80u, 96u}) {
    scaled.params.width = width;
    g_progress_calls = 0;
    if (xvidgpu_encode_file_ex(&scaled, XVIDGPU_MOTION_QUALITY) != 0 ||
        g_progress_calls != (int)nframes) {
      std::fprintf(stderr, "FAIL: container resize to %ux64, frames=%d\n", width, g_progress_calls);
      return 1;
    }
    if (run_cmd("ffprobe -v error -select_streams v:0 -count_frames "
                "-show_entries stream=width,height,nb_read_frames -of csv=p=0 job_scaled.avi 2>&1",
                &probe) != 0 || probe.find(std::to_string(width) + ",64,5") == std::string::npos) {
      std::fprintf(stderr, "FAIL: resized frame size or count\n%s\n", probe.c_str());
      return 1;
    }
  }
  g_progress_calls = 0;
  job.output_path = "job_stop.avi";
  job.should_stop = stop_after_two;
  const int src = xvidgpu_encode_file_ex(&job, XVIDGPU_MOTION_QUALITY);
  if (src != XVIDGPU_STOPPED) {
    std::fprintf(stderr, "FAIL: stop rc=%d (want %d)\n", src, XVIDGPU_STOPPED);
    return 1;
  }
  if (g_progress_calls != 2) {
    std::fprintf(stderr, "FAIL: stop after %d frames (want 2)\n", g_progress_calls);
    return 1;
  }
  if (FILE *left = std::fopen("job_stop.avi", "rb")) {
    std::fclose(left);
    std::fprintf(stderr, "FAIL: stopped job left job_stop.avi\n");
    return 1;
  }
  std::printf("OK: should_stop ends the job after 2 frames, partial output removed\n");
  // A GUI stop posted on the last progress update must still cancel the job.
  int limit = (int)nframes;
  job.user = &limit;
  job.should_stop = stop_after_last;
  g_progress_calls = 0;
  if (xvidgpu_encode_file(&job) != XVIDGPU_STOPPED || g_progress_calls != limit) {
    std::fprintf(stderr, "FAIL: last-frame cancellation\n");
    return 1;
  }
  if (FILE *left = std::fopen("job_stop.avi", "rb")) {
    std::fclose(left);
    std::fprintf(stderr, "FAIL: last-frame cancellation left an AVI\n");
    return 1;
  }
  limit = 0;
  g_progress_calls = 0;
  if (xvidgpu_encode_file(&job) != XVIDGPU_STOPPED || g_progress_calls != 0) {
    std::fprintf(stderr, "FAIL: cancellation before first frame\n");
    return 1;
  }
  return 0;
}
