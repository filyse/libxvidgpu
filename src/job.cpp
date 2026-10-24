#include "xvidgpu.h"
#include "avi_writer.hpp"
#include "mpeg4_syntax.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>
#include <cctype>
#include <sys/stat.h>
#include <thread>
#include <mutex>
#include <condition_variable>

namespace xvidgpu {
int encode_exchange(xvidgpu_encoder *enc, std::vector<unsigned char> &yuv, xvidgpu_output *out);
}

#ifdef _WIN32
#define XVID_FOPEN fopen
#define XVID_POPEN _popen
#define XVID_PCLOSE _pclose
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#else
#define XVID_FOPEN fopen
#define XVID_POPEN popen
#define XVID_PCLOSE pclose
#include <unistd.h>
#endif

namespace {

void emit_log(const xvidgpu_job *job, const char *line) {
  if (job->log)
    job->log(job->user, line);
}

bool stop_requested(const xvidgpu_job *job) {
  return job->should_stop && job->should_stop(job->user);
}

/* Matroska stores 23.976 as 2997/125 or 23976/1000. VOL and AVI must both be 24000/1001 or
 * MediaInfo prints a second "Original frame rate" line. */
void snap_ntsc_rate(unsigned *num, unsigned *den) {
  xvidgpu::mpeg4_snap_ntsc_rate(num, den);
}

bool starts_with(const char *s, const char *p) {
  return s && std::strncmp(s, p, std::strlen(p)) == 0;
}

int parse_y4m_header(FILE *fp, unsigned *w, unsigned *h, unsigned *fps_n, unsigned *fps_d) {
  char line[512];
  if (!std::fgets(line, sizeof(line), fp))
    return -1;
  if (!starts_with(line, "YUV4MPEG2"))
    return -1;
  *w = *h = 0;
  *fps_n = 25;
  *fps_d = 1;
  for (char *tok = std::strtok(line, " \t\r\n"); tok; tok = std::strtok(nullptr, " \t\r\n")) {
    if (tok[0] == 'W')
      *w = (unsigned)std::atoi(tok + 1);
    else if (tok[0] == 'H')
      *h = (unsigned)std::atoi(tok + 1);
    else if (tok[0] == 'F') {
      unsigned n = 0, d = 1;
      if (std::sscanf(tok + 1, "%u:%u", &n, &d) >= 1) {
        *fps_n = n;
        *fps_d = d ? d : 1;
      }
    }
  }
  return (*w >= 16 && *h >= 16) ? 0 : -1;
}

int read_y4m_frame(FILE *fp, unsigned char *yuv, size_t nbytes) {
  char tag[16];
  if (!std::fgets(tag, sizeof(tag), fp))
    return 1; /* EOF */
  if (!starts_with(tag, "FRAME"))
    return -1;
  size_t n = std::fread(yuv, 1, nbytes, fp);
  return n == nbytes ? 0 : 1;
}

unsigned count_raw_frames(FILE *fp, size_t framesz) {
  const long pos = std::ftell(fp);
  if (pos < 0 || std::fseek(fp, 0, SEEK_END) != 0)
    return 0;
  const long end = std::ftell(fp);
  std::fseek(fp, pos, SEEK_SET);
  if (end <= pos || framesz == 0)
    return 0;
  return (unsigned)((end - pos) / (long)framesz);
}

unsigned count_y4m_frames(FILE *fp, size_t framesz) {
  const long pos = std::ftell(fp);
  unsigned n = 0;
  char tag[16];
  std::vector<unsigned char> skip(framesz);
  while (std::fgets(tag, sizeof(tag), fp)) {
    if (!starts_with(tag, "FRAME"))
      break;
    if (std::fread(skip.data(), 1, framesz, fp) != framesz)
      break;
    n++;
  }
  std::fseek(fp, pos, SEEK_SET);
  return n;
}

const char *file_ext(const char *path) {
  if (!path)
    return "";
  const char *slash = std::strrchr(path, '/');
  const char *bslash = std::strrchr(path, '\\');
  if (bslash > slash)
    slash = bslash;
  const char *dot = std::strrchr(slash ? slash + 1 : path, '.');
  return dot ? dot : "";
}

bool ext_is(const char *path, const char *want) {
  const char *e = file_ext(path);
  if (!e[0] || !want)
    return false;
  while (*e && *want) {
    if (std::tolower((unsigned char)*e) != std::tolower((unsigned char)*want))
      return false;
    e++;
    want++;
  }
  return *e == 0 && *want == 0;
}

bool is_raw_yuv_path(const char *path) {
  return ext_is(path, ".yuv") || ext_is(path, ".i420");
}

std::string quote_cmd(const std::string &s) {
  if (s.find_first_of(" \t") == std::string::npos)
    return s;
  return "\"" + s + "\"";
}

bool file_exists(const char *p) {
#ifdef _WIN32
  return p && _access(p, 0) == 0;
#else
  return p && access(p, F_OK) == 0;
#endif
}

#ifdef _WIN32
std::string module_dir() {
  HMODULE hm = nullptr;
  if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                              GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          reinterpret_cast<LPCSTR>(&module_dir), &hm))
    return {};
  char path[MAX_PATH];
  const DWORD n = GetModuleFileNameA(hm, path, MAX_PATH);
  if (!n || n >= MAX_PATH)
    return {};
  char *slash = std::strrchr(path, '\\');
  if (!slash)
    return {};
  *slash = 0;
  return path;
}
#endif

std::string tool_name(const char *name) {
#ifdef _WIN32
  std::string s = name ? name : "";
  if (s.size() < 4 || s.compare(s.size() - 4, 4, ".exe") != 0)
    s += ".exe";
  return s;
#else
  return name ? name : "";
#endif
}

std::string find_tool(const char *name) {
  const std::string exe = tool_name(name);
#ifdef _WIN32
  const std::string root = module_dir();
  if (!root.empty()) {
    const std::string local[] = {
        root + "\\" + exe,
        root + "\\ffmpeg\\" + exe,
        root + "\\bin\\" + exe,
    };
    for (const auto &p : local) {
      if (file_exists(p.c_str()))
        return p;
    }
  }
#endif
  const char *dirs[] = {
      "C:\\FFmpeg\\bin\\",
      "C:\\ffmpeg\\bin\\",
      nullptr,
  };
  for (int i = 0; dirs[i]; i++) {
    std::string p = std::string(dirs[i]) + exe;
    if (file_exists(p.c_str()))
      return p;
  }
  return exe;
}

unsigned probe_duration_frames(const char *path, unsigned fps_n, unsigned fps_d) {
  if (!fps_d)
    fps_d = 1;
  if (!fps_n)
    fps_n = 25;
  std::string cmd = quote_cmd(find_tool("ffprobe")) +
      " -v error -show_entries format=duration -of default=nk=1:nw=1 " + quote_cmd(path);
#ifdef _WIN32
  cmd = "\"" + cmd + "\"";
#endif
  FILE *fp = XVID_POPEN(cmd.c_str(), "r");
  if (!fp)
    return 0;
  double dur = 0;
  if (std::fscanf(fp, "%lf", &dur) != 1)
    dur = 0;
  XVID_PCLOSE(fp);
  if (dur <= 0)
    return 0;
  return (unsigned)(dur * (double)fps_n / (double)fps_d + 0.5);
}

FILE *popen_ffmpeg(const std::string &cmd) {
#ifdef _WIN32
  const std::string wrapped = "\"" + cmd + "\"";
  FILE *fp = XVID_POPEN(wrapped.c_str(), "rb");
#else
  FILE *fp = XVID_POPEN(cmd.c_str(), "r");
#endif
  if (fp)
    std::setvbuf(fp, nullptr, _IOFBF, 1 << 20);
  return fp;
}

/* gpu: NVDEC + scale_cuda (Video Decode in Task Manager). cpu: libavcodec + lanczos.
 * fps_n==0: do not pass -r, keep the source frame rate. */
bool probe_stream(const char *path, unsigned *w, unsigned *h, unsigned *fps_n, unsigned *fps_d) {
  std::string cmd = quote_cmd(find_tool("ffprobe")) +
      " -v error -select_streams v:0 -show_entries stream=width,height,avg_frame_rate -of csv=p=0 " +
      quote_cmd(path);
#ifdef _WIN32
  cmd = "\"" + cmd + "\"";
#endif
  FILE *fp = XVID_POPEN(cmd.c_str(), "r");
  if (!fp)
    return false;
  char buf[128] = {};
  const bool got = std::fgets(buf, sizeof(buf), fp) != nullptr;
  XVID_PCLOSE(fp);
  if (!got)
    return false;
  unsigned ww = 0, hh = 0, fn = 0, fd = 1;
  if (std::sscanf(buf, "%u,%u,%u/%u", &ww, &hh, &fn, &fd) < 3 || ww < 16 || hh < 16 || !fn)
    return false;
  *w = ww;
  *h = hh;
  *fps_n = fn;
  *fps_d = fd ? fd : 1;
  return true;
}

FILE *open_ffmpeg_y4m(const char *path, unsigned w, unsigned h,
                      unsigned fps_n, unsigned fps_d, bool gpu, bool raw_out) {
  std::string vf;
  std::string hw;
    if (gpu) {
    hw = " -hwaccel cuda -hwaccel_output_format cuda";
    if (w >= 16 && h >= 16)
      vf = "scale_cuda=w=" + std::to_string(w) + ":h=" + std::to_string(h) +
           ":interp_algo=lanczos:format=yuv420p,hwdownload,format=yuv420p,setsar=1";
    else
      vf = "scale_cuda=w=trunc(iw/16)*16:h=trunc(ih/16)*16:interp_algo=lanczos:format=yuv420p,"
           "hwdownload,format=yuv420p,setsar=1";
  } else if (w >= 16 && h >= 16) {
    vf = "scale=" + std::to_string(w) + ":" + std::to_string(h) + ":flags=lanczos,setsar=1";
  } else {
    vf = "scale=trunc(iw/16)*16:trunc(ih/16)*16,setsar=1";
  }
  std::string rate;
  if (fps_n) {
    if (!fps_d)
      fps_d = 1;
    rate = " -r " + std::to_string(fps_n) + "/" + std::to_string(fps_d);
  }
  std::string cmd = quote_cmd(find_tool("ffmpeg")) +
      " -hide_banner -loglevel error -nostdin" + hw + " -i " + quote_cmd(path) +
      " -an -vf \"" + vf + "\"" +
      " -pix_fmt yuv420p" + rate +
      (raw_out ? " -f rawvideo pipe:1" : " -f yuv4mpegpipe pipe:1");
  return popen_ffmpeg(cmd);
}

int run_hidden(const std::string &cmd) {
#ifdef _WIN32
  const std::string wrapped = "\"" + cmd + "\"";
  FILE *fp = XVID_POPEN(wrapped.c_str(), "r");
#else
  FILE *fp = XVID_POPEN(cmd.c_str(), "r");
#endif
  if (!fp)
    return -1;
  char buf[256];
  while (std::fgets(buf, sizeof(buf), fp)) {
  }
  return XVID_PCLOSE(fp);
}

bool source_has_audio(const char *path) {
  std::string cmd = quote_cmd(find_tool("ffprobe")) +
                    " -v error -select_streams a:0 -show_entries stream=index -of csv=p=0 " +
                    quote_cmd(path);
#ifdef _WIN32
  cmd = "\"" + cmd + "\"";
#endif
  FILE *fp = XVID_POPEN(cmd.c_str(), "r");
  if (!fp)
    return false;
  char buf[64] = {};
  const bool ok = std::fgets(buf, sizeof(buf), fp) != nullptr && buf[0] != 0;
  XVID_PCLOSE(fp);
  return ok;
}

std::string sibling_tmp_avi(const char *out) {
  std::string s = out ? out : "out.avi";
  const size_t slash = s.find_last_of("\\/");
  const size_t dot = s.find_last_of('.');
  if (dot != std::string::npos && (slash == std::string::npos || dot > slash))
    return s.substr(0, dot) + ".tmp.avi";
  return s + ".tmp.avi";
}

/* Rewrite avih microseconds/frame and the video strh dwScale/dwRate. ffmpeg's AVI muxer
 * often reduces 24000/1001 to 23976/1000 when it remuxes MP3 into the file. */
bool patch_avi_fps(const char *path, unsigned fps_n, unsigned fps_d) {
  if (!path || !fps_n || !fps_d)
    return false;
  FILE *fp = XVID_FOPEN(path, "rb+");
  if (!fp)
    return false;
  unsigned char buf[65536];
  const size_t n = std::fread(buf, 1, sizeof(buf), fp);
  if (n < 64) {
    std::fclose(fp);
    return false;
  }
  auto wu32 = [&](size_t o, unsigned v) {
    buf[o] = (unsigned char)(v);
    buf[o + 1] = (unsigned char)(v >> 8);
    buf[o + 2] = (unsigned char)(v >> 16);
    buf[o + 3] = (unsigned char)(v >> 24);
  };
  const unsigned us = (unsigned)((1000000ull * fps_d) / fps_n);
  bool patched = false;
  size_t end = 0;
  for (size_t i = 0; i + 40 < n; i++) {
    if (std::memcmp(&buf[i], "avih", 4) == 0) {
      wu32(i + 8, us);
      if (end < i + 12)
        end = i + 12;
      patched = true;
    }
    if (std::memcmp(&buf[i], "strh", 4) == 0 && std::memcmp(&buf[i + 8], "vids", 4) == 0) {
      wu32(i + 8 + 20, fps_d);
      wu32(i + 8 + 24, fps_n);
      if (end < i + 36)
        end = i + 36;
      patched = true;
      break;
    }
  }
  if (patched) {
    std::rewind(fp);
    std::fwrite(buf, 1, end ? end : n, fp);
  }
  std::fclose(fp);
  return patched;
}

/* Video is stream-copied: the bitstream stays ours. bitexact + ISFT so the container says
 * xvidgpu, not Lavf (MediaInfo "Writing application"). */
bool mux_mp3_192(const char *video, const char *source, const char *out,
                 unsigned fps_n, unsigned fps_d) {
  const std::string ff = quote_cmd(find_tool("ffmpeg"));
  const std::string head = " -y -hide_banner -loglevel error -i " + quote_cmd(video) +
                           " -i " + quote_cmd(source) +
                           " -map 0:v:0 -map 1:a:0 -c:v copy";
  const std::string tail = " -fflags +bitexact -metadata ISFT=\"xvidgpu " +
                           std::string(xvidgpu_version()) + "\" -shortest " + quote_cmd(out);
  bool ok = run_hidden(ff + head + " -c:a libmp3lame -b:a 192k -ac 2 -ar 48000" + tail) == 0 &&
            file_exists(out);
  if (!ok)
    ok = run_hidden(ff + head + " -c:a copy" + tail) == 0 && file_exists(out);
  if (ok && fps_n && fps_d)
    patch_avi_fps(out, fps_n, fps_d);
  return ok;
}

unsigned long long file_size_bytes(const char *path) {
#ifdef _WIN32
  struct _stat64 st {};
  if (!path || _stat64(path, &st) != 0)
    return 0;
  return (unsigned long long)st.st_size;
#else
  struct stat st {};
  if (!path || stat(path, &st) != 0)
    return 0;
  return (unsigned long long)st.st_size;
#endif
}

std::string fmt_eta(double sec) {
  if (sec < 0) sec = 0;
  int t = (int)(sec + 0.5);
  int h = t / 3600, m = (t % 3600) / 60, s = t % 60;
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%d:%02d:%02d", h, m, s);
  return buf;
}

}  // namespace

extern "C" {

int xvidgpu_encode_file(const xvidgpu_job *job) {
  if (!job || !job->input_path || !job->output_path)
    return -1;

  FILE *in = nullptr;
  bool pipe_in = false;
  bool y4m = false;
  FILE *out = nullptr;
  xvidgpu::AviWriter avi;
  const bool want_avi = xvidgpu::output_is_avi(job->output_path);
  auto close_in = [&]() {
    if (!in)
      return;
    if (pipe_in)
      XVID_PCLOSE(in);
    else
      std::fclose(in);
    in = nullptr;
  };

  xvidgpu_params p = job->params;
  const bool user_fps = p.fps_num != 0;
  if (user_fps && !p.fps_den)
    p.fps_den = 1;

  in = XVID_FOPEN(job->input_path, "rb");
  if (!in)
    return -2;

  char peek[16] = {};
  const size_t npeek = std::fread(peek, 1, 9, in);
  if (npeek == 9 && std::memcmp(peek, "YUV4MPEG2", 9) == 0) {
    std::rewind(in);
    unsigned w = 0, h = 0, fn = 25, fd = 1;
    if (parse_y4m_header(in, &w, &h, &fn, &fd) != 0) {
      close_in();
      return -4;
    }
    p.width = w;
    p.height = h;
    p.fps_num = fn;
    p.fps_den = fd ? fd : 1;
    y4m = true;
  } else if (is_raw_yuv_path(job->input_path)) {
    std::rewind(in);
    if (!p.fps_num) {
      p.fps_num = 25;
      p.fps_den = 1;
    }
  } else {
    /* MKV/MP4/AVI/etc: decode with ffmpeg. Never treat a container as raw I420. */
    std::fclose(in);
    in = nullptr;
    emit_log(job, "input is a container — decoding via ffmpeg (I420 / Y4M pipe)");
    const bool want_nvdec = std::getenv("XVIDGPU_CPU_DECODE") == nullptr;
    pipe_in = true;
    unsigned w = 0, h = 0, fn = 25, fd = 1;
    bool raw = false;
    if ((p.width == 0 || (p.width % 16) == 0) && (p.height == 0 || (p.height % 16) == 0) &&
        probe_stream(job->input_path, &w, &h, &fn, &fd) && (w % 16) == 0 && (h % 16) == 0 &&
        (p.width == 0 || p.width == w) && (p.height == 0 || p.height == h)) {
      in = open_ffmpeg_y4m(job->input_path, w, h, 0, 0, want_nvdec, true);
      if (in) {
        raw = true;
        p.width = w;
        p.height = h;
        p.fps_num = fn;
        p.fps_den = fd ? fd : 1;
        y4m = false;
        emit_log(job, want_nvdec ? "decode: NVDEC + scale_cuda, raw I420 pipe"
                                 : "decode: CPU ffmpeg, raw I420 pipe");
      }
    }
    bool nvdec = false;
    if (raw) {
      /* size and rate already came from the probe */
    } else {
    if (want_nvdec) {
      in = open_ffmpeg_y4m(job->input_path, p.width, p.height,
                             user_fps ? p.fps_num : 0, user_fps ? p.fps_den : 0, true, false);
      if (in && parse_y4m_header(in, &w, &h, &fn, &fd) == 0)
        nvdec = true;
      else
        close_in();
    }
    if (!nvdec) {
      in = open_ffmpeg_y4m(job->input_path, p.width, p.height,
                             user_fps ? p.fps_num : 0, user_fps ? p.fps_den : 0, false, false);
      if (!in) {
        emit_log(job, "ffmpeg not found or failed to start. Need Y4M/YUV or ffmpeg in PATH.");
        return -12;
      }
      if (parse_y4m_header(in, &w, &h, &fn, &fd) != 0) {
        emit_log(job, "ffmpeg did not produce Y4M. Is this a video file?");
        close_in();
        return -4;
      }
      emit_log(job, "decode: CPU ffmpeg (libavcodec + lanczos)");
    } else {
      emit_log(job, "decode: NVDEC + scale_cuda (Video Decode), encode stays CUDA ME not NVENC");
    }
    p.width = w;
    p.height = h;
    p.fps_num = fn;
    p.fps_den = fd ? fd : 1;
    y4m = true;
    }
  }

  snap_ntsc_rate(&p.fps_num, &p.fps_den);

  if (p.width < 16 || p.height < 16 || (p.width % 16) || (p.height % 16)) {
    close_in();
    if (out)
      std::fclose(out);
    return -5;
  }

  if (!want_avi) {
    out = XVID_FOPEN(job->output_path, "wb");
    if (!out) {
      close_in();
      return -3;
    }
  }

  const bool want_audio = want_avi && pipe_in &&
                          std::getenv("XVIDGPU_NO_AUDIO") == nullptr &&
                          source_has_audio(job->input_path);
  std::string tmp_video;
  const char *avi_path = job->output_path;
  if (want_audio) {
    tmp_video = sibling_tmp_avi(job->output_path);
    avi_path = tmp_video.c_str();
    emit_log(job, "audio: after video, ffmpeg muxes MP3 192 kbps 48 kHz; video is stream-copied");
  }

  if (want_avi && !avi.open(avi_path, p.width, p.height, p.fps_num, p.fps_den)) {
    close_in();
    return -3;
  }

  xvidgpu_encoder *enc = xvidgpu_encoder_create(&p);
  if (!enc) {
    close_in();
    if (out)
      std::fclose(out);
    return -6;
  }

  const size_t ysz = (size_t)p.width * p.height;
  const size_t uvsz = ysz / 4;
  const size_t framesz = ysz + 2 * uvsz;
  std::vector<unsigned char> yuv(framesz), yuv_next(framesz);
  auto read_into = [&](unsigned char *dst) -> int {
    if (y4m)
      return read_y4m_frame(in, dst, framesz);
    const size_t n = std::fread(dst, 1, framesz, in);
    return n == framesz ? 0 : 1;
  };

  char line[256];
  std::snprintf(line, sizeof(line),
                "xvidgpuC %s | MPEG-4 Part 2 (XviD) | %ux%u %.2ffps | %u kbps | %s | backend=%s | cpu-threads=%d",
                xvidgpu_version(), p.width, p.height,
                (double)p.fps_num / (double)p.fps_den,
                p.bitrate_kbps, want_avi ? "AVI" : "m4v", xvidgpu_backend_name(),
                xvidgpu_encoder_threads(enc));
  emit_log(job, line);
  std::snprintf(line, sizeof(line),
                "video encoder: libxvidgpu %s (own MPEG-4 Part 2 encoder, ME on %s). "
                "ffmpeg only decodes the input and muxes audio.",
                xvidgpu_version(), std::strcmp(xvidgpu_backend_name(), "cuda") ? "CPU" : "CUDA");
  emit_log(job, line);

  unsigned total = job->frames;
  if (total == 0 && !pipe_in)
    total = y4m ? count_y4m_frames(in, framesz) : count_raw_frames(in, framesz);
  if (total == 0 && pipe_in)
    total = probe_duration_frames(job->input_path, p.fps_num, p.fps_den);
  if (want_avi && total)
    avi.reserve_frames(total);
  unsigned long long bytes_out = 0;
  unsigned encoded = 0;
  const auto t0 = std::chrono::steady_clock::now();

  int rd = read_into(yuv.data());
  if (rd > 0) {
    xvidgpu_encoder_destroy(enc);
    close_in();
    if (out)
      std::fclose(out);
    return -10;
  }
  if (rd < 0) {
    xvidgpu_encoder_destroy(enc);
    close_in();
    if (out)
      std::fclose(out);
    return -7;
  }

  struct Ahead {
    std::mutex mu;
    std::condition_variable cv;
    std::vector<unsigned char> slot[4];
    int n = 0;
    int r = 0;
    int w = 0;
    bool quit = false;
    bool eof = false;
    int eof_rd = 1;
  } ahead;
  for (auto &s : ahead.slot)
    s.resize(framesz);
  std::thread pre([&] {
    for (;;) {
      int idx = 0;
      {
        std::unique_lock<std::mutex> lk(ahead.mu);
        ahead.cv.wait(lk, [&] { return ahead.quit || ahead.n < 4; });
        if (ahead.quit)
          return;
        idx = ahead.w;
      }
      const int rd = read_into(ahead.slot[idx].data());
      std::lock_guard<std::mutex> lk(ahead.mu);
      if (rd != 0) {
        ahead.eof = true;
        ahead.eof_rd = rd;
        ahead.cv.notify_all();
        return;
      }
      if (rd == 0) {
        xvidgpu_frame hf = {};
        hf.y = ahead.slot[idx].data();
        hf.u = hf.y + ysz;
        hf.v = hf.u + uvsz;
        hf.stride_y = (int)p.width;
        hf.stride_u = (int)(p.width / 2);
        hf.stride_v = hf.stride_u;
        xvidgpu_hint_next_frame(enc, &hf);
      }
      ahead.w = (ahead.w + 1) % 4;
      ahead.n++;
      ahead.cv.notify_all();
    }
  });
  int pre_rd = 1;
  auto take_next = [&]() -> bool {
    std::unique_lock<std::mutex> lk(ahead.mu);
    ahead.cv.wait(lk, [&] { return ahead.n > 0 || ahead.eof || ahead.quit; });
    if (ahead.n == 0) {
      pre_rd = ahead.eof_rd;
      return false;
    }
    const int idx = ahead.r;
    ahead.r = (ahead.r + 1) % 4;
    ahead.n--;
    yuv.swap(ahead.slot[idx]);
    lk.unlock();
    pre_rd = 0;
    ahead.cv.notify_all();
    return true;
  };
  auto stop_pre = [&]() {
    {
      std::lock_guard<std::mutex> lk(ahead.mu);
      ahead.quit = true;
    }
    ahead.cv.notify_all();
    if (pre.joinable())
      pre.join();
  };

  bool stopped = false;
  for (;;) {
    if (total && encoded >= total)
      break;
    if (stop_requested(job)) {
      stopped = true;
      break;
    }

    xvidgpu_output chunk = {};
    if (xvidgpu::encode_exchange(enc, yuv, &chunk) != 0) {
      stop_pre();
      xvidgpu_encoder_destroy(enc);
      close_in();
      if (out) std::fclose(out);
      return -8;
    }
    if (chunk.data && chunk.size) {
      if (want_avi) {
        if (!avi.write_sample(chunk.data, chunk.size, chunk.keyframe)) {
          stop_pre();
          xvidgpu_encoder_destroy(enc);
          close_in();
          return -9;
        }
      } else if (std::fwrite(chunk.data, 1, chunk.size, out) != chunk.size) {
        stop_pre();
        xvidgpu_encoder_destroy(enc);
        close_in();
        std::fclose(out);
        return -9;
      }
      bytes_out += chunk.size;
    }
    encoded++;

    const auto now = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(now - t0).count();
    const double fps = (elapsed > 1e-6) ? (encoded / elapsed) : 0.0;
    const unsigned denom = total ? total : encoded;
    const double percent = total ? (100.0 * encoded / (double)total) : 0.0;
    const double eta = (total && encoded && fps > 0.0)
                           ? (double)(total - encoded) / fps
                           : 0.0;

    if (job->progress)
      job->progress(job->user, percent, encoded, denom, fps, eta, bytes_out);

    const bool log_line = (encoded == 1) || (total && encoded == total) || ((encoded % 10) == 0);
    if (log_line) {
      std::snprintf(line, sizeof(line),
                    "[%5.1f%%] %u/%u frames: %.2f fps, remaining %s, %.2f MB",
                    percent, encoded, denom, fps, fmt_eta(eta).c_str(),
                    bytes_out / (1024.0 * 1024.0));
      emit_log(job, line);
    }

    if (total && encoded >= total)
      break;
    if (!take_next())
      break;
    if (pre_rd < 0) {
      stop_pre();
      xvidgpu_encoder_destroy(enc);
      close_in();
      if (out) std::fclose(out);
      return -7;
    }
  }
  stop_pre();

  if (stopped) {
    xvidgpu_encoder_destroy(enc);
    close_in();
    if (out) std::fclose(out);
    if (want_avi)
      avi.close();
    std::remove(avi_path);
    if (avi_path != job->output_path)
      std::remove(job->output_path);
    std::snprintf(line, sizeof(line), "stopped by user after %u frames, partial output removed",
                  encoded);
    emit_log(job, line);
    return XVIDGPU_STOPPED;
  }

  for (;;) {
    xvidgpu_output tail = {};
    if (xvidgpu_flush(enc, &tail) != 0)
      break;
    if (!tail.data || !tail.size)
      break;
    if (want_avi)
      avi.write_sample(tail.data, tail.size, tail.keyframe);
    else
      std::fwrite(tail.data, 1, tail.size, out);
    bytes_out += tail.size;
  }
  xvidgpu_encoder_destroy(enc);
  close_in();
  if (out) std::fclose(out);
  if (want_avi && !avi.close())
    return -11;

  if (encoded == 0)
    return -10;

  if (want_audio && stop_requested(job)) {
    std::remove(tmp_video.c_str());
    emit_log(job, "stopped by user before audio mux, partial output removed");
    return XVIDGPU_STOPPED;
  }
  if (want_audio) {
    if (mux_mp3_192(tmp_video.c_str(), job->input_path, job->output_path, p.fps_num, p.fps_den)) {
      std::remove(tmp_video.c_str());
      const unsigned long long total = file_size_bytes(job->output_path);
      if (total)
        bytes_out = total;
      emit_log(job, "audio: muxed MP3 192 kbps 48 kHz");
    } else {
      emit_log(job, "audio mux failed — leaving video-only AVI");
      std::remove(job->output_path);
      std::rename(tmp_video.c_str(), job->output_path);
    }
  }

  const auto now = std::chrono::steady_clock::now();
  const double elapsed = std::chrono::duration<double>(now - t0).count();
  std::snprintf(line, sizeof(line),
                "encoded %u frames, %llu bytes, %.2f fps, %.2f MB",
                encoded, (unsigned long long)bytes_out,
                (elapsed > 1e-6) ? encoded / elapsed : 0.0,
                bytes_out / (1024.0 * 1024.0));
  emit_log(job, line);
  return 0;
}

}  // extern "C"
