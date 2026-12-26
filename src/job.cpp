#include "xvidgpu.h"
#include "avi_writer.hpp"
#include "mpeg4_syntax.hpp"
#ifdef XVIDGPU_LAVC
#include "lavc_source.hpp"
#endif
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
#include <atomic>
#include <memory>
#include <cstddef>

namespace xvidgpu {
unsigned char *reserve_scaled_frames(xvidgpu_encoder *enc, size_t bytes);
int prefetch_motion(xvidgpu_encoder *enc, const unsigned char *y);
int encode_exchange(xvidgpu_encoder *enc, std::vector<unsigned char> &yuv, int motion, int future,
                    std::shared_ptr<unsigned char> device, xvidgpu_output *out);
bool pin_frame(xvidgpu_encoder *enc, void *p, size_t n);
bool warm_pic_pool(xvidgpu_encoder *enc, bool pin);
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
#include <fcntl.h>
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

struct SourceProbe {
  double duration = 0;
  unsigned width = 0;
  unsigned height = 0;
  bool audio = false;
};

/* One process for duration, source dimensions, and "is there an audio stream". */
SourceProbe probe_source(const char *path) {
  SourceProbe r;
  std::string cmd = quote_cmd(find_tool("ffprobe")) +
      " -v error -show_entries format=duration:stream=codec_type,width,height"
      " -of default=noprint_wrappers=1 " + quote_cmd(path);
#ifdef _WIN32
  cmd = "\"" + cmd + "\"";
#endif
  FILE *fp = XVID_POPEN(cmd.c_str(), "r");
  if (!fp)
    return r;
  char line[256];
  while (std::fgets(line, sizeof(line), fp)) {
    if (std::strncmp(line, "codec_type=audio", 16) == 0) {
      r.audio = true;
    } else if (std::strncmp(line, "width=", 6) == 0) {
      const unsigned v = (unsigned)std::strtoul(line + 6, nullptr, 10);
      if (v > r.width)
        r.width = v;
    } else if (std::strncmp(line, "height=", 7) == 0) {
      const unsigned v = (unsigned)std::strtoul(line + 7, nullptr, 10);
      if (v > r.height)
        r.height = v;
    } else if (std::strncmp(line, "duration=", 9) == 0) {
      char *end = nullptr;
      const double d = std::strtod(line + 9, &end);
      if (end != line + 9 && d > 0)
        r.duration = d;
    }
  }
  XVID_PCLOSE(fp);
  return r;
}

/* MPEG-1 Layer III frame size. 0 = need more bytes, -1 = not a header. */
int mp3_frame_bytes(const unsigned char *h, size_t avail) {
  if (avail < 4)
    return 0;
  if (h[0] != 0xFF || (h[1] & 0xE0) != 0xE0)
    return -1;
  const int ver = (h[1] >> 3) & 3;
  const int layer = (h[1] >> 1) & 3;
  const int br = (h[2] >> 4) & 15;
  const int sr = (h[2] >> 2) & 3;
  const int pad = (h[2] >> 1) & 1;
  if (ver != 3 || layer != 1 || br == 0 || br == 15 || sr == 3)
    return -1;
  static const int kBr[16] = {0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0};
  static const int kSr[4] = {44100, 48000, 32000, 0};
  const int bitrate = kBr[br] * 1000;
  const int rate = kSr[sr];
  if (!bitrate || !rate)
    return -1;
  const int n = 144 * bitrate / rate + pad;
  if (n < 4)
    return -1;
  if ((size_t)n > avail)
    return 0;
  return n;
}

#ifdef _WIN32
FILE *popen_ffmpeg_win(const std::string &cmd, HANDLE *out_proc) {
  *out_proc = nullptr;
  std::vector<char> line(cmd.begin(), cmd.end());
  line.push_back('\0');
  SECURITY_ATTRIBUTES sa;
  sa.nLength = sizeof(sa);
  sa.lpSecurityDescriptor = nullptr;
  sa.bInheritHandle = TRUE;
  HANDLE nul = CreateFileA("NUL", GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
  HANDLE rd = nullptr, wr = nullptr;
  /* 8 MB pipe (~18 Y4M frames at 720x400) so NVDEC does not stall on 4 KB _popen chunks. */
  if (nul == INVALID_HANDLE_VALUE || !CreatePipe(&rd, &wr, &sa, 8 << 20)) {
    if (nul != INVALID_HANDLE_VALUE)
      CloseHandle(nul);
    if (rd)
      CloseHandle(rd);
    if (wr)
      CloseHandle(wr);
    return nullptr;
  }
  SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
  STARTUPINFOA si;
  std::memset(&si, 0, sizeof(si));
  si.cb = sizeof(si);
  si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
  si.wShowWindow = SW_HIDE;
  si.hStdInput = nul;
  si.hStdOutput = wr;
  si.hStdError = nul;
  PROCESS_INFORMATION pi;
  std::memset(&pi, 0, sizeof(pi));
  if (!CreateProcessA(nullptr, line.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr,
                      nullptr, &si, &pi)) {
    CloseHandle(nul);
    CloseHandle(rd);
    CloseHandle(wr);
    return nullptr;
  }
  CloseHandle(pi.hThread);
  CloseHandle(wr);
  CloseHandle(nul);
  const int fd = _open_osfhandle((intptr_t)rd, _O_RDONLY | _O_BINARY);
  if (fd < 0) {
    CloseHandle(rd);
    TerminateProcess(pi.hProcess, 1);
    CloseHandle(pi.hProcess);
    return nullptr;
  }
  FILE *fp = _fdopen(fd, "rb");
  if (!fp) {
    _close(fd);
    TerminateProcess(pi.hProcess, 1);
    CloseHandle(pi.hProcess);
    return nullptr;
  }
  std::setvbuf(fp, nullptr, _IOFBF, 1 << 20);
  *out_proc = pi.hProcess;
  return fp;
}
#endif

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

/* gpu: NVDEC + scale_cuda bilinear + light 3x3 inverse-tent luma sharpen when shrinking.
 * scale_cuda bicubic/lanczos are a fixed 4x4 tap: shrinking 1080p aliases into stairs.
 * bilinear anti-aliases diagonals cleanly; 3x3 unsharp (0.22) restores Lanczos passband MTF.
 * cpu: libavcodec + swscale lanczos. fps_n==0: keep source frame rate. */
FILE *open_ffmpeg_y4m(const char *path, unsigned w, unsigned h,
                      unsigned fps_n, unsigned fps_d, bool gpu, bool downscale
#ifdef _WIN32
                      , HANDLE *out_proc
#endif
                      ) {
  std::string vf;
  std::string hw;
  const bool sharp = downscale && std::getenv("XVIDGPU_NO_SHARP") == nullptr;
  const char *post = sharp ? ",unsharp=3:3:0.18:3:3:0.0,setsar=1" : ",setsar=1";
  if (gpu) {
    hw = " -hwaccel cuda -hwaccel_output_format cuda";
    if (w >= 16 && h >= 16)
      vf = "scale_cuda=w=" + std::to_string(w) + ":h=" + std::to_string(h) +
           ":interp_algo=bilinear:format=yuv420p,hwdownload,format=yuv420p" + post;
    else
      vf = "scale_cuda=w=trunc(iw/16)*16:h=trunc(ih/16)*16:interp_algo=bilinear:format=yuv420p,"
           "hwdownload,format=yuv420p,setsar=1";
  } else if (w >= 16 && h >= 16) {
    vf = "scale=" + std::to_string(w) + ":h=" + std::to_string(h) + ":flags=lanczos,setsar=1";
  } else {
    vf = "scale=trunc(iw/16)*16:trunc(ih/16)*16:flags=lanczos,setsar=1";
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
      " -f yuv4mpegpipe pipe:1";
#ifdef _WIN32
  if (out_proc)
    return popen_ffmpeg_win(cmd, out_proc);
#endif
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

/* libmp3lame runs while video encodes. Frames are pulled into the AVI as 01wb chunks. */
struct AudioPump {
  ~AudioPump() { shutdown(); }

  bool start(const char *source) {
#ifdef _WIN32
    if (!source)
      return false;
    data_.reserve(1 << 20);
    lens_.reserve(4096);
    /* Single-thread demux/decode + below-normal priority so lame runs on cores left idle
     * by GPU waits and VLC, instead of stalling 16-thread OpenMP barriers. */
    std::string cmd = quote_cmd(find_tool("ffmpeg")) +
        " -hide_banner -loglevel error -nostdin -threads 1 -i " + quote_cmd(source) +
        " -vn -threads 1 -c:a libmp3lame -b:a 192k -ac 2 -ar 48000 -write_xing 0 -id3v2_version 0 -f mp3 pipe:1";
    std::vector<char> line(cmd.begin(), cmd.end());
    line.push_back('\0');
    SECURITY_ATTRIBUTES sa;
    sa.nLength = sizeof(sa);
    sa.lpSecurityDescriptor = nullptr;
    sa.bInheritHandle = TRUE;
    HANDLE nul = CreateFileA("NUL", GENERIC_READ | GENERIC_WRITE,
                             FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    HANDLE rd = nullptr, wr = nullptr;
    if (nul == INVALID_HANDLE_VALUE || !CreatePipe(&rd, &wr, &sa, 1 << 20)) {
      if (nul != INVALID_HANDLE_VALUE)
        CloseHandle(nul);
      if (rd)
        CloseHandle(rd);
      if (wr)
        CloseHandle(wr);
      return false;
    }
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFOA si;
    std::memset(&si, 0, sizeof(si));
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    si.hStdInput = nul;
    si.hStdOutput = wr;
    si.hStdError = nul;
    PROCESS_INFORMATION pi;
    std::memset(&pi, 0, sizeof(pi));
    if (!CreateProcessA(nullptr, line.data(), nullptr, nullptr, TRUE,
                        CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS, nullptr, nullptr, &si,
                        &pi)) {
      CloseHandle(nul);
      CloseHandle(rd);
      CloseHandle(wr);
      return false;
    }
    CloseHandle(pi.hThread);
    CloseHandle(wr);
    CloseHandle(nul);
    proc_ = pi.hProcess;
    read_ = rd;
    th_ = std::thread([this] {
      read_loop();
      finished_.store(true, std::memory_order_release);
    });
    return true;
#else
    (void)source;
    return false;
#endif
  }

  bool join_natural(const xvidgpu_job *job) {
    // The final MP3 packets can lag the last video frame by several seconds.
    while (job->should_stop && !finished_.load(std::memory_order_acquire)) {
      if (stop_requested(job))
        return false;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    natural_ = true;
    if (th_.joinable())
      th_.join();
    return !stop_requested(job);
  }

  bool failed() const { return failed_.load(std::memory_order_relaxed); }
  int written() const { return written_; }

  int drain(xvidgpu::AviWriter &avi, unsigned video_frames, unsigned fps_n, unsigned fps_d,
            bool all) {
    if (!fps_n)
      fps_n = 25;
    if (!fps_d)
      fps_d = 1;
    int n = 0;
    unsigned char fr[2048];
    for (;;) {
      if (!all) {
        const unsigned long long j = (unsigned long long)written_;
        const unsigned long long rhs =
            (video_frames * (unsigned long long)fps_d + 2ull * fps_n) * 48000ull;
        if (j * 1152ull * fps_n > rhs)
          break;
      }
      const unsigned short len = pop(fr);
      if (!len)
        break;
      if (!avi.write_audio(fr, (unsigned)len)) {
        failed_.store(true, std::memory_order_relaxed);
        break;
      }
      written_++;
      n++;
    }
    return n;
  }

#ifdef XVIDGPU_LAVC
  bool start_inproc(const char *source) {
    if (!source || !xvidgpu::lavc_mp3_encoder_ok())
      return false;
    cancel_.store(false, std::memory_order_relaxed);
    failed_.store(false, std::memory_order_relaxed);
    std::string src(source);
    th_ = std::thread([this, src] {
      const int rc = xvidgpu::lavc_write_mp3(
          src.c_str(),
          [](const unsigned char *p, unsigned n, void *u) {
            static_cast<AudioPump *>(u)->push_mp3(p, n);
          },
          [](void *u) {
            return static_cast<AudioPump *>(u)->cancel_.load(std::memory_order_relaxed);
          },
          this);
      if (rc < 0)
        failed_.store(true, std::memory_order_relaxed);
      finished_.store(true, std::memory_order_release);
    });
    return true;
  }
#endif

  void push_mp3(const unsigned char *p, unsigned n) {
    if (!p || n == 0 || n > 2048)
      return;
    const unsigned short len = (unsigned short)n;
    push_chunk(p, &len, 1, n);
  }

  void shutdown() {
    cancel_.store(true, std::memory_order_relaxed);
#ifdef _WIN32
    if (!natural_ && proc_)
      TerminateProcess(proc_, 1);
#endif
    if (th_.joinable())
      th_.join();
#ifdef _WIN32
    if (read_)
      CloseHandle(read_);
    if (proc_)
      CloseHandle(proc_);
    read_ = nullptr;
    proc_ = nullptr;
#endif
  }

 private:
  unsigned short pop(unsigned char (&out)[2048]) {
    std::lock_guard<std::mutex> lk(mu_);
    if (idx_r_ >= lens_.size())
      return 0;
    const unsigned short len = lens_[idx_r_++];
    if (len > sizeof(out) || byte_r_ + len > data_.size())
      return 0;
    std::memcpy(out, data_.data() + byte_r_, len);
    byte_r_ += len;
    if (idx_r_ >= 1024 && idx_r_ * 2 >= lens_.size()) {
      lens_.erase(lens_.begin(), lens_.begin() + (std::ptrdiff_t)idx_r_);
      data_.erase(data_.begin(), data_.begin() + (std::ptrdiff_t)byte_r_);
      idx_r_ = 0;
      byte_r_ = 0;
    }
    return len;
  }

  void push_chunk(const unsigned char *base, const unsigned short *flens, size_t count,
                  size_t total_bytes) {
    if (!count)
      return;
    std::lock_guard<std::mutex> lk(mu_);
    data_.insert(data_.end(), base, base + total_bytes);
    lens_.insert(lens_.end(), flens, flens + count);
  }

  void read_loop() {
#ifdef _WIN32
    std::vector<unsigned char> buf;
    buf.reserve(1 << 16);
    unsigned char tmp[16384];
    unsigned short batch_len[128];
    for (;;) {
      DWORD n = 0;
      if (!ReadFile(read_, tmp, sizeof(tmp), &n, nullptr) || n == 0)
        break;
      buf.insert(buf.end(), tmp, tmp + n);
      size_t i = 0;
      size_t run_start = 0, run_bytes = 0, run_n = 0;
      auto flush_run = [&]() {
        if (run_n) {
          push_chunk(buf.data() + run_start, batch_len, run_n, run_bytes);
          run_n = 0;
          run_bytes = 0;
        }
      };
      while (buf.size() - i >= 4) {
        if (buf[i] == 'I' && buf[i + 1] == 'D' && buf[i + 2] == '3') {
          flush_run();
          if (buf.size() - i < 10)
            break;
          const int sz = ((buf[i + 6] & 0x7f) << 21) | ((buf[i + 7] & 0x7f) << 14) |
                         ((buf[i + 8] & 0x7f) << 7) | (buf[i + 9] & 0x7f);
          if (buf.size() - i < (size_t)10 + (size_t)sz)
            break;
          i += 10 + (size_t)sz;
          continue;
        }
        const int fl = mp3_frame_bytes(buf.data() + i, buf.size() - i);
        if (fl == 0)
          break;
        if (fl < 0 || fl > 2048) {
          flush_run();
          i++;
          continue;
        }
        if (run_n == 0)
          run_start = i;
        batch_len[run_n++] = (unsigned short)fl;
        run_bytes += (size_t)fl;
        i += (size_t)fl;
        if (run_n == 128)
          flush_run();
      }
      flush_run();
      if (i)
        buf.erase(buf.begin(), buf.begin() + (std::ptrdiff_t)i);
    }
    DWORD code = 1;
    if (proc_ && WaitForSingleObject(proc_, 10000) == WAIT_OBJECT_0)
      GetExitCodeProcess(proc_, &code);
    if (code != 0) {
      std::lock_guard<std::mutex> lk(mu_);
      if (lens_.empty())
        failed_.store(true, std::memory_order_relaxed);
    }
#endif
  }

  std::mutex mu_;
  std::vector<unsigned char> data_;
  std::vector<unsigned short> lens_;
  size_t byte_r_ = 0;
  size_t idx_r_ = 0;
  std::thread th_;
  std::atomic<bool> failed_{false};
  std::atomic<bool> cancel_{false}, finished_{false};
  bool natural_ = false;
  int written_ = 0;
#ifdef _WIN32
  HANDLE read_ = nullptr;
  HANDLE proc_ = nullptr;
#endif
};

}  // namespace

extern "C" {

int xvidgpu_encode_file(const xvidgpu_job *job) {
  return xvidgpu_encode_file_ex(job, 0);
}

int xvidgpu_encode_file_ex(const xvidgpu_job *job, unsigned flags) {
  if (flags & ~XVIDGPU_MOTION_QUALITY)
    return -1;
  if (!job || !job->input_path || !job->output_path)
    return -1;
  if (stop_requested(job))
    return XVIDGPU_STOPPED;

  FILE *in = nullptr;
#ifdef XVIDGPU_LAVC
  /* Addresses remain stable through shutdown, even for queued/abandoned GOPs. */
  std::vector<std::vector<unsigned char>> scale_slots;
  xvidgpu::LavcSource lavc;
  bool lavc_on = false;
#else
  const bool lavc_on = false;
#endif
#ifdef _WIN32
  HANDLE video_proc = nullptr;
#endif
  bool pipe_in = false;
  bool y4m = false;
  FILE *out = nullptr;
  xvidgpu::AviWriter avi;
  AudioPump audio;
  const bool want_avi = xvidgpu::output_is_avi(job->output_path);
  auto kill_video_proc = [&]() {
#ifdef _WIN32
    if (video_proc)
      TerminateProcess(video_proc, 1);
#endif
  };
  auto close_in = [&]() {
    if (!in)
      return;
#ifdef _WIN32
    if (video_proc) {
      std::fclose(in);
      WaitForSingleObject(video_proc, 2000);
      CloseHandle(video_proc);
      video_proc = nullptr;
      in = nullptr;
      return;
    }
#endif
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
  SourceProbe probed;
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
    /* MKV/MP4/AVI/etc.: decode in-process via libavformat/libavcodec when built
     * with FFmpeg (unless XVIDGPU_FFMPEG_PIPE=1 or a custom CFR resample is set). */
    std::fclose(in);
    in = nullptr;
#ifdef XVIDGPU_LAVC
    if (!user_fps && std::getenv("XVIDGPU_FFMPEG_PIPE") == nullptr) {
      const bool allow_cuda = std::getenv("XVIDGPU_CPU_DECODE") == nullptr;
      const bool hybrid = allow_cuda && std::getenv("XVIDGPU_NO_HYBRID") == nullptr;
      if (lavc.open(job->input_path, p.width, p.height, allow_cuda, hybrid,
                    (flags & XVIDGPU_MOTION_QUALITY) != 0)) {
        lavc_on = true;
        pipe_in = true;
        probed.audio = lavc.info().audio;
        probed.duration = lavc.info().duration;
        p.width = lavc.info().width;
        p.height = lavc.info().height;
        p.fps_num = lavc.info().fps_num;
        p.fps_den = lavc.info().fps_den ? lavc.info().fps_den : 1;
        y4m = false;
        emit_log(job, lavc.log_line());
      }
    }
#endif
    if (!lavc_on) {
    emit_log(job, "input is a container — decoding via ffmpeg (I420 / Y4M pipe)");
    probed = probe_source(job->input_path);
    const bool downscale = p.width >= 16 && p.height >= 16 &&
                           (probed.width == 0 || probed.width > p.width || probed.height > p.height);
    const bool want_nvdec = std::getenv("XVIDGPU_CPU_DECODE") == nullptr;
    pipe_in = true;
    unsigned w = 0, h = 0, fn = 25, fd = 1;
    bool nvdec = false;
    if (want_nvdec) {
      in = open_ffmpeg_y4m(job->input_path, p.width, p.height,
                             user_fps ? p.fps_num : 0, user_fps ? p.fps_den : 0, true, downscale
#ifdef _WIN32
                             , &video_proc
#endif
                             );
      if (in && parse_y4m_header(in, &w, &h, &fn, &fd) == 0)
        nvdec = true;
      else
        close_in();
    }
    if (!nvdec) {
      in = open_ffmpeg_y4m(job->input_path, p.width, p.height,
                             user_fps ? p.fps_num : 0, user_fps ? p.fps_den : 0, false, downscale
#ifdef _WIN32
                             , &video_proc
#endif
                             );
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
      emit_log(job, "decode: NVDEC + scale_cuda + detail restore (Video Decode), encode stays CUDA ME not NVENC");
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
                          std::getenv("XVIDGPU_NO_AUDIO") == nullptr && probed.audio;
  bool parallel_audio = false;
  std::string tmp_video;
  std::string app_name;
  const char *avi_path = job->output_path;
  if (want_audio) {
#ifdef XVIDGPU_LAVC
    if (!parallel_audio && std::getenv("XVIDGPU_FFMPEG_PIPE") == nullptr)
      parallel_audio = audio.start_inproc(job->input_path);
#endif
    if (!parallel_audio)
      parallel_audio = audio.start(job->input_path);
    if (parallel_audio) {
      app_name = std::string("xvidgpu ") + xvidgpu_version();
      emit_log(job, "audio: MP3 192 kbps 48 kHz encodes while video renders");
    } else {
      tmp_video = sibling_tmp_avi(job->output_path);
      avi_path = tmp_video.c_str();
      emit_log(job, "audio: after video, ffmpeg muxes MP3 192 kbps 48 kHz; video is stream-copied");
    }
  }

  if (want_avi && !avi.open(avi_path, p.width, p.height, p.fps_num, p.fps_den, parallel_audio,
                            app_name.empty() ? nullptr : app_name.c_str())) {
    close_in();
    return -3;
  }

  xvidgpu_encoder *enc = xvidgpu_encoder_create_ex(&p, flags);
  if (!enc) {
    close_in();
    if (out)
      std::fclose(out);
    return -6;
  }

  const size_t ysz = (size_t)p.width * p.height;
  const size_t uvsz = ysz / 4;
  const size_t framesz = ysz + 2 * uvsz;
  std::vector<unsigned char> yuv(framesz);
  using DeviceFrame = std::shared_ptr<unsigned char>;
  auto read_into = [&](std::vector<unsigned char> &buf, DeviceFrame &device) -> int {
#ifdef XVIDGPU_LAVC
    if (lavc_on)
      return lavc.read(buf, device);
#endif
    unsigned char *dst = buf.data();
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
                "%s; MP3 is encoded in parallel and muxed here.",
                xvidgpu_version(), std::strcmp(xvidgpu_backend_name(), "cuda") ? "CPU" : "CUDA",
                lavc_on ? "libavcodec decodes in-process" : "ffmpeg decodes the input");
  emit_log(job, line);

  if (flags & XVIDGPU_MOTION_QUALITY)
    emit_log(job, "quality: motion-adaptive quantization");
  unsigned total = job->frames;
  if (total == 0 && !pipe_in)
    total = y4m ? count_y4m_frames(in, framesz) : count_raw_frames(in, framesz);
  if (total == 0 && pipe_in && probed.duration > 0)
    total = (unsigned)(probed.duration * (double)p.fps_num / (double)(p.fps_den ? p.fps_den : 1) + 0.5);
  if (want_avi && total)
    avi.reserve_frames(total);
  static constexpr int kPrefetch = 8, kLookahead = 16;
  const int lookahead = (flags & XVIDGPU_MOTION_QUALITY) && p.bitrate_kbps && p.max_bframes > 0 &&
                        ysz <= 720u * 576u ? kLookahead : 0;
  if (lookahead)
    emit_log(job, "quality: 16-frame motion lookahead for P quantization");
  const int queue_size = kPrefetch + lookahead;
  struct Ahead {
    std::mutex mu;
    std::condition_variable cv;
    std::vector<unsigned char> slot[kPrefetch + kLookahead];
    int motion[kPrefetch + kLookahead] = {};
    DeviceFrame device[kPrefetch + kLookahead];
    int n = 0;
    int r = 0;
    int w = 0;
    bool quit = false;
    bool eof = false;
    int eof_rd = 1;
  } ahead;
  for (int i = 0; i < queue_size; ++i)
    ahead.slot[i].resize(framesz);
  const bool use_pin = std::getenv("XVIDGPU_NO_PIN") == nullptr;
  bool pinned = xvidgpu::warm_pic_pool(enc, use_pin);
  if (use_pin) {
    pinned &= xvidgpu::pin_frame(enc, yuv.data(), framesz);
    for (int i = 0; i < queue_size; ++i)
      pinned &= xvidgpu::pin_frame(enc, ahead.slot[i].data(), framesz);
  }
#ifdef XVIDGPU_LAVC
  if (lavc_on && framesz && !std::getenv("XVIDGPU_NO_RESIDENT")) {
    // Keep GPU input bounded even with multiple future GOPs being decoded.
    const size_t limit = lavc.device_slot_limit();
    const size_t capacity = (192u << 20) / framesz;
    const size_t count = limit < capacity ? limit : capacity;
    if (count) {
      if (auto *base = xvidgpu::reserve_scaled_frames(enc, count * framesz))
        lavc.set_device_pool(base, count);
    }
  }
  /* All three pools exchange storage. Only opt into direct D2H when every
   * buffer is registered. Bound additional pinned storage to 48 MiB. */
  if (lavc_on && pinned && framesz) {
    const size_t capacity = (48u << 20) / framesz;
    const size_t limit = lavc.scale_slot_limit();
    scale_slots.resize(limit < capacity ? limit : capacity);
    for (auto &slot : scale_slots) {
      slot.resize(framesz);
      if (!xvidgpu::pin_frame(enc, slot.data(), framesz))
        break;
      lavc.add_scale_slot(slot);
    }
  }
#endif

  unsigned long long bytes_out = 0;
  unsigned encoded = 0;
  bool stopped = false;
  const bool profile = std::getenv("XVIDGPU_PROF") != nullptr;
  double input_wait = 0.0;
  auto cancel_output = [&]() {
    audio.shutdown();
    if (want_avi)
      avi.close();
    // The destination may still contain an earlier successful encode if
    // the fallback muxer has not opened it yet. Only remove our work file.
    const bool removed = std::remove(avi_path) == 0;
    std::snprintf(line, sizeof(line), "stopped by user after %u frames, partial output %s",
                  encoded, removed ? "removed" : "could not be removed");
    emit_log(job, line);
    return XVIDGPU_STOPPED;
  };
  const auto t0 = std::chrono::steady_clock::now();

  // Use the same cancellable wait for the first frame as for every later one.
  int motion = -1, future = -1;
  DeviceFrame device;
  std::thread pre([&] {
    for (;;) {
      int idx = 0;
      {
        std::unique_lock<std::mutex> lk(ahead.mu);
        ahead.cv.wait(lk, [&] { return ahead.quit || ahead.n < queue_size; });
        if (ahead.quit)
          return;
        idx = ahead.w;
      }
      const int rd = read_into(ahead.slot[idx], ahead.device[idx]);
      if (rd == 0)
        ahead.motion[idx] = xvidgpu::prefetch_motion(enc, ahead.slot[idx].data());
      std::lock_guard<std::mutex> lk(ahead.mu);
      if (ahead.quit) {
        ahead.cv.notify_all();
        return;
      }
      if (rd != 0) {
        ahead.eof = true;
        ahead.eof_rd = rd;
        ahead.cv.notify_all();
        return;
      }
      xvidgpu_frame hf = {};
      hf.y = ahead.slot[idx].data();
      hf.u = hf.y + ysz;
      hf.v = hf.u + uvsz;
      hf.stride_y = (int)p.width;
      hf.stride_u = (int)(p.width / 2);
      hf.stride_v = hf.stride_u;
      xvidgpu_hint_next_frame(enc, &hf);
      ahead.w = (ahead.w + 1) % queue_size;
      ahead.n++;
      ahead.cv.notify_all();
    }
  });
  int pre_rd = 1;
  auto take_next = [&]() -> bool {
    std::unique_lock<std::mutex> lk(ahead.mu);
    // Respect an explicit frame limit even if the file contains more frames.
    const int depth = job->frames && job->frames - encoded <= (unsigned)lookahead
                          ? (int)(job->frames - encoded - 1) : lookahead;
    auto ready = [&] { return ahead.n > depth || ahead.eof || ahead.quit; };
    if (!ready()) {
      std::chrono::steady_clock::time_point t;
      if (profile)
        t = std::chrono::steady_clock::now();
      if (!job->should_stop) {
        ahead.cv.wait(lk, ready);
      } else {
        while (!ahead.cv.wait_for(lk, std::chrono::milliseconds(20), ready)) {
          lk.unlock();
          stopped = stop_requested(job);
          if (stopped)
            return false;
          lk.lock();
        }
      }
      if (profile)
        input_wait += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    }
    if (ahead.n == 0) {
      pre_rd = ahead.eof_rd;
      return false;
    }
    const int idx = ahead.r;
    ahead.r = (ahead.r + 1) % queue_size;
    ahead.n--;
    yuv.swap(ahead.slot[idx]);
    motion = ahead.motion[idx];
    // Sample only published slots. Stop at a likely scene boundary and
    // fade the forecast as the available window shrinks at EOF.
    future = -1;
    int sum = 0, count = 0;
    for (; count < depth && count < ahead.n; ++count) {
      const int m = ahead.motion[(ahead.r + count) % queue_size];
      if (m < 0 || m >= 160)
        break;
      sum += m < 80 ? m : 80;
    }
    if (count)
      future = (sum + (kLookahead - count) * 40) / kLookahead;
    device = std::move(ahead.device[idx]);
    lk.unlock();
    pre_rd = 0;
    ahead.cv.notify_all();
    return true;
  };
  auto stop_pre = [&]() {
#ifdef XVIDGPU_LAVC
    lavc.request_stop();
#endif
    bool at_eof = false;
    {
      std::lock_guard<std::mutex> lk(ahead.mu);
      at_eof = ahead.eof;
      ahead.quit = true;
    }
    if (!at_eof)
      kill_video_proc();
    ahead.cv.notify_all();
    if (pre.joinable())
      pre.join();
#ifdef XVIDGPU_LAVC
    lavc.close();
#endif
  };

  for (;;) {
    if (total && encoded >= total)
      break;
    if (stop_requested(job)) {
      stopped = true;
      break;
    }
    if (!take_next())
      break;

    xvidgpu_output chunk = {};
    if (xvidgpu::encode_exchange(enc, yuv, motion, future, std::move(device), &chunk) != 0) {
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
    if (parallel_audio)
      audio.drain(avi, encoded, p.fps_num, p.fps_den, false);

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
  }
  stop_pre();

  if (stopped || stop_requested(job)) {
    xvidgpu_encoder_destroy(enc);
    close_in();
    if (out) std::fclose(out);
    return cancel_output();
  }
  if (pre_rd < 0) {
    xvidgpu_encoder_destroy(enc);
    close_in();
    if (out) std::fclose(out);
    return -7;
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

  if (encoded == 0) {
    if (want_avi)
      avi.close();
    return -10;
  }

  if (profile)
    std::fprintf(stderr, "prof job wait input   %8.3f s\n", input_wait);
  if (parallel_audio) {
    const auto audio_start = std::chrono::steady_clock::now();
    if (!audio.join_natural(job))
      return cancel_output();
    if (profile)
      std::fprintf(stderr, "prof job wait audio   %8.3f s\n",
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - audio_start).count());
    audio.drain(avi, encoded, p.fps_num, p.fps_den, true);
    if (audio.written() > 0 && !audio.failed())
      emit_log(job, "audio: muxed MP3 192 kbps 48 kHz");
    else
      emit_log(job, "audio mux failed — video is in the AVI, audio track is empty");
  }

  if (stop_requested(job))
    return cancel_output();
  if (want_avi && !avi.close())
    return -11;

  if (want_audio && !parallel_audio) {
    if (mux_mp3_192(tmp_video.c_str(), job->input_path, job->output_path, p.fps_num, p.fps_den)) {
      std::remove(tmp_video.c_str());
      const unsigned long long total_bytes = file_size_bytes(job->output_path);
      if (total_bytes)
        bytes_out = total_bytes;
      emit_log(job, "audio: muxed MP3 192 kbps 48 kHz");
    } else {
      emit_log(job, "audio mux failed — leaving video-only AVI");
      std::remove(job->output_path);
      std::rename(tmp_video.c_str(), job->output_path);
    }
  } else if (parallel_audio) {
    const unsigned long long total_bytes = file_size_bytes(job->output_path);
    if (total_bytes)
      bytes_out = total_bytes;
  }

  const auto now = std::chrono::steady_clock::now();
  const double elapsed = std::chrono::duration<double>(now - t0).count();
  std::snprintf(line, sizeof(line),
                "encoded %u frames, %llu bytes, %.2f fps, %.2f MB",
                encoded, (unsigned long long)bytes_out,
                (elapsed > 1e-6) ? encoded / elapsed : 0.0,
                bytes_out / (1024.0 * 1024.0));
  emit_log(job, line);
  std::snprintf(line, sizeof(line), "рендер: %s (%.1f с)", fmt_eta(elapsed).c_str(), elapsed);
  emit_log(job, line);
  return 0;
}

}  // extern "C"
