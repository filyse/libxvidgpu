#pragma once
#include <cstddef>
#include <vector>
#include <memory>

namespace xvidgpu {

struct LavcInfo {
  unsigned width = 0;
  unsigned height = 0;
  unsigned fps_num = 25;
  unsigned fps_den = 1;
  double duration = 0;
  bool audio = false;
};

/* In-process demux + decode. Output is tightly packed I420 at the requested size.
 * hybrid splits the file on keyframes and decodes one GOP on CUDA while the next
 * runs on a CPU decoder. XVIDGPU_FFMPEG_PIPE skips this and keeps the exe pipe. */
class LavcSource {
 public:
  LavcSource();
  ~LavcSource();
  LavcSource(const LavcSource &) = delete;
  LavcSource &operator=(const LavcSource &) = delete;

  bool open(const char *path, unsigned out_w, unsigned out_h, bool allow_cuda, bool hybrid,
            bool motion_quality = false);
  /* Unblock read() so the decode thread can be joined. close() still frees the demuxer. */
  void request_stop();
  void close();
  const LavcInfo &info() const { return info_; }
  const char *log_line() const { return log_; }
  size_t scale_slot_limit() const;
  size_t device_slot_limit() const;
  /* Pinned vectors live through close(). Once supplied, only exchange
   * storage with other registered, frame-sized vectors in read(). */
  void add_scale_slot(std::vector<unsigned char> &slot);
  // base is device storage owned by the encoder, valid until after close().
  void set_device_pool(unsigned char *base, size_t count);
  /* 0 = one frame, >0 = eof, <0 = error. */
  int read(std::vector<unsigned char> &dst, std::shared_ptr<unsigned char> &device);

 private:
  struct Impl;
  Impl *impl_ = nullptr;
  LavcInfo info_{};
  char log_[180] = {};
};

bool lavc_mp3_encoder_ok();
/* Encode the file's audio to 192 kbps 48 kHz stereo MP3. push() gets one frame at a time.
 * Returns 0 when the stream is finished (including a file with no audio). */
int lavc_write_mp3(const char *path, void (*push)(const unsigned char *data, unsigned size, void *user),
                   bool (*stop)(void *user), void *user);

}  // namespace xvidgpu
