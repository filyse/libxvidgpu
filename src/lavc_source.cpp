#include "lavc_source.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/audio_fifo.h>
#include <libavutil/channel_layout.h>
#include <libavutil/hwcontext.h>
#ifndef CUDA_VERSION
#define CUDA_VERSION 12000
typedef void *CUcontext;
typedef void *CUstream;
#endif
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>
}

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace xvidgpu {

#ifdef XVIDGPU_CUDA_BUILD
int cuda_bind_primary();
int cuda_nv12_launch(int slot, void *src_stream, const void *y_dev, int y_pitch,
                     const void *uv_dev, int uv_pitch, int sw, int sh, int dw, int dh,
                     bool sharp, bool adaptive, bool compare, bool p010, unsigned char *dst, unsigned char *device);
int cuda_nv12_wait(int slot);
const unsigned char *cuda_nv12_data(int slot);

int cuda_i420_launch(int slot, const unsigned char *y, int y_pitch, const unsigned char *u,
                     int u_pitch, const unsigned char *v, int v_pitch, int sw, int sh, int dw,
                     int dh, bool sharp, bool adaptive, bool compare, bool p10, unsigned char *dst, unsigned char *device);
int cuda_i420_wait(int slot);
const unsigned char *cuda_i420_data(int slot);
#endif

namespace {

/* CLI main(argv) and Win32 GUI pass paths in the active Windows code page (e.g. CP1251
 * for Cyrillic folders), whereas libavformat on Windows expects UTF-8. */
std::string to_ff_utf8(const char *path) {
  if (!path || !*path)
    return {};
#ifdef _WIN32
  if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, nullptr, 0) > 0)
    return path;
  const int wn = MultiByteToWideChar(CP_ACP, 0, path, -1, nullptr, 0);
  if (wn <= 1)
    return path;
  std::wstring w((size_t)wn - 1, L'\0');
  MultiByteToWideChar(CP_ACP, 0, path, -1, w.data(), wn);
  const int un = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, nullptr, 0, nullptr, nullptr);
  if (un <= 1)
    return path;
  std::string out((size_t)un - 1, '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, out.data(), un, nullptr, nullptr);
  return out;
#else
  return path;
#endif
}

/* AV_CUDA_USE_PRIMARY_CONTEXT (1) / AV_CUDA_USE_CURRENT_CONTEXT (2) from
 * libavutil/hwcontext_cuda.h, so NVDEC shares cudart's primary context without
 * WDDM context switches on every frame. */
constexpr int kAvCudaPrimaryCtx = 1;
constexpr int kAvCudaCurrentCtx = 2;
constexpr int kFlySlots = 4;

enum AVPixelFormat cuda_get_format(AVCodecContext *, const enum AVPixelFormat *fmts) {
  for (const enum AVPixelFormat *p = fmts; *p != AV_PIX_FMT_NONE; p++) {
    if (*p == AV_PIX_FMT_CUDA)
      return AV_PIX_FMT_CUDA;
  }
  return fmts[0];
}

/* True only when a keyframe packet starts an independently decodable closed GOP
 * (H.264 IDR, HEVC IDR/BLA, VP8/VP9/AV1 key). Open-GOP CRA/recovery stays on the
 * current decoder so leading RASL/B pictures are never dropped or corrupted. */
bool is_closed_gop_key(AVCodecID codec_id, const uint8_t *extra, int extra_sz, const AVPacket *pkt) {
  if (!pkt || !(pkt->flags & AV_PKT_FLAG_KEY) || !pkt->data || pkt->size < 4)
    return false;
  const uint8_t *d = pkt->data;
  const int sz = pkt->size;

  if (codec_id == AV_CODEC_ID_H264) {
    if (extra && extra_sz >= 7 && extra[0] == 1) {
      const int nalsz = (extra[4] & 3) + 1;
      int pos = 0;
      while (pos + nalsz < sz) {
        uint32_t len = 0;
        for (int i = 0; i < nalsz; i++)
          len = (len << 8) | d[pos + i];
        pos += nalsz;
        if (len == 0 || pos + (int64_t)len > sz)
          break;
        if ((d[pos] & 0x1F) == 5)
          return true;
        pos += (int)len;
      }
      return false;
    }
    for (int i = 0; i + 3 < sz; i++) {
      if (d[i] == 0 && d[i + 1] == 0 && d[i + 2] == 1) {
        if ((d[i + 3] & 0x1F) == 5)
          return true;
        i += 2;
      }
    }
    return false;
  }

  if (codec_id == AV_CODEC_ID_HEVC) {
    if (extra && extra_sz >= 23 && extra[0] == 1) {
      const int nalsz = (extra[21] & 3) + 1;
      int pos = 0;
      while (pos + nalsz < sz) {
        uint32_t len = 0;
        for (int i = 0; i < nalsz; i++)
          len = (len << 8) | d[pos + i];
        pos += nalsz;
        if (len == 0 || pos + (int64_t)len > sz)
          break;
        const int t = (d[pos] >> 1) & 0x3F;
        if (t >= 16 && t <= 20)
          return true;
        pos += (int)len;
      }
      return false;
    }
    for (int i = 0; i + 3 < sz; i++) {
      if (d[i] == 0 && d[i + 1] == 0 && d[i + 2] == 1) {
        const int t = (d[i + 3] >> 1) & 0x3F;
        if (t >= 16 && t <= 20)
          return true;
        i += 2;
      }
    }
    return false;
  }

  if (codec_id == AV_CODEC_ID_AV1 || codec_id == AV_CODEC_ID_VP9 || codec_id == AV_CODEC_ID_VP8)
    return true;
  return false;
}

void unsharp_i420_y(unsigned char *y, int w, int h, std::vector<unsigned char> &scratch) {
  if (w < 3 || h < 3)
    return;
  scratch.assign(y, y + (size_t)w * h);
  const unsigned char *src = scratch.data();
  const int k[3][3] = {{1, 2, 1}, {2, 4, 2}, {1, 2, 1}};
  for (int row = 0; row < h; row++) {
    for (int col = 0; col < w; col++) {
      int acc = 0;
      for (int dy = -1; dy <= 1; dy++) {
        int yy = row + dy;
        if (yy < 0) yy = 0;
        if (yy >= h) yy = h - 1;
        for (int dx = -1; dx <= 1; dx++) {
          int xx = col + dx;
          if (xx < 0) xx = 0;
          if (xx >= w) xx = w - 1;
          acc += k[dy + 1][dx + 1] * (int)src[(size_t)yy * w + xx];
        }
      }
      const int c = (int)src[(size_t)row * w + col];
      const int blur = (acc + 8) >> 4;
      int o = c + (int)(0.18f * (float)(c - blur) + (c >= blur ? 0.5f : -0.5f));
      if (o < 0) o = 0;
      if (o > 255) o = 255;
      y[(size_t)row * w + col] = (unsigned char)o;
    }
  }
}

struct Scaler {
  SwsContext *sws = nullptr;
  AVFrame *sw = nullptr;
  std::vector<unsigned char> sharp_buf;
  int sw_ = 0, sh_ = 0, fmt_ = -1;
  int dw_ = 0, dh_ = 0;
  int flags_ = 0;

  ~Scaler() {
    sws_freeContext(sws);
    av_frame_free(&sw);
  }

  bool to_i420(AVFrame *fr, int dw, int dh, bool sharp, std::vector<unsigned char> &dst) {
    AVFrame *src = fr;
    if (fr->format == AV_PIX_FMT_CUDA) {
      if (!sw)
        sw = av_frame_alloc();
      if (!sw)
        return false;
      av_frame_unref(sw);
      if (av_hwframe_transfer_data(sw, fr, 0) < 0)
        return false;
      src = sw;
    }
    if (!src->data[0] || src->width <= 0 || src->height <= 0)
      return false;
    const bool down = src->width != dw || src->height != dh;
    const int flags = down ? SWS_BILINEAR : SWS_FAST_BILINEAR;
    if (!sws || sw_ != src->width || sh_ != src->height || fmt_ != src->format || dw_ != dw ||
        dh_ != dh || flags_ != flags) {
      sws_freeContext(sws);
      sws = sws_getContext(src->width, src->height, (AVPixelFormat)src->format, dw, dh,
                           AV_PIX_FMT_YUV420P, flags, nullptr, nullptr, nullptr);
      sw_ = src->width;
      sh_ = src->height;
      fmt_ = src->format;
      dw_ = dw;
      dh_ = dh;
      flags_ = flags;
    }
    if (!sws)
      return false;
    const size_t ysz = (size_t)dw * (size_t)dh;
    dst.resize(ysz + ysz / 2);
    uint8_t *planes[4] = {dst.data(), dst.data() + ysz, dst.data() + ysz + ysz / 4, nullptr};
    int ls[4] = {dw, dw / 2, dw / 2, 0};
    if (sws_scale(sws, src->data, src->linesize, 0, src->height, planes, ls) <= 0)
      return false;
    if (down && sharp)
      unsharp_i420_y(dst.data(), dw, dh, sharp_buf);
    return true;
  }
};

using Picture = std::vector<unsigned char>;
using DeviceFrame = std::shared_ptr<unsigned char>;
struct DecodedFrame {
  Picture buffer;
  Picture *direct;
  DeviceFrame device;
};

// A slot moves with the decoded picture, regardless of host buffer swaps.
// The free list can outlive LavcSource when the last GOP is still encoding.
struct DeviceSlots {
  std::mutex mu;
  std::vector<unsigned char *> free;
};

struct BufPool {
  std::vector<Picture *> slots;
  std::atomic<int> ahead_limit{900};
  std::shared_ptr<DeviceSlots> devices = std::make_shared<DeviceSlots>();

  DeviceFrame take_device(bool active) {
    auto pool = devices;
    std::lock_guard<std::mutex> lk(pool->mu);
    // Reserve room for the active GOP, prefetch and a complete B group.
    if (pool->free.size() <= (active ? 0u : 20u))
      return {};
    auto *p = pool->free.back();
    pool->free.pop_back();
    return DeviceFrame(p, [pool](unsigned char *slot) {
      std::lock_guard<std::mutex> lock(pool->mu);
      pool->free.push_back(slot);
    });
  }

  Picture *take_slot(bool active) {
    std::lock_guard<std::mutex> lk(mu);
    if (slots.size() <= (active ? 0u : (unsigned)kFlySlots))
      return nullptr;
    Picture *slot = slots.back();
    slots.pop_back();
    return slot;
  }

  void give_slot(Picture *slot) {
    std::lock_guard<std::mutex> lk(mu);
    slots.push_back(slot);
  }

  std::mutex mu;
  std::vector<std::vector<unsigned char>> free_list;

  std::vector<unsigned char> take(size_t sz) {
    std::vector<unsigned char> b;
    {
      std::lock_guard<std::mutex> lk(mu);
      if (!free_list.empty()) {
        b = std::move(free_list.back());
        free_list.pop_back();
      }
    }
    if (b.size() != sz)
      b.resize(sz);
    return b;
  }

  void give(std::vector<unsigned char> &&b) {
    std::lock_guard<std::mutex> lk(mu);
    if (free_list.size() < 960)
      free_list.push_back(std::move(b));
  }
};

struct GopJob {
  std::mutex mu;
  std::condition_variable cv;
  std::deque<AVPacket *> pkts;
  bool pkts_eof = false;
  std::deque<DecodedFrame> frames;
  bool out_eof = false;
  bool failed = false;
  std::atomic<bool> active{false};

  ~GopJob() {
    for (AVPacket *p : pkts)
      av_packet_free(&p);
  }
};

struct Dec {
  AVCodecContext *ctx = nullptr;
  AVFrame *fr = nullptr;
  Scaler sc;
  int dw = 0, dh = 0;
  bool gpu_dec = false;
  bool cuda_scale_ok = false;
  bool want_sharp = true;
  bool quality_scale = false;
  bool have_scaled = false;
  bool first_emitted = false;
  void *nvdec_stream = nullptr;

  struct Fly {
    int slot = -1;
    bool is_nv12 = false;
    AVFrame *held = nullptr;
    Picture *direct = nullptr;
    DeviceFrame device;
  };
  Fly fly[kFlySlots];
  int nfly = 0;
  int next_slot = 0;

  ~Dec() { reset(); }

  void drop_fly() {
#ifdef XVIDGPU_CUDA_BUILD
    while (nfly > 0) {
      if (fly[0].slot >= 0) {
        if (fly[0].is_nv12)
          cuda_nv12_wait(fly[0].slot);
        else
          cuda_i420_wait(fly[0].slot);
      }
      av_frame_free(&fly[0].held);
      for (int i = 0; i + 1 < nfly; i++)
        fly[i] = std::move(fly[i + 1]);
      fly[nfly - 1] = Fly{};
      nfly--;
    }
#else
    nfly = 0;
#endif
  }

  void reset() {
    drop_fly();
    av_frame_free(&fr);
    avcodec_free_context(&ctx);
  }

  bool open(AVStream *st, bool gpu, AVBufferRef *hw, bool allow_cuda_scale, bool sharp, int dw_,
            int dh_, int cpu_threads = 6) {
    reset();
    dw = dw_;
    dh = dh_;
    gpu_dec = gpu && hw != nullptr;
    cuda_scale_ok = allow_cuda_scale;
    want_sharp = sharp;
    const AVCodec *codec = avcodec_find_decoder(st->codecpar->codec_id);
    if (!codec)
      return false;
    ctx = avcodec_alloc_context3(codec);
    fr = av_frame_alloc();
    if (!ctx || !fr || avcodec_parameters_to_context(ctx, st->codecpar) < 0)
      return false;
    ctx->pkt_timebase = st->time_base;
    if (gpu_dec) {
      ctx->hw_device_ctx = av_buffer_ref(hw);
      ctx->get_format = cuda_get_format;
      ctx->extra_hw_frames = 12;
      ctx->thread_count = 4;
      auto *dev = (AVHWDeviceContext *)hw->data;
      if (dev && dev->hwctx)
        nvdec_stream = ((AVCUDADeviceContext *)dev->hwctx)->stream;
    } else {
      const char *threads = std::getenv("XVIDGPU_DECTHREADS");
      ctx->thread_count = threads ? std::max(1, std::min(16, std::atoi(threads))) : cpu_threads;
      ctx->thread_type = FF_THREAD_FRAME | FF_THREAD_SLICE;
    }
    if (avcodec_open2(ctx, codec, nullptr) < 0) {
      if (!gpu_dec)
        return false;
      return open(st, false, nullptr, allow_cuda_scale, sharp, dw_, dh_);
    }
    return true;
  }

  bool push_frame(GopJob &job, BufPool &pool, Picture &&buf, std::atomic<int> &buffered,
                  const std::atomic<bool> &stop, Picture *direct = nullptr, DeviceFrame device = {}) {
    std::unique_lock<std::mutex> lk(job.mu);
    job.cv.wait(lk, [&] {
      if (stop.load(std::memory_order_acquire))
        return true;
      if (job.active)
        return job.frames.size() < 96u;
      return buffered.load(std::memory_order_acquire) < pool.ahead_limit.load();
    });
    if (stop.load(std::memory_order_acquire))
      return false;
    job.frames.push_back({std::move(buf), direct, std::move(device)});
    buffered.fetch_add(1, std::memory_order_acq_rel);
    lk.unlock();
    job.cv.notify_one();
    return true;
  }

  bool emit_fly_one(GopJob &job, BufPool &pool, std::atomic<int> &buffered,
                    const std::atomic<bool> &stop) {
    if (nfly <= 0)
      return true;
#ifdef XVIDGPU_CUDA_BUILD
    Fly f = std::move(fly[0]);
    for (int i = 0; i + 1 < nfly; i++)
      fly[i] = std::move(fly[i + 1]);
    fly[nfly - 1] = Fly{};
    nfly--;

    const bool ok = f.is_nv12 ? (cuda_nv12_wait(f.slot) != 0) : (cuda_i420_wait(f.slot) != 0);
    av_frame_free(&f.held);
    if (!ok)
      return false;
    if (f.direct)
      return push_frame(job, pool, {}, buffered, stop, f.direct, std::move(f.device));
    const unsigned char *src = f.is_nv12 ? cuda_nv12_data(f.slot) : cuda_i420_data(f.slot);
    if (!src)
      return false;
    const size_t fsz = (size_t)dw * (size_t)dh * 3 / 2;
    std::vector<unsigned char> buf = pool.take(fsz);
    std::memcpy(buf.data(), src, fsz);
    return push_frame(job, pool, std::move(buf), buffered, stop, nullptr, std::move(f.device));
#else
    (void)job; (void)pool; (void)buffered; (void)stop;
    return false;
#endif
  }

  bool queue_gpu_scale(AVFrame *src, Picture *direct, DeviceFrame device) {
#ifdef XVIDGPU_CUDA_BUILD
    if (!cuda_scale_ok || nfly >= kFlySlots || src->width < 2 || src->height < 2)
      return false;
    const bool down = src->width > dw || src->height > dh;
    const bool sharp = down && want_sharp;
    const bool compare = sharp && have_scaled && src->pict_type != AV_PICTURE_TYPE_I;
    const int slot = next_slot;

    if (gpu_dec && src->format == AV_PIX_FMT_CUDA && src->hw_frames_ctx && src->data[0]) {
      auto *hw = (AVHWFramesContext *)src->hw_frames_ctx->data;
      const bool p010 = hw && (hw->sw_format == AV_PIX_FMT_P010LE ||
                               hw->sw_format == AV_PIX_FMT_P012LE ||
                               hw->sw_format == AV_PIX_FMT_P016LE);
      if (!hw || (hw->sw_format != AV_PIX_FMT_NV12 && !p010))
        return false;
      AVFrame *held = av_frame_alloc();
      if (!held || av_frame_ref(held, src) < 0) {
        av_frame_free(&held);
        return false;
      }
      const void *uv = held->data[1];
      int uvpitch = held->linesize[1] > 0 ? held->linesize[1] : held->linesize[0];
      if (!uv)
        uv = (const unsigned char *)held->data[0] + (size_t)held->linesize[0] * (size_t)held->height;
      if (!cuda_nv12_launch(slot, nvdec_stream, held->data[0], held->linesize[0], uv, uvpitch,
                            held->width, held->height, dw, dh, sharp, quality_scale, compare, p010,
                            direct ? direct->data() : nullptr, device.get())) {
        av_frame_free(&held);
        return false;
      }
      fly[nfly] = Fly{slot, true, held, direct, std::move(device)};
      nfly++;
      next_slot = (slot + 1) % kFlySlots;
      return true;
    }

    if (!gpu_dec &&
        (src->format == AV_PIX_FMT_YUV420P || src->format == AV_PIX_FMT_YUVJ420P ||
         src->format == AV_PIX_FMT_YUV420P10LE) &&
        src->data[0] && src->data[1] && src->data[2]) {
      const bool p10 = (src->format == AV_PIX_FMT_YUV420P10LE);
      if (!cuda_i420_launch(slot, src->data[0], src->linesize[0], src->data[1], src->linesize[1],
                            src->data[2], src->linesize[2], src->width, src->height, dw, dh,
                            sharp, quality_scale, compare, p10, direct ? direct->data() : nullptr, device.get()))
        return false;
      fly[nfly] = Fly{slot, false, nullptr, direct, std::move(device)};
      nfly++;
      next_slot = (slot + 1) % kFlySlots;
      return true;
    }
#else
    (void)src;
#endif
    return false;
  }

  bool pull(GopJob &job, BufPool &pool, std::atomic<int> &buffered,
            const std::atomic<bool> &stop) {
    for (;;) {
      if (stop.load(std::memory_order_acquire))
        return false;
      const int r = avcodec_receive_frame(ctx, fr);
      if (r == AVERROR(EAGAIN) || r == AVERROR_EOF)
        return true;
      if (r < 0)
        return false;

      if (nfly >= kFlySlots) {
        if (!emit_fly_one(job, pool, buffered, stop)) {
          av_frame_unref(fr);
          return false;
        }
      }
      /* A future GOP must never hold up the one the reader is draining. */
      Picture *direct = cuda_scale_ok ? pool.take_slot(job.active.load()) : nullptr;
      DeviceFrame device = cuda_scale_ok ? pool.take_device(job.active.load()) : DeviceFrame{};
      const bool queued = queue_gpu_scale(fr, direct, std::move(device));
      have_scaled = queued && (fr->width > dw || fr->height > dh);
      if (queued) {
        av_frame_unref(fr);
        /* Emit Frame 0 immediately so the encoder starts within ~2 ms; after that keep
         * all 4 async scaler slots pipelined in flight. */
        if (!first_emitted && job.active && nfly >= 1) {
          first_emitted = true;
          if (!emit_fly_one(job, pool, buffered, stop))
            return false;
        }
        continue;
      }

      if (direct)
        pool.give_slot(direct);
      while (nfly > 0) {
        if (!emit_fly_one(job, pool, buffered, stop)) {
          av_frame_unref(fr);
          return false;
        }
      }
      const size_t fsz = (size_t)dw * (size_t)dh * 3 / 2;
      std::vector<unsigned char> buf = pool.take(fsz);
      const bool down = fr->width > dw || fr->height > dh;
      const bool ok = sc.to_i420(fr, dw, dh, down && want_sharp, buf);
      av_frame_unref(fr);
      if (!ok || !push_frame(job, pool, std::move(buf), buffered, stop))
        return false;
    }
  }

  void run_gop(GopJob &job, BufPool &pool, std::atomic<int> &buffered, bool flush_after,
               const std::atomic<bool> &stop) {
    // A different decoder may have handled the previous GOP.
    have_scaled = false;
    bool ok = true;
    for (;;) {
      AVPacket *pkt = nullptr;
      bool eof = false;
      {
        std::unique_lock<std::mutex> lk(job.mu);
        job.cv.wait(lk, [&] {
          return stop.load(std::memory_order_acquire) || !job.pkts.empty() || job.pkts_eof;
        });
        if (stop.load(std::memory_order_acquire)) {
          ok = false;
          break;
        }
        if (!job.pkts.empty()) {
          pkt = job.pkts.front();
          job.pkts.pop_front();
        } else {
          eof = job.pkts_eof;
        }
      }
      if (pkt) {
        int r;
        while ((r = avcodec_send_packet(ctx, pkt)) == AVERROR(EAGAIN)) {
          if (!pull(job, pool, buffered, stop)) {
            ok = false;
            break;
          }
        }
        av_packet_free(&pkt);
        if (!ok || r < 0 || !pull(job, pool, buffered, stop)) {
          ok = false;
          break;
        }
      } else if (eof) {
        break;
      }
    }

    if (ok && !stop.load(std::memory_order_acquire)) {
      avcodec_send_packet(ctx, nullptr);
      if (!pull(job, pool, buffered, stop))
        ok = false;
      while (ok && nfly > 0)
        ok = emit_fly_one(job, pool, buffered, stop);
    }
    drop_fly();
    if (flush_after && ctx)
      avcodec_flush_buffers(ctx);

    {
      std::lock_guard<std::mutex> lk(job.mu);
      if (!ok && !stop.load(std::memory_order_acquire))
        job.failed = true;
      job.out_eof = true;
    }
    job.cv.notify_all();
  }
};

}  // namespace

struct LavcSource::Impl {
  AVFormatContext *fmt = nullptr;
  AVBufferRef *hw = nullptr;
  int vindex = -1;
  AVCodecID codec_id = AV_CODEC_ID_NONE;
  const uint8_t *extradata = nullptr;
  int extradata_size = 0;
  int dw = 0, dh = 0;
  bool hybrid = false;

  Dec dec_a;
  Dec dec_b;
  BufPool pool;
  unsigned direct_reads = 0, copied_reads = 0;
  std::atomic<int> buffered_frames{0};

  std::atomic<bool> stop{false};
  std::mutex mu;
  std::condition_variable cv;
  std::deque<std::shared_ptr<GopJob>> consumer_q;
  std::deque<std::shared_ptr<GopJob>> decode_q;
  std::vector<std::shared_ptr<GopJob>> live_gops;
  bool primary_busy = false;
  bool demux_eof = false;
  bool demux_failed = false;
  bool has_active = false;

  std::shared_ptr<GopJob> cur_read;
  std::thread demux_thr;
  std::thread thr_a;
  std::thread thr_b;

  ~Impl() { shutdown(); }

  void notify_stop() {
    stop.store(true, std::memory_order_release);
    std::vector<std::shared_ptr<GopJob>> snap;
    {
      std::lock_guard<std::mutex> lk(mu);
      snap = live_gops;
    }
    cv.notify_all();
    for (auto &g : snap) {
      std::lock_guard<std::mutex> glk(g->mu);
      g->cv.notify_all();
    }
  }

  void shutdown() {
    notify_stop();
    if (demux_thr.joinable())
      demux_thr.join();
    if (thr_a.joinable())
      thr_a.join();
    if (thr_b.joinable())
      thr_b.join();
    cur_read.reset();
    consumer_q.clear();
    decode_q.clear();
    live_gops.clear();
    dec_a.reset();
    dec_b.reset();
    av_buffer_unref(&hw);
    avformat_close_input(&fmt);
  }

  void worker_loop(Dec *d) {
#ifdef XVIDGPU_CUDA_BUILD
    if (d->cuda_scale_ok)
      cuda_bind_primary();
#endif
    for (;;) {
      std::shared_ptr<GopJob> job;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] {
          // Prefer NVDEC when both decoders are idle. Otherwise the first
          // available worker takes the oldest unassigned closed GOP.
          return stop.load(std::memory_order_acquire) || demux_eof ||
                 (!decode_q.empty() && (d == &dec_a || primary_busy));
        });
        if (stop.load(std::memory_order_acquire) || decode_q.empty())
          return;
        job = std::move(decode_q.front());
        decode_q.pop_front();
        if (d == &dec_a)
          primary_busy = true;
      }
      cv.notify_all();

      d->run_gop(*job, pool, buffered_frames, hybrid, stop);

      if (d == &dec_a) {
        std::lock_guard<std::mutex> lk(mu);
        primary_busy = false;
      }
      cv.notify_all();
    }
  }

  void demux_loop() {
    AVPacket *pkt = av_packet_alloc();
    if (!pkt) {
      std::lock_guard<std::mutex> lk(mu);
      demux_failed = true;
      demux_eof = true;
      cv.notify_all();
      return;
    }

    std::shared_ptr<GopJob> cur;
    int cur_pkts = 0;

    auto close_cur = [&]() {
      if (!cur)
        return;
      {
        std::lock_guard<std::mutex> glk(cur->mu);
        cur->pkts_eof = true;
      }
      cur->cv.notify_all();
      cur.reset();
      cur_pkts = 0;
    };

    while (!stop.load(std::memory_order_acquire) && av_read_frame(fmt, pkt) >= 0) {
      if (pkt->stream_index != vindex) {
        av_packet_unref(pkt);
        continue;
      }
      AVPacket *c = av_packet_clone(pkt);
      av_packet_unref(pkt);
      if (!c) {
        std::lock_guard<std::mutex> lk(mu);
        demux_failed = true;
        break;
      }

      if (hybrid && cur && cur_pkts >= 48 &&
          is_closed_gop_key(codec_id, extradata, extradata_size, c)) {
        close_cur();
      }

      if (!cur) {
        auto g = std::make_shared<GopJob>();
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] {
          if (stop.load(std::memory_order_acquire))
            return true;
          if (live_gops.size() >= 8)
            return false;
          return decode_q.size() < (hybrid ? 2u : 1u);
        });
        if (stop.load(std::memory_order_acquire)) {
          av_packet_free(&c);
          break;
        }
        if (!has_active) {
          g->active = true;
          has_active = true;
        }
        consumer_q.push_back(g);
        live_gops.push_back(g);
        decode_q.push_back(g);
        cur = g;
        lk.unlock();
        cv.notify_all();
      }

      {
        std::lock_guard<std::mutex> glk(cur->mu);
        cur->pkts.push_back(c);
      }
      cur->cv.notify_one();
      cur_pkts++;
    }

    av_packet_free(&pkt);
    close_cur();
    {
      std::lock_guard<std::mutex> lk(mu);
      demux_eof = true;
    }
    cv.notify_all();
  }
};

LavcSource::LavcSource() = default;
LavcSource::~LavcSource() { close(); }

bool LavcSource::open(const char *path, unsigned out_w, unsigned out_h, bool allow_cuda,
                      bool hybrid, bool motion_quality) {
  close();
  if (!path)
    return false;
  const std::string u8path = to_ff_utf8(path);
  av_log_set_level(AV_LOG_ERROR);
  Impl *im = new Impl();
  if (avformat_open_input(&im->fmt, u8path.c_str(), nullptr, nullptr) < 0 ||
      avformat_find_stream_info(im->fmt, nullptr) < 0) {
    delete im;
    return false;
  }
  im->vindex = av_find_best_stream(im->fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
  if (im->vindex < 0) {
    delete im;
    return false;
  }
  AVStream *st = im->fmt->streams[im->vindex];
  im->codec_id = st->codecpar->codec_id;
  im->extradata = st->codecpar->extradata;
  im->extradata_size = st->codecpar->extradata_size;
  const int sw = st->codecpar->width;
  const int sh = st->codecpar->height;
  int dw = (int)out_w;
  int dh = (int)out_h;
  if (dw < 16)
    dw = sw > 0 ? (sw & ~15) : 16;
  if (dh < 16)
    dh = sh > 0 ? (sh & ~15) : 16;
  if (dw < 16)
    dw = 16;
  if (dh < 16)
    dh = 16;
  im->dw = dw;
  im->dh = dh;

  bool cuda_ok = false;
#ifdef XVIDGPU_CUDA_BUILD
  if (allow_cuda && cuda_bind_primary()) {
    cuda_ok = true;
    if (av_hwdevice_ctx_create(&im->hw, AV_HWDEVICE_TYPE_CUDA, nullptr, nullptr,
                               kAvCudaCurrentCtx) < 0 &&
        av_hwdevice_ctx_create(&im->hw, AV_HWDEVICE_TYPE_CUDA, nullptr, nullptr,
                               kAvCudaPrimaryCtx) < 0) {
      av_hwdevice_ctx_create(&im->hw, AV_HWDEVICE_TYPE_CUDA, nullptr, nullptr, 0);
    }
  }
#else
  (void)allow_cuda;
#endif

  const bool sharp = std::getenv("XVIDGPU_NO_SHARP") == nullptr;
  const bool hi_bit = st->codecpar->bits_per_raw_sample > 8 ||
                      st->codecpar->format == AV_PIX_FMT_YUV420P10LE ||
                      st->codecpar->format == AV_PIX_FMT_P010LE;
  /* 10-bit HEVC/AV1 software decode is ~5x slower than NVDEC and would cause
   * head-of-line stalls on its GOPs; keep those streams 100% on NVDEC. */
  im->hybrid = hybrid && im->hw != nullptr && !hi_bit;
  if (!im->dec_a.open(st, im->hw != nullptr, im->hw, cuda_ok, sharp, dw, dh)) {
    delete im;
    return false;
  }
  if (!im->dec_a.gpu_dec)
    im->hybrid = false;
  // Give the H.264 helper more frame threads on hosts with room for both
  // decoders, audio, analysis and VLC. Leave standalone CPU decode unchanged.
  const bool fast_helper = im->codec_id == AV_CODEC_ID_H264 && sw <= 2048 &&
                           std::thread::hardware_concurrency() >= 20;
  if (im->hybrid && !im->dec_b.open(st, false, nullptr, cuda_ok, sharp, dw, dh,
                                     fast_helper ? 10 : 6))
    im->hybrid = false;

  im->dec_a.quality_scale = im->dec_b.quality_scale = motion_quality;
  info_.width = (unsigned)dw;
  info_.height = (unsigned)dh;
  AVRational rate = av_guess_frame_rate(im->fmt, st, nullptr);
  if (rate.num <= 0 || rate.den <= 0)
    rate = st->avg_frame_rate;
  if (rate.num <= 0 || rate.den <= 0) {
    rate.num = 25;
    rate.den = 1;
  }
  info_.fps_num = (unsigned)rate.num;
  info_.fps_den = (unsigned)rate.den;
  info_.duration = 0;
  if (im->fmt->duration > 0)
    info_.duration = (double)im->fmt->duration / (double)AV_TIME_BASE;
  info_.audio = false;
  for (unsigned i = 0; i < im->fmt->nb_streams; i++) {
    if (im->fmt->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO)
      info_.audio = true;
    if ((int)i != im->vindex)
      im->fmt->streams[i]->discard = AVDISCARD_ALL;
  }

  const bool down = sw > dw || sh > dh;
  const char *resize = !down ? "" : (cuda_ok && motion_quality ? " + CUDA Lanczos3 Y" :
                                   (cuda_ok ? " + GPU bilinear" : " + bilinear"));
  const char *detail = down && sharp
      ? (cuda_ok && motion_quality ? " + motion-adaptive unsharp" : " + unsharp") : "";
  if (im->hybrid)
    std::snprintf(log_, sizeof(log_),
                  "decode: in-process avcodec, hybrid NVDEC + CPU (%d threads) by closed GOP%s%s",
                  im->dec_b.ctx->thread_count, resize, detail);
  else
    std::snprintf(log_, sizeof(log_), "decode: in-process avcodec, %s%s%s",
                  im->dec_a.gpu_dec ? "NVDEC primary ctx" : "CPU", resize, detail);

  impl_ = im;
  im->thr_a = std::thread([im] { im->worker_loop(&im->dec_a); });
  if (im->hybrid)
    im->thr_b = std::thread([im] { im->worker_loop(&im->dec_b); });
  im->demux_thr = std::thread([im] { im->demux_loop(); });
  return true;
}

void LavcSource::request_stop() {
  if (!impl_)
    return;
  impl_->notify_stop();
}

void LavcSource::close() {
  if (!impl_)
    return;
  Impl *im = impl_;
  impl_ = nullptr;
  if (std::getenv("XVIDGPU_PROF"))
    std::fprintf(stderr, "prof lavc input       %u direct, %u copied\n", im->direct_reads, im->copied_reads);
  delete im;
}

size_t LavcSource::scale_slot_limit() const {
  if (!impl_ || !impl_->dec_a.cuda_scale_ok)
    return 0;
  // Only hybrid decode needs room for frames from later GOPs.
  return impl_->hybrid ? 96u : 3u * kFlySlots;
}

size_t LavcSource::device_slot_limit() const {
  if (!impl_ || !impl_->dec_a.cuda_scale_ok)
    return 0;
  return impl_->hybrid ? 448u : 32u;
}

void LavcSource::add_scale_slot(std::vector<unsigned char> &slot) {
  if (impl_ && slot.size() == (size_t)impl_->dw * impl_->dh * 3 / 2)
    impl_->pool.give_slot(&slot);
}

void LavcSource::set_device_pool(unsigned char *base, size_t count) {
  if (!impl_ || !base || !count)
    return;
  const size_t frame = (size_t)impl_->dw * impl_->dh * 3 / 2;
  auto &slots = *impl_->pool.devices;
  std::lock_guard<std::mutex> lk(slots.mu);
  // Later GOPs must leave room for the current GOP (96 frames), decoder
  // pipelines, pending B pictures and the file reader.
  if (count > 160)
    impl_->pool.ahead_limit = (int)count - 128;
  slots.free.reserve(count);
  for (size_t i = 0; i < count; i++)
    slots.free.push_back(base + i * frame);
}

int LavcSource::read(std::vector<unsigned char> &dst, DeviceFrame &device) {
  if (!impl_ || dst.size() != (size_t)impl_->dw * impl_->dh * 3 / 2)
    return -1;
  Impl *im = impl_;
  const size_t fsz = (size_t)im->dw * (size_t)im->dh * 3 / 2;

  for (;;) {
    if (!im->cur_read) {
      std::unique_lock<std::mutex> lk(im->mu);
      im->cv.wait(lk, [&] {
        return im->stop.load(std::memory_order_acquire) || !im->consumer_q.empty() ||
               im->demux_eof;
      });
      if (im->stop.load(std::memory_order_acquire))
        return 1;
      if (im->consumer_q.empty())
        return im->demux_failed ? -1 : 1;
      im->cur_read = std::move(im->consumer_q.front());
      im->consumer_q.pop_front();
      lk.unlock();

      {
        std::lock_guard<std::mutex> glk(im->cur_read->mu);
        im->cur_read->active = true;
      }
      im->cur_read->cv.notify_all();
    }

    GopJob &g = *im->cur_read;
    {
      std::unique_lock<std::mutex> glk(g.mu);
      g.cv.wait(glk, [&] {
        return im->stop.load(std::memory_order_acquire) || !g.frames.empty() || g.out_eof ||
               g.failed;
      });
      if (!g.frames.empty()) {
        DecodedFrame fr = std::move(g.frames.front());
        g.frames.pop_front();
        const int prev_buf = im->buffered_frames.fetch_sub(1, std::memory_order_acq_rel);
        glk.unlock();
        g.cv.notify_one();
        if (prev_buf >= im->pool.ahead_limit.load()) {
          std::lock_guard<std::mutex> lk(im->mu);
          for (auto &lg : im->live_gops)
            lg->cv.notify_one();
        }
        device = std::move(fr.device);
        if (fr.direct) {
          dst.swap(*fr.direct);
          im->pool.give_slot(fr.direct);
          im->direct_reads++;
        } else {
          if (fr.buffer.size() != fsz)
            return -1;
          std::memcpy(dst.data(), fr.buffer.data(), fsz);
          im->pool.give(std::move(fr.buffer));
          im->copied_reads++;
        }
        return 0;
      }
      if (g.failed)
        return -1;
      if (im->stop.load(std::memory_order_acquire))
        return 1;
    }

    /* Finished draining this GOP; release it from live_gops so demux can queue ahead. */
    {
      std::lock_guard<std::mutex> lk(im->mu);
      auto it = std::find(im->live_gops.begin(), im->live_gops.end(), im->cur_read);
      if (it != im->live_gops.end())
        im->live_gops.erase(it);
      if (!im->consumer_q.empty()) {
        std::lock_guard<std::mutex> nlk(im->consumer_q.front()->mu);
        im->consumer_q.front()->active = true;
        im->consumer_q.front()->cv.notify_all();
      } else {
        im->has_active = false;
      }
    }
    im->cv.notify_all();
    im->cur_read.reset();
  }
}

namespace {

AVSampleFormat lame_fmt(const AVCodec *enc) {
  const void *configs = nullptr;
  int n = 0;
  if (avcodec_get_supported_config(nullptr, enc, AV_CODEC_CONFIG_SAMPLE_FORMAT, 0, &configs, &n) >= 0 &&
      configs && n > 0)
    return ((const AVSampleFormat *)configs)[0];
  if (enc->sample_fmts)
    return enc->sample_fmts[0];
  return AV_SAMPLE_FMT_S16P;
}

bool open_lame(AVCodecContext **out, const AVCodec *enc) {
  AVCodecContext *ctx = avcodec_alloc_context3(enc);
  if (!ctx)
    return false;
  ctx->bit_rate = 192000;
  ctx->sample_rate = 48000;
  ctx->compression_level = 7;
  av_channel_layout_default(&ctx->ch_layout, 2);
  ctx->sample_fmt = lame_fmt(enc);
  if (av_opt_set(ctx->priv_data, "write_xing", "0", 0) < 0) {
    /* Option is encoder-specific. CBR still works without it. */
  }
  if (av_opt_set(ctx->priv_data, "reservoir", "0", 0) < 0) {
    /* Optional fast CBR frame independence. */
  }
  if (avcodec_open2(ctx, enc, nullptr) < 0) {
    avcodec_free_context(&ctx);
    return false;
  }
  *out = ctx;
  return true;
}

}  // namespace

bool lavc_mp3_encoder_ok() {
  const AVCodec *enc = avcodec_find_encoder_by_name("libmp3lame");
  if (!enc)
    return false;
  AVCodecContext *ctx = nullptr;
  const bool ok = open_lame(&ctx, enc);
  avcodec_free_context(&ctx);
  return ok;
}

int lavc_write_mp3(const char *path, void (*push)(const unsigned char *, unsigned, void *),
                   bool (*stop)(void *), void *user) {
  if (!path || !push)
    return -1;
  const std::string u8path = to_ff_utf8(path);
  av_log_set_level(AV_LOG_ERROR);
  const AVCodec *enc_codec = avcodec_find_encoder_by_name("libmp3lame");
  if (!enc_codec)
    return -1;
  AVFormatContext *fmt = nullptr;
  if (avformat_open_input(&fmt, u8path.c_str(), nullptr, nullptr) < 0)
    return -1;
  if (avformat_find_stream_info(fmt, nullptr) < 0) {
    avformat_close_input(&fmt);
    return -1;
  }
  const int aindex = av_find_best_stream(fmt, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
  if (aindex < 0) {
    avformat_close_input(&fmt);
    return 0;
  }
  for (unsigned i = 0; i < fmt->nb_streams; i++) {
    if ((int)i != aindex)
      fmt->streams[i]->discard = AVDISCARD_ALL;
  }
  AVStream *st = fmt->streams[aindex];
  const AVCodec *dec_codec = avcodec_find_decoder(st->codecpar->codec_id);
  AVCodecContext *dec = avcodec_alloc_context3(dec_codec);
  AVCodecContext *enc = nullptr;
  AVFrame *fr = av_frame_alloc();
  AVFrame *ef = av_frame_alloc();
  AVPacket *pkt = av_packet_alloc();
  AVPacket *op = av_packet_alloc();
  SwrContext *swr = nullptr;
  AVAudioFifo *fifo = nullptr;
  int rc = -1;
  if (!dec_codec || !dec || !fr || !ef || !pkt || !op ||
      avcodec_parameters_to_context(dec, st->codecpar) < 0 || avcodec_open2(dec, dec_codec, nullptr) < 0 ||
      !open_lame(&enc, enc_codec))
    goto done;

  {
    AVChannelLayout dst_layout = {};
    av_channel_layout_default(&dst_layout, 2);
    fifo = av_audio_fifo_alloc(enc->sample_fmt, 2, enc->frame_size > 0 ? enc->frame_size * 8 : 8192);
    ef->format = enc->sample_fmt;
    ef->sample_rate = enc->sample_rate;
    av_channel_layout_copy(&ef->ch_layout, &dst_layout);
    ef->nb_samples = enc->frame_size > 0 ? enc->frame_size : 1152;
    if (!fifo || av_frame_get_buffer(ef, 0) < 0) {
      av_channel_layout_uninit(&dst_layout);
      goto done;
    }

    auto pull_enc = [&]() {
      for (;;) {
        const int r = avcodec_receive_packet(enc, op);
        if (r == AVERROR(EAGAIN) || r == AVERROR_EOF)
          return true;
        if (r < 0)
          return false;
        if (op->size > 0 && op->size <= 2048)
          push(op->data, (unsigned)op->size, user);
        av_packet_unref(op);
      }
    };
    auto drain_fifo = [&]() {
      const int need = ef->nb_samples;
      while (av_audio_fifo_size(fifo) >= need) {
        if (av_frame_make_writable(ef) < 0)
          return false;
        if (av_audio_fifo_read(fifo, (void **)ef->data, need) < need)
          return false;
        ef->nb_samples = need;
        int r;
        while ((r = avcodec_send_frame(enc, ef)) == AVERROR(EAGAIN)) {
          if (!pull_enc())
            return false;
        }
        if (r < 0)
          return false;
        if (!pull_enc())
          return false;
      }
      return true;
    };
    uint8_t *conv_p[8] = {};
    int conv_ls = 0;
    int conv_cap = 0;

    auto pull_dec = [&]() {
      for (;;) {
        const int r = avcodec_receive_frame(dec, fr);
        if (r == AVERROR(EAGAIN) || r == AVERROR_EOF)
          return true;
        if (r < 0)
          return false;
        AVChannelLayout in_layout = {};
        if (av_channel_layout_copy(&in_layout, &fr->ch_layout) < 0 || in_layout.nb_channels <= 0)
          av_channel_layout_default(&in_layout, 2);
        if (!swr) {
          if (swr_alloc_set_opts2(&swr, &dst_layout, enc->sample_fmt, enc->sample_rate, &in_layout,
                                  (AVSampleFormat)fr->format, fr->sample_rate, 0, nullptr) < 0 ||
              !swr || swr_init(swr) < 0) {
            av_channel_layout_uninit(&in_layout);
            av_frame_unref(fr);
            return false;
          }
        }
        av_channel_layout_uninit(&in_layout);
        const int need_cap = fr->nb_samples + 1024;
        if (need_cap > conv_cap) {
          av_freep(&conv_p[0]);
          conv_cap = std::max(need_cap, 8192);
          if (av_samples_alloc(conv_p, &conv_ls, 2, conv_cap, enc->sample_fmt, 0) < 0) {
            conv_cap = 0;
            av_frame_unref(fr);
            return false;
          }
        }
        const int got =
            swr_convert(swr, conv_p, conv_cap, (const uint8_t **)fr->extended_data, fr->nb_samples);
        bool step_ok = true;
        if (got > 0 && av_audio_fifo_write(fifo, (void **)conv_p, got) < got)
          step_ok = false;
        av_frame_unref(fr);
        if (!step_ok || !drain_fifo())
          return false;
      }
    };

    bool ok = true;
    while (ok && !(stop && stop(user)) && av_read_frame(fmt, pkt) >= 0) {
      if (pkt->stream_index != aindex) {
        av_packet_unref(pkt);
        continue;
      }
      int r;
      while ((r = avcodec_send_packet(dec, pkt)) == AVERROR(EAGAIN)) {
        if (!pull_dec()) {
          ok = false;
          break;
        }
      }
      av_packet_unref(pkt);
      if (!ok || r < 0 || !pull_dec()) {
        ok = false;
        break;
      }
    }
    if (ok && !(stop && stop(user))) {
      avcodec_send_packet(dec, nullptr);
      if (!pull_dec())
        ok = false;
    }
    if (ok && swr) {
      uint8_t *outp[8] = {};
      int ls = 0;
      if (av_samples_alloc(outp, &ls, 2, 8192, enc->sample_fmt, 0) >= 0) {
        for (;;) {
          const int got = swr_convert(swr, outp, 8192, nullptr, 0);
          if (got <= 0)
            break;
          av_audio_fifo_write(fifo, (void **)outp, got);
        }
        av_freep(&outp[0]);
      }
      ok = drain_fifo();
    }
    if (ok && fifo && av_audio_fifo_size(fifo) > 0) {
      const int left = av_audio_fifo_size(fifo);
      if (av_frame_make_writable(ef) >= 0 && av_audio_fifo_read(fifo, (void **)ef->data, left) == left) {
        ef->nb_samples = left;
        avcodec_send_frame(enc, ef);
        pull_enc();
      }
    }
    if (ok) {
      avcodec_send_frame(enc, nullptr);
      if (!pull_enc())
        ok = false;
    }
    av_freep(&conv_p[0]);
    av_channel_layout_uninit(&dst_layout);
    rc = ok ? 0 : -1;
  }

done:
  av_audio_fifo_free(fifo);
  swr_free(&swr);
  av_packet_free(&op);
  av_packet_free(&pkt);
  av_frame_free(&ef);
  av_frame_free(&fr);
  avcodec_free_context(&enc);
  avcodec_free_context(&dec);
  avformat_close_input(&fmt);
  return rc;
}

}  // namespace xvidgpu
