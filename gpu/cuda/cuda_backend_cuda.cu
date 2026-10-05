#include "gpu_backend.hpp"
#include "me_dct_kernels.cuh"
#include <cuda_runtime.h>
#include <memory>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace xvidgpu {

class CudaBuffer : public GpuBuffer {
public:
  explicit CudaBuffer(size_t n) : bytes_(n) { cudaMalloc(&ptr_, n); }
  ~CudaBuffer() override {
    if (ptr_)
      cudaFree(ptr_);
    ptr_ = nullptr;
  }
  void *ptr() const override { return ptr_; }
  size_t bytes() const override { return bytes_; }

private:
  void *ptr_ = nullptr;
  size_t bytes_;
};

class CudaBackend : public GpuBackend {
public:
  ~CudaBackend() override {
    if (prof_) {
      std::fprintf(stderr, "prof gpu me kernels   %8.3f s in %d calls\n", prof_ms_ / 1000.0,
                   prof_calls_);
      cudaEventDestroy(ev0_);
      cudaEventDestroy(ev1_);
    }
    free_me();
    for (BSlot &s : bslot_) {
      if (s.done)
        cudaEventDestroy(s.done);
      for (cudaEvent_t e : s.ev)
        if (e)
          cudaEventDestroy(e);
    }
    free_dct();
    if (stream_)
      cudaStreamDestroy(stream_);
  }

  bool init() override {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1)
      return false;
    if (cudaSetDevice(0) != cudaSuccess)
      return false;
    prof_ = std::getenv("XVIDGPU_PROF") != nullptr;
    if (prof_) {
      cudaEventCreate(&ev0_);
      cudaEventCreate(&ev1_);
    }
    return cudaStreamCreate(&stream_) == cudaSuccess;
  }

  std::unique_ptr<GpuBuffer> alloc(size_t bytes) override {
    if (bytes == 0)
      return nullptr;
    std::unique_ptr<CudaBuffer> b(new CudaBuffer(bytes));
    if (b->ptr() == nullptr)
      return nullptr;
    return std::move(b);
  }

  bool copy_to_device(GpuBuffer &buf, const void *host_src, size_t bytes) override {
    if (buf.bytes() < bytes)
      return false;
    return cudaMemcpy(buf.ptr(), host_src, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
  }

  bool copy_to_host(void *host_dst, const GpuBuffer &buf, size_t bytes) override {
    if (buf.bytes() < bytes)
      return false;
    return cudaMemcpy(host_dst, buf.ptr(), bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
  }

  void run_me(unsigned int width, unsigned int height,
              GpuBuffer *current, GpuBuffer *reference,
              GpuBuffer *motion_vectors) override {
    if (!current || !reference || !motion_vectors)
      return;
    cuda::launch_me_16x16(
        (const unsigned char *)current->ptr(),
        (const unsigned char *)reference->ptr(),
        (int)width, (int)height, (int)width,
        (int *)motion_vectors->ptr(), nullptr, 16, 0, stream_);
    cudaStreamSynchronize(stream_);
  }

  void run_dct_8x8(GpuBuffer *blocks, int num_blocks) override {
    if (!blocks || num_blocks <= 0)
      return;
    cuda::launch_dct_8x8((float *)blocks->ptr(), num_blocks);
    cudaDeviceSynchronize();
  }

  bool upload_reference(const unsigned char *y, const unsigned char *u, const unsigned char *v,
                        int w, int h, int stride) override {
    if (!upload_plane(y, w, h, stride, d_ref_, h_ref_))
      return false;
    if (u && v)
      chroma_ready_ = upload_chroma(u, v, w, h, d_ref_u_, d_ref_v_, h_ref_u_, h_ref_v_);
    ref_ready_ = true;
    return true;
  }

  bool start_estimate_motion(const unsigned char *cur, const unsigned char *ref,
                             int w, int h, int stride, int range, int skip_sad,
                             const unsigned char *cur_u, const unsigned char *cur_v) override {
    if (ref && !upload_reference(ref, nullptr, nullptr, w, h, stride))
      return false;
    if (!ref_ready_ || !upload_plane(cur, w, h, stride, d_cur_, h_cur_))
      return false;
    if (cur_u && cur_v)
      cur_chroma_ = upload_chroma(cur_u, cur_v, w, h, d_cur_u_, d_cur_v_, h_cur_u_, h_cur_v_);
    else
      cur_chroma_ = false;
    if (prof_) cudaEventRecord(ev0_, stream_);
    cuda::launch_me_16x16(d_cur_, d_ref_, w, h, stride, d_mv_, d_sad_, range,
                          skip_sad > 0 ? skip_sad : 0, stream_);
    if (prof_) cudaEventRecord(ev1_, stream_);
    if (cudaGetLastError() != cudaSuccess)
      return false;
    me_w_ = w;
    me_h_ = h;
    me_stride_ = stride;
    return queue_results((w >> 4) * (h >> 4), 1);
  }

  bool finish_estimate_motion(int *mv_xy, int *sad_out) override {
    if (!pending_ || !mv_xy || pending_sets_ != 1)
      return false;
    return take_results(mv_xy, sad_out, nullptr, nullptr);
  }

  bool rd_inter_cands(const int *dx, const int *dy, int nmb, int nper, int q, float *dist,
                      int *bits, int *cbp) override {
    if (!ref_ready_ || !cur_chroma_ || !chroma_ready_ || !dx || !dy || nmb <= 0 || nper <= 0 ||
        nmb > (int)mb_count_ || !dist || !bits || !cbp)
      return false;
    const size_t n = (size_t)nmb * (size_t)nper;
    if (!ensure_rd(n))
      return false;
    if (cudaMemcpyAsync(d_rd_dx_, dx, n * sizeof(int), cudaMemcpyHostToDevice, stream_) !=
            cudaSuccess ||
        cudaMemcpyAsync(d_rd_dy_, dy, n * sizeof(int), cudaMemcpyHostToDevice, stream_) !=
            cudaSuccess)
      return false;
    cuda::launch_rd_inter(d_cur_, d_ref_, d_cur_u_, d_ref_u_, d_cur_v_, d_ref_v_, me_w_, me_h_,
                          me_stride_, q, d_rd_dx_, d_rd_dy_, nmb, nper, d_rd_d_, d_rd_bits_,
                          d_rd_cbp_, stream_);
    if (cudaMemcpyAsync(h_rd_d_, d_rd_d_, n * sizeof(float), cudaMemcpyDeviceToHost, stream_) !=
            cudaSuccess ||
        cudaMemcpyAsync(h_rd_bits_, d_rd_bits_, n * sizeof(int), cudaMemcpyDeviceToHost, stream_) !=
            cudaSuccess ||
        cudaMemcpyAsync(h_rd_cbp_, d_rd_cbp_, n * sizeof(int), cudaMemcpyDeviceToHost, stream_) !=
            cudaSuccess)
      return false;
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
      return false;
    std::memcpy(dist, h_rd_d_, n * sizeof(float));
    std::memcpy(bits, h_rd_bits_, n * sizeof(int));
    std::memcpy(cbp, h_rd_cbp_, n * sizeof(int));
    return true;
  }

  bool start_b_me(int slot, int dir, const unsigned char *cur, int w, int h, int stride,
                  int range, int skip_sad) override {
    if (slot < 0 || slot >= kBSlots || (dir != 0 && dir != 1) || !ref_ready_)
      return false;
    BSlot &s = bslot_[slot];
    const int mb = (w >> 4) * (h >> 4);
    if (dir == 0) {
      const size_t plane = (size_t)w * h;
      if (!cur || stride != w || (w & 15) || (h & 15) || plane > plane_bytes_ ||
          (size_t)mb > mb_count_ || !ensure_slot(s))
        return false;
      /* A slot that was started but never finished may still be reading its staging buffer. */
      if (s.started && cudaStreamSynchronize(stream_) != cudaSuccess)
        return false;
      std::memcpy(s.h_cur, cur, plane);
      if (cudaMemcpyAsync(s.d_cur, s.h_cur, plane, cudaMemcpyHostToDevice, stream_) !=
          cudaSuccess)
        return false;
      s.started = 0;
    } else if (!(s.started & 1)) {
      return false;
    }
    if (prof_) cudaEventRecord(s.ev[dir * 2], stream_);
    cuda::launch_me_16x16(s.d_cur, d_ref_, w, h, stride, s.d_mv + dir * mb * 2, s.d_sad + dir * mb,
                          range, skip_sad > 0 ? skip_sad : 0, stream_);
    if (prof_) cudaEventRecord(s.ev[dir * 2 + 1], stream_);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(s.h_out + dir * mb * 2, s.d_mv + dir * mb * 2, mb * 2 * sizeof(int),
                        cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaMemcpyAsync(s.h_out + mb * 4 + dir * mb, s.d_sad + dir * mb, mb * sizeof(int),
                        cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
      return false;
    if (dir == 1 && cudaEventRecord(s.done, stream_) != cudaSuccess)
      return false;
    s.mb = mb;
    s.started |= 1 << dir;
    return true;
  }

  bool finish_b_me(int slot, int *mv_fwd, int *sad_fwd, int *mv_bwd, int *sad_bwd) override {
    if (slot < 0 || slot >= kBSlots)
      return false;
    BSlot &s = bslot_[slot];
    const bool both = s.started == 3;
    if (!both || cudaEventSynchronize(s.done) != cudaSuccess) {
      if (s.started)
        cudaStreamSynchronize(stream_);
      s.started = 0;
      return false;
    }
    s.started = 0;
    if (prof_) {
      for (int d = 0; d < 2; d++) {
        float ms = 0.f;
        cudaEventElapsedTime(&ms, s.ev[d * 2], s.ev[d * 2 + 1]);
        prof_ms_ += ms;
      }
      prof_calls_ += 2;
    }
    const size_t mb = (size_t)s.mb;
    std::memcpy(mv_fwd, s.h_out, mb * 2 * sizeof(int));
    std::memcpy(mv_bwd, s.h_out + mb * 2, mb * 2 * sizeof(int));
    if (sad_fwd) std::memcpy(sad_fwd, s.h_out + mb * 4, mb * sizeof(int));
    if (sad_bwd) std::memcpy(sad_bwd, s.h_out + mb * 5, mb * sizeof(int));
    return true;
  }

  bool estimate_motion(const unsigned char *cur, const unsigned char *ref,
                       int w, int h, int stride, int range, int skip_sad,
                       int *mv_xy, int *sad_out) override {
    if (!start_estimate_motion(cur, ref, w, h, stride, range, skip_sad, nullptr, nullptr))
      return false;
    return finish_estimate_motion(mv_xy, sad_out);
  }

  bool transform_dct(float *blocks, int num_blocks) override {
    if (!blocks || num_blocks <= 0)
      return false;
    const size_t n = (size_t)num_blocks * 64;
    if (!ensure_dct(n))
      return false;
    if (cudaMemcpy(d_dct_, blocks, n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
      return false;
    cuda::launch_dct_8x8(d_dct_, num_blocks);
    if (cudaGetLastError() != cudaSuccess)
      return false;
    return cudaMemcpy(blocks, d_dct_, n * sizeof(float), cudaMemcpyDeviceToHost) ==
           cudaSuccess;
  }

  bool supports_me() const override { return true; }
  bool supports_dct() const override { return true; }

private:
  /* One B-VOP in flight: its luma, forward + backward results, and the event after both. */
  struct BSlot {
    unsigned char *d_cur = nullptr, *h_cur = nullptr;
    int *d_mv = nullptr, *d_sad = nullptr, *h_out = nullptr;
    cudaEvent_t done = nullptr, ev[4] = {};
    int mb = 0;
    int started = 0; /* bit 0 forward queued, bit 1 backward queued */
    size_t plane = 0, mbs = 0;
  };

  unsigned char *d_cur_ = nullptr;
  unsigned char *d_ref_ = nullptr;
  unsigned char *d_cur_u_ = nullptr, *d_cur_v_ = nullptr, *d_ref_u_ = nullptr, *d_ref_v_ = nullptr;
  int *d_mv_ = nullptr;
  int *d_sad_ = nullptr;
  unsigned char *h_cur_ = nullptr, *h_ref_ = nullptr;
  unsigned char *h_cur_u_ = nullptr, *h_cur_v_ = nullptr, *h_ref_u_ = nullptr, *h_ref_v_ = nullptr;
  int *h_out_ = nullptr;
  int *d_rd_dx_ = nullptr, *d_rd_dy_ = nullptr, *d_rd_bits_ = nullptr, *d_rd_cbp_ = nullptr;
  float *d_rd_d_ = nullptr;
  int *h_rd_bits_ = nullptr, *h_rd_cbp_ = nullptr;
  float *h_rd_d_ = nullptr;
  size_t rd_n_ = 0;
  BSlot bslot_[kBSlots];
  float *d_dct_ = nullptr;
  size_t plane_bytes_ = 0;
  size_t chroma_bytes_ = 0;
  size_t mb_count_ = 0;
  size_t dct_floats_ = 0;
  bool ref_ready_ = false;
  bool chroma_ready_ = false;
  bool cur_chroma_ = false;
  int me_w_ = 0, me_h_ = 0, me_stride_ = 0;
  cudaStream_t stream_ = nullptr;
  bool pending_ = false;
  int pending_mb_ = 0;
  int pending_sets_ = 0;
  bool prof_ = false;
  cudaEvent_t ev0_ = nullptr, ev1_ = nullptr;
  double prof_ms_ = 0.0;
  int prof_calls_ = 0;

  bool upload_plane(const unsigned char *src, int w, int h, int stride, unsigned char *&dev,
                    unsigned char *&host) {
    if (!src || w < 16 || h < 16 || (w & 15) || (h & 15) || stride != w)
      return false;
    if (!ensure_me((size_t)w * (size_t)h, (size_t)((w >> 4) * (h >> 4))))
      return false;
    /* The previous async copy out of this staging buffer may still be in flight. */
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
      return false;
    std::memcpy(host, src, plane_bytes_);
    return cudaMemcpyAsync(dev, host, plane_bytes_, cudaMemcpyHostToDevice, stream_) ==
           cudaSuccess;
  }

  bool upload_chroma(const unsigned char *u, const unsigned char *v, int w, int h,
                     unsigned char *d_u, unsigned char *d_v, unsigned char *h_u,
                     unsigned char *h_v) {
    if (!u || !v || !d_u || !d_v || !h_u || !h_v)
      return false;
    const size_t n = (size_t)(w / 2) * (size_t)(h / 2);
    if (n != chroma_bytes_)
      return false;
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
      return false;
    std::memcpy(h_u, u, n);
    std::memcpy(h_v, v, n);
    return cudaMemcpyAsync(d_u, h_u, n, cudaMemcpyHostToDevice, stream_) == cudaSuccess &&
           cudaMemcpyAsync(d_v, h_v, n, cudaMemcpyHostToDevice, stream_) == cudaSuccess;
  }

  bool queue_results(int mb, int sets) {
    const size_t n = (size_t)mb * sets;
    if (cudaMemcpyAsync(h_out_, d_mv_, n * 2 * sizeof(int), cudaMemcpyDeviceToHost, stream_) !=
            cudaSuccess ||
        cudaMemcpyAsync(h_out_ + n * 2, d_sad_, n * sizeof(int), cudaMemcpyDeviceToHost,
                        stream_) != cudaSuccess)
      return false;
    pending_mb_ = mb;
    pending_sets_ = sets;
    pending_ = true;
    return true;
  }

  bool take_results(int *mv0, int *sad0, int *mv1, int *sad1) {
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
      return false;
    pending_ = false;
    if (prof_) {
      float ms = 0.f;
      cudaEventElapsedTime(&ms, ev0_, ev1_);
      prof_ms_ += ms;
      prof_calls_++;
    }
    const size_t mb = (size_t)pending_mb_, n = mb * pending_sets_;
    const int *mv = h_out_, *sad = h_out_ + n * 2;
    std::memcpy(mv0, mv, mb * 2 * sizeof(int));
    if (sad0) std::memcpy(sad0, sad, mb * sizeof(int));
    if (pending_sets_ > 1) {
      std::memcpy(mv1, mv + mb * 2, mb * 2 * sizeof(int));
      if (sad1) std::memcpy(sad1, sad + mb, mb * sizeof(int));
    }
    return true;
  }

  void free_slot(BSlot &s) {
    cudaFree(s.d_cur);
    cudaFree(s.d_mv);
    cudaFree(s.d_sad);
    cudaFreeHost(s.h_cur);
    cudaFreeHost(s.h_out);
    s.d_cur = s.h_cur = nullptr;
    s.d_mv = s.d_sad = s.h_out = nullptr;
    s.plane = s.mbs = 0;
    s.started = 0;
  }

  bool ensure_slot(BSlot &s) {
    if (!s.done) {
      if (cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming) != cudaSuccess)
        return false;
      for (int i = 0; prof_ && i < 4; i++)
        cudaEventCreate(&s.ev[i]);
    }
    if (s.plane == plane_bytes_ && s.mbs == mb_count_ && s.d_cur)
      return true;
    free_slot(s);
    if (cudaMalloc(&s.d_cur, plane_bytes_) != cudaSuccess ||
        cudaHostAlloc(&s.h_cur, plane_bytes_, cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&s.d_mv, mb_count_ * 4 * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&s.d_sad, mb_count_ * 2 * sizeof(int)) != cudaSuccess ||
        cudaHostAlloc(&s.h_out, mb_count_ * 6 * sizeof(int), cudaHostAllocDefault) !=
            cudaSuccess) {
      free_slot(s);
      return false;
    }
    s.plane = plane_bytes_;
    s.mbs = mb_count_;
    return true;
  }

  void free_me() {
    cudaStreamSynchronize(stream_);
    cudaFree(d_cur_);
    cudaFree(d_ref_);
    cudaFree(d_cur_u_);
    cudaFree(d_cur_v_);
    cudaFree(d_ref_u_);
    cudaFree(d_ref_v_);
    cudaFree(d_mv_);
    cudaFree(d_sad_);
    cudaFreeHost(h_cur_);
    cudaFreeHost(h_ref_);
    cudaFreeHost(h_cur_u_);
    cudaFreeHost(h_cur_v_);
    cudaFreeHost(h_ref_u_);
    cudaFreeHost(h_ref_v_);
    cudaFreeHost(h_out_);
    cudaFree(d_rd_dx_);
    cudaFree(d_rd_dy_);
    cudaFree(d_rd_d_);
    cudaFree(d_rd_bits_);
    cudaFree(d_rd_cbp_);
    cudaFreeHost(h_rd_d_);
    cudaFreeHost(h_rd_bits_);
    cudaFreeHost(h_rd_cbp_);
    for (BSlot &s : bslot_)
      free_slot(s);
    d_cur_ = d_ref_ = d_cur_u_ = d_cur_v_ = d_ref_u_ = d_ref_v_ = nullptr;
    h_cur_ = h_ref_ = h_cur_u_ = h_cur_v_ = h_ref_u_ = h_ref_v_ = nullptr;
    h_out_ = nullptr;
    d_mv_ = d_sad_ = nullptr;
    d_rd_dx_ = d_rd_dy_ = d_rd_bits_ = d_rd_cbp_ = nullptr;
    d_rd_d_ = h_rd_d_ = nullptr;
    h_rd_bits_ = h_rd_cbp_ = nullptr;
    plane_bytes_ = chroma_bytes_ = 0;
    mb_count_ = 0;
    rd_n_ = 0;
    ref_ready_ = chroma_ready_ = cur_chroma_ = false;
  }

  void free_dct() {
    cudaFree(d_dct_);
    d_dct_ = nullptr;
    dct_floats_ = 0;
  }

  bool ensure_me(size_t plane, size_t mb) {
    if (plane > plane_bytes_) {
      if (plane_bytes_)
        free_me();
      if (cudaMalloc(&d_cur_, plane) != cudaSuccess || cudaMalloc(&d_ref_, plane) != cudaSuccess ||
          cudaHostAlloc(&h_cur_, plane, cudaHostAllocDefault) != cudaSuccess ||
          cudaHostAlloc(&h_ref_, plane, cudaHostAllocDefault) != cudaSuccess)
        return false;
      const size_t ch = plane / 4;
      if (cudaMalloc(&d_cur_u_, ch) != cudaSuccess || cudaMalloc(&d_cur_v_, ch) != cudaSuccess ||
          cudaMalloc(&d_ref_u_, ch) != cudaSuccess || cudaMalloc(&d_ref_v_, ch) != cudaSuccess ||
          cudaHostAlloc(&h_cur_u_, ch, cudaHostAllocDefault) != cudaSuccess ||
          cudaHostAlloc(&h_cur_v_, ch, cudaHostAllocDefault) != cudaSuccess ||
          cudaHostAlloc(&h_ref_u_, ch, cudaHostAllocDefault) != cudaSuccess ||
          cudaHostAlloc(&h_ref_v_, ch, cudaHostAllocDefault) != cudaSuccess)
        return false;
      plane_bytes_ = plane;
      chroma_bytes_ = ch;
    }
    if (mb > mb_count_) {
      cudaFree(d_mv_);
      cudaFree(d_sad_);
      cudaFreeHost(h_out_);
      d_mv_ = d_sad_ = h_out_ = nullptr;
      if (cudaMalloc(&d_mv_, mb * 2 * sizeof(int)) != cudaSuccess ||
          cudaMalloc(&d_sad_, mb * sizeof(int)) != cudaSuccess ||
          cudaHostAlloc(&h_out_, mb * 3 * sizeof(int), cudaHostAllocDefault) != cudaSuccess)
        return false;
      mb_count_ = mb;
    }
    return d_cur_ && d_ref_ && d_mv_ && d_sad_ && h_out_;
  }

  bool ensure_rd(size_t n) {
    if (n <= rd_n_ && d_rd_dx_)
      return true;
    cudaFree(d_rd_dx_);
    cudaFree(d_rd_dy_);
    cudaFree(d_rd_d_);
    cudaFree(d_rd_bits_);
    cudaFree(d_rd_cbp_);
    cudaFreeHost(h_rd_d_);
    cudaFreeHost(h_rd_bits_);
    cudaFreeHost(h_rd_cbp_);
    d_rd_dx_ = d_rd_dy_ = d_rd_bits_ = d_rd_cbp_ = nullptr;
    d_rd_d_ = h_rd_d_ = nullptr;
    h_rd_bits_ = h_rd_cbp_ = nullptr;
    rd_n_ = 0;
    if (cudaMalloc(&d_rd_dx_, n * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&d_rd_dy_, n * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&d_rd_d_, n * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_rd_bits_, n * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&d_rd_cbp_, n * sizeof(int)) != cudaSuccess ||
        cudaHostAlloc(&h_rd_d_, n * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_rd_bits_, n * sizeof(int), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_rd_cbp_, n * sizeof(int), cudaHostAllocDefault) != cudaSuccess)
      return false;
    rd_n_ = n;
    return true;
  }

  bool ensure_dct(size_t floats) {
    if (floats <= dct_floats_ && d_dct_)
      return true;
    cudaFree(d_dct_);
    d_dct_ = nullptr;
    if (cudaMalloc(&d_dct_, floats * sizeof(float)) != cudaSuccess)
      return false;
    dct_floats_ = floats;
    return true;
  }
};

std::unique_ptr<GpuBackend> create_cuda_backend() {
  auto b = std::make_unique<CudaBackend>();
  if (!b->init())
    return nullptr;
  return std::move(b);
}

}  // namespace xvidgpu
