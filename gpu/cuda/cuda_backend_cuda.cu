#include "gpu_backend.hpp"
#include "me_dct_kernels.cuh"
#include "mpeg4_syntax.hpp"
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
    for (int i = 0; i < npin_; i++)
      cudaHostUnregister(pins_[i].p);
    npin_ = 0;
    if (prof_) {
      std::fprintf(stderr, "prof gpu me kernels   %8.3f s in %d calls\n", prof_ms_ / 1000.0,
                   prof_calls_);
      std::fprintf(stderr, "prof gpu rd kernel    %8.3f s in %d calls\n", rd_ms_ / 1000.0,
                   rd_calls_);
      std::fprintf(stderr, "prof gpu chroma       %8.3f s in %d calls\n", ch_ms_ / 1000.0,
                   ch_calls_);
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
    cudaFree(d_pre_y_);
    cudaFree(d_pre_u_);
    cudaFree(d_pre_v_);
    cudaFree(d_pre_mv_);
    cudaFree(d_pre_mv_src_);
    cudaFree(d_pre_sad_);
    cudaFreeHost(h_pre_y_);
    cudaFreeHost(h_pre_u_);
    cudaFreeHost(h_pre_v_);
    cudaFreeHost(h_pre_out_);
    if (stream_pre_)
      cudaStreamDestroy(stream_pre_);
    if (recon_ev_)
      cudaEventDestroy(recon_ev_);
    if (gather_ev_)
      cudaEventDestroy(gather_ev_);
    if (up_cur_ev_)
      cudaEventDestroy(up_cur_ev_);
    if (up_ref_ev_)
      cudaEventDestroy(up_ref_ev_);
    if (up_ch_ev_)
      cudaEventDestroy(up_ch_ev_);
    if (me_done_)
      cudaEventDestroy(me_done_);
    if (rd_done_)
      cudaEventDestroy(rd_done_);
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
    if (cudaStreamCreate(&stream_) != cudaSuccess)
      return false;
    cudaStreamCreate(&stream_pre_);
    cudaEventCreateWithFlags(&recon_ev_, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&gather_ev_, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&up_cur_ev_, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&up_ref_ev_, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&up_ch_ev_, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&me_done_, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&rd_done_, cudaEventDisableTiming);
    return true;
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
    chroma_ready_ = false;
    if (u && v)
      chroma_ready_ = upload_chroma(u, v, w, h, d_ref_u_, d_ref_v_, h_ref_u_, h_ref_v_);
    ref_ready_ = true;
    return true;
  }

  bool start_estimate_motion(const unsigned char *cur, const unsigned char *ref,
                             int w, int h, int stride, int range, int skip_sad,
                             const unsigned char *cur_u, const unsigned char *cur_v,
                             int chroma_lambda) override {
    if (ref && !upload_reference(ref, nullptr, nullptr, w, h, stride))
      return false;
    if (!ref_ready_ || !h_cur_base_ || !d_cur_base_)
      return false;
    const size_t plane = (size_t)w * (size_t)h;
    const size_t ch = plane / 4;
    const bool packed = cur_u && cur_v && cur_u == cur + plane && cur_v == cur_u + ch;
    size_t bytes = plane;
    cur_chroma_ = cur_u && cur_v;
    if (cur_chroma_)
      bytes = plane + 2 * ch;
    const unsigned char *src = cur;
    if (!(packed || !cur_chroma_) || !range_pinned(cur, bytes)) {
      if (up_cur_ev_ && cudaEventSynchronize(up_cur_ev_) != cudaSuccess)
        return false;
      std::memcpy(h_cur_, cur, plane);
      if (cur_chroma_) {
        std::memcpy(h_cur_u_, cur_u, ch);
        std::memcpy(h_cur_v_, cur_v, ch);
      }
      src = h_cur_base_;
    }
    if (cudaMemcpyAsync(d_cur_base_, src, bytes, cudaMemcpyHostToDevice, stream_) !=
        cudaSuccess)
      return false;
    if (up_cur_ev_)
      cudaEventRecord(up_cur_ev_, stream_);
    if (prof_) cudaEventRecord(ev0_, stream_);
    const bool do_chroma = chroma_lambda >= 0 && cur_chroma_ && chroma_ready_ && d_mv_src_ && d_sad_out_;
    int *me_mv = do_chroma ? d_mv_src_ : d_mv_;
    int *me_sad = do_chroma ? d_sad_out_ : d_sad_;
    cuda::launch_me_16x16(d_cur_, d_ref_, w, h, stride, me_mv, me_sad, range,
                          skip_sad > 0 ? skip_sad : 0, stream_);
    if (prof_) cudaEventRecord(ev1_, stream_);
    if (cudaGetLastError() != cudaSuccess)
      return false;
    me_w_ = w;
    me_h_ = h;
    me_stride_ = stride;
    chroma_queued_ = false;
    if (do_chroma) {
      cuda::launch_chroma_refine(d_cur_, d_ref_, d_cur_u_, d_ref_u_, d_cur_v_, d_ref_v_, w, h,
                                 stride, d_mv_src_, d_sad_out_, d_mv_, d_sad_, chroma_lambda,
                                 stream_);
      chroma_queued_ = true;
    }
    return queue_results((w >> 4) * (h >> 4), 1);
  }

  bool finish_estimate_motion(int *mv_xy, int *sad_out) override {
    if (!pending_ || !mv_xy || pending_sets_ != 1)
      return false;
    const bool ok = take_results(mv_xy, sad_out, nullptr, nullptr);
    if (ok && prof_ && chroma_queued_) {
      float ms = 0.f;
      cudaEventElapsedTime(&ms, ev0_, ev1_);
      ch_ms_ += ms;
      ch_calls_++;
    }
    chroma_queued_ = false;
    return ok;
  }

  bool chroma_refine(int *mv_xy, int *sad, int nmb, int w, int h, int lambda) override {
    if (!mv_xy || !sad || nmb <= 0 || !ref_ready_ || !cur_chroma_ || !chroma_ready_ ||
        nmb > (int)mb_count_ || !d_mv_src_)
      return false;
    if (cudaMemcpyAsync(d_mv_src_, d_mv_, (size_t)nmb * 2 * sizeof(int), cudaMemcpyDeviceToDevice,
                        stream_) != cudaSuccess)
      return false;
    if (prof_)
      cudaEventRecord(ev0_, stream_);
    cuda::launch_chroma_refine(d_cur_, d_ref_, d_cur_u_, d_ref_u_, d_cur_v_, d_ref_v_, w, h, w,
                               d_mv_src_, d_sad_, d_mv_, d_sad_out_, lambda, stream_);
    if (prof_)
      cudaEventRecord(ev1_, stream_);
    if (cudaMemcpyAsync(h_out_, d_mv_, (size_t)nmb * 2 * sizeof(int), cudaMemcpyDeviceToHost,
                        stream_) != cudaSuccess ||
        cudaMemcpyAsync(h_out_ + nmb * 2, d_sad_out_, (size_t)nmb * sizeof(int),
                        cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess)
      return false;
    std::memcpy(mv_xy, h_out_, (size_t)nmb * 2 * sizeof(int));
    std::memcpy(sad, h_out_ + (size_t)nmb * 2, (size_t)nmb * sizeof(int));
    if (prof_) {
      float ms = 0.f;
      cudaEventElapsedTime(&ms, ev0_, ev1_);
      ch_ms_ += ms;
      ch_calls_++;
    }
    return true;
  }

  bool launch_recon(const unsigned char *kind, const int *mv, const int *cbp,
                    const short *intra_coef, const int *intra_mb, int n_intra, int nmb, int w, int h,
                    int q) override {
    if (!kind || !mv || !cbp || nmb <= 0 || n_intra < 0 || q < 1 || !ref_ready_ || !chroma_ready_ ||
        !d_next_y_ || !d_lev_out_ || !d_rpack_ || !h_rpack_ || nmb > (int)mb_count_ ||
        nmb > (int)rd_nmb_ || (n_intra > 0 && (!intra_coef || !intra_mb)))
      return false;
    const size_t kind_bytes = ((size_t)nmb + 3u) & ~3u;
    unsigned char *hp = h_rpack_;
    std::memcpy(hp, kind, (size_t)nmb);
    if (kind_bytes > (size_t)nmb)
      std::memset(hp + nmb, 0, kind_bytes - (size_t)nmb);
    int *hmv = reinterpret_cast<int *>(hp + kind_bytes);
    std::memcpy(hmv, mv, (size_t)nmb * 2 * sizeof(int));
    int *hcbp = hmv + (size_t)nmb * 2;
    std::memcpy(hcbp, cbp, (size_t)nmb * sizeof(int));
    size_t bytes = kind_bytes + (size_t)nmb * 3 * sizeof(int);
    int *hidx = hcbp + nmb;
    short *hcoef = reinterpret_cast<short *>(hidx + nmb);
    if (n_intra > 0) {
      for (int i = 0; i < nmb; i++)
        hidx[i] = -1;
      for (int i = 0; i < n_intra; i++)
        hidx[intra_mb[i]] = i;
      std::memcpy(hcoef, intra_coef, (size_t)n_intra * 384 * sizeof(short));
      bytes = (size_t)(reinterpret_cast<unsigned char *>(hcoef + (size_t)n_intra * 384) - hp);
    }
    if (cudaMemcpyAsync(d_rpack_, hp, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
      return false;
    unsigned char *dk = d_rpack_;
    int *dmv = reinterpret_cast<int *>(d_rpack_ + kind_bytes);
    int *dcbp = dmv + (size_t)nmb * 2;
    int *didx = dcbp + nmb;
    short *dintra = reinterpret_cast<short *>(didx + nmb);
    cuda::launch_recon(d_ref_, d_ref_u_, d_ref_v_, d_next_y_, d_next_u_, d_next_v_, dk, dmv, dcbp,
                       d_lev_out_, n_intra > 0 ? dintra : nullptr, n_intra > 0 ? didx : nullptr, nmb,
                       q, w, h, stream_);
    const size_t ysz = (size_t)w * (size_t)h, csz = ysz / 4;
    if (cudaMemcpyAsync(h_rec_y_, d_next_y_, ysz, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaMemcpyAsync(h_rec_u_, d_next_u_, csz, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaMemcpyAsync(h_rec_v_, d_next_v_, csz, cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
      return false;
    if (recon_ev_ && cudaEventRecord(recon_ev_, stream_) != cudaSuccess)
      return false;
    recon_w_ = w;
    recon_h_ = h;
    recon_pending_ = true;
    std::swap(d_ref_, d_next_y_);
    std::swap(d_ref_u_, d_next_u_);
    std::swap(d_ref_v_, d_next_v_);
    recon_adopted_ = true;
    return true;
  }

  bool finish_recon(unsigned char *rec_y, unsigned char *rec_u, unsigned char *rec_v) override {
    if (!recon_pending_ || !rec_y || !rec_u || !rec_v)
      return false;
    if (recon_ev_) {
      if (cudaEventSynchronize(recon_ev_) != cudaSuccess) {
        recon_pending_ = false;
        return false;
      }
    } else if (cudaStreamSynchronize(stream_) != cudaSuccess) {
      recon_pending_ = false;
      return false;
    }
    const size_t ysz = (size_t)recon_w_ * (size_t)recon_h_;
    const size_t csz = ysz / 4;
    std::memcpy(rec_y, h_rec_y_, ysz);
    std::memcpy(rec_u, h_rec_u_, csz);
    std::memcpy(rec_v, h_rec_v_, csz);
    if (!recon_adopted_) {
      std::swap(d_ref_, d_next_y_);
      std::swap(d_ref_u_, d_next_u_);
      std::swap(d_ref_v_, d_next_v_);
    }
    recon_adopted_ = false;
    recon_pending_ = false;
    return true;
  }

  void bind_thread() override { cudaSetDevice(0); }

  bool ensure_preload(int w, int h) {
    const size_t plane = (size_t)w * (size_t)h;
    const size_t ch = plane / 4;
    const size_t mb = (size_t)(w >> 4) * (size_t)(h >> 4);
    if (stream_pre_ && pre_plane_ >= plane && pre_mb_ >= mb && d_pre_y_)
      return true;
    drop_preload_p_me();
    if (d_pre_y_) {
      cudaFree(d_pre_y_);
      cudaFree(d_pre_u_);
      cudaFree(d_pre_v_);
      cudaFree(d_pre_mv_);
      cudaFree(d_pre_sad_);
      cudaFree(d_pre_mv_src_);
      cudaFreeHost(h_pre_y_);
      cudaFreeHost(h_pre_u_);
      cudaFreeHost(h_pre_v_);
      cudaFreeHost(h_pre_out_);
      d_pre_y_ = d_pre_u_ = d_pre_v_ = h_pre_y_ = h_pre_u_ = h_pre_v_ = nullptr;
      d_pre_mv_ = d_pre_sad_ = d_pre_mv_src_ = h_pre_out_ = nullptr;
    }
    if (!stream_pre_ && cudaStreamCreate(&stream_pre_) != cudaSuccess)
      return false;
    if (cudaMalloc(&d_pre_y_, plane) != cudaSuccess || cudaMalloc(&d_pre_u_, ch) != cudaSuccess ||
        cudaMalloc(&d_pre_v_, ch) != cudaSuccess ||
        cudaHostAlloc(&h_pre_y_, plane, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_pre_u_, ch, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_pre_v_, ch, cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&d_pre_mv_, mb * 2 * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&d_pre_mv_src_, mb * 2 * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&d_pre_sad_, mb * sizeof(int)) != cudaSuccess ||
        cudaHostAlloc(&h_pre_out_, mb * 3 * sizeof(int), cudaHostAllocDefault) != cudaSuccess)
      return false;
    pre_plane_ = plane;
    pre_mb_ = mb;
    return true;
  }

  bool preload_p_me(const unsigned char *y, const unsigned char *u, const unsigned char *v, int w,
                    int h, int skip_sad, int chroma_lambda, bool use_next_ref) override {
    if (!y || !u || !v || w < 16 || h < 16 || (w & 15) || (h & 15) || !ref_ready_)
      return false;
    if (use_next_ref && (!recon_pending_ || !recon_ev_ || !d_next_y_))
      return false;
    if (!ensure_me(w, h) || !ensure_preload(w, h))
      return false;
    if (pre_pending_)
      drop_preload_p_me();
    const size_t plane = (size_t)w * (size_t)h, ch = plane / 4;
    const int nmb = (w >> 4) * (h >> 4);
    std::memcpy(h_pre_y_, y, plane);
    std::memcpy(h_pre_u_, u, ch);
    std::memcpy(h_pre_v_, v, ch);
    if (use_next_ref && cudaStreamWaitEvent(stream_pre_, recon_ev_, 0) != cudaSuccess)
      return false;
    if (cudaMemcpyAsync(d_pre_y_, h_pre_y_, plane, cudaMemcpyHostToDevice, stream_pre_) !=
            cudaSuccess ||
        cudaMemcpyAsync(d_pre_u_, h_pre_u_, ch, cudaMemcpyHostToDevice, stream_pre_) !=
            cudaSuccess ||
        cudaMemcpyAsync(d_pre_v_, h_pre_v_, ch, cudaMemcpyHostToDevice, stream_pre_) !=
            cudaSuccess)
      return false;
    unsigned char *ref = use_next_ref ? d_next_y_ : d_ref_;
    unsigned char *refu = use_next_ref ? d_next_u_ : d_ref_u_;
    unsigned char *refv = use_next_ref ? d_next_v_ : d_ref_v_;
    cuda::launch_me_16x16(d_pre_y_, ref, w, h, w, d_pre_mv_, d_pre_sad_, 48,
                          skip_sad > 0 ? skip_sad : 0, stream_pre_);
    if (chroma_lambda >= 0 && refu && refv && chroma_ready_) {
      if (cudaMemcpyAsync(d_pre_mv_src_, d_pre_mv_, (size_t)nmb * 2 * sizeof(int),
                          cudaMemcpyDeviceToDevice, stream_pre_) != cudaSuccess)
        return false;
      cuda::launch_chroma_refine(d_pre_y_, ref, d_pre_u_, refu, d_pre_v_, refv, w, h, w,
                                 d_pre_mv_src_, d_pre_sad_, d_pre_mv_, d_pre_sad_, chroma_lambda,
                                 stream_pre_);
      pre_chroma_ = true;
    } else {
      pre_chroma_ = false;
    }
    if (cudaMemcpyAsync(h_pre_out_, d_pre_mv_, (size_t)nmb * 2 * sizeof(int),
                        cudaMemcpyDeviceToHost, stream_pre_) != cudaSuccess ||
        cudaMemcpyAsync(h_pre_out_ + (size_t)nmb * 2, d_pre_sad_, (size_t)nmb * sizeof(int),
                        cudaMemcpyDeviceToHost, stream_pre_) != cudaSuccess)
      return false;
    pre_pending_ = true;
    pre_nmb_ = nmb;
    return cudaGetLastError() == cudaSuccess;
  }

  bool finish_preload_p_me(int *mv_xy, int *sad_out) override {
    if (!pre_pending_ || !mv_xy || !sad_out)
      return false;
    if (cudaStreamSynchronize(stream_pre_) != cudaSuccess) {
      pre_pending_ = false;
      return false;
    }
    pre_pending_ = false;
    const size_t nmb = (size_t)pre_nmb_;
    std::memcpy(mv_xy, h_pre_out_, nmb * 2 * sizeof(int));
    std::memcpy(sad_out, h_pre_out_ + nmb * 2, nmb * sizeof(int));
    return true;
  }

  void drop_preload_p_me() override {
    if (!pre_pending_)
      return;
    if (stream_pre_)
      cudaStreamSynchronize(stream_pre_);
    pre_pending_ = false;
  }

  bool start_rd_inter(const int *dx, const int *dy, int nmb, int nper, int q) override {
    if (!ref_ready_ || !cur_chroma_ || !chroma_ready_ ||
        nmb <= 0 || nper <= 0 || nmb > (int)mb_count_ || q < 1)
      return false;
    const size_t n = (size_t)nmb * (size_t)nper;
    if (!ensure_rd(nmb, nper))
      return false;
    if (!len_ready_) {
      unsigned char table[2 * 64 * 64];
      mpeg4_copy_inter_rl_len(table);
      cuda::upload_inter_rl_len(table);
      len_ready_ = true;
    }
    const bool use_dev_mv = (!dx || !dy) && nper == 3 && d_mv_ && d_sad_;
    if (!use_dev_mv) {
      if (!dx || !dy)
        return false;
      std::memcpy(h_rd_dx_, dx, n * sizeof(int));
      std::memcpy(h_rd_dy_, dy, n * sizeof(int));
      if (cudaMemcpyAsync(d_rd_dx_, h_rd_dx_, n * sizeof(int), cudaMemcpyHostToDevice, stream_) !=
              cudaSuccess ||
          cudaMemcpyAsync(d_rd_dy_, h_rd_dy_, n * sizeof(int), cudaMemcpyHostToDevice, stream_) !=
              cudaSuccess)
        return false;
    }
    if (prof_)
      cudaEventRecord(ev0_, stream_);
    cuda::launch_rd_inter(d_cur_, d_ref_, d_cur_u_, d_ref_u_, d_cur_v_, d_ref_v_, me_w_, me_h_,
                          me_stride_, use_dev_mv ? nullptr : d_rd_dx_,
                          use_dev_mv ? nullptr : d_rd_dy_, use_dev_mv ? d_mv_ : nullptr,
                          use_dev_mv ? d_sad_ : nullptr, nmb, nper, q, d_rd_dct_, d_levels_,
                          d_rd_dist_, d_rd_bits_, d_rd_cbp_, stream_);
    if (prof_)
      cudaEventRecord(ev1_, stream_);
    if (cudaMemcpyAsync(h_rd_pack_, d_rd_pack_, n * 12, cudaMemcpyDeviceToHost, stream_) !=
        cudaSuccess)
      return false;
    rd_nper_ = nper;
    return !rd_done_ || cudaEventRecord(rd_done_, stream_) == cudaSuccess;
  }

  bool finish_rd_inter(int nmb, int nper, float *dist, int *bits, int *cbp) override {
    if (!dist || !bits || !cbp || nmb <= 0 || nper <= 0 || nmb > (int)rd_nmb_)
      return false;
    if (rd_done_) {
      if (cudaEventSynchronize(rd_done_) != cudaSuccess)
        return false;
    } else if (cudaStreamSynchronize(stream_) != cudaSuccess) {
      return false;
    }
    const size_t n = (size_t)nmb * (size_t)nper;
    std::memcpy(dist, h_rd_dist_, n * sizeof(float));
    std::memcpy(bits, h_rd_bits_, n * sizeof(int));
    std::memcpy(cbp, h_rd_cbp_, n * sizeof(int));
    if (prof_) {
      float ms = 0.f;
      cudaEventElapsedTime(&ms, ev0_, ev1_);
      rd_ms_ += ms;
      rd_calls_++;
    }
    return true;
  }

  bool rd_inter_scores(const int *dx, const int *dy, int nmb, int nper, int q, float *dist,
                       int *bits, int *cbp) override {
    return start_rd_inter(dx, dy, nmb, nper, q) && finish_rd_inter(nmb, nper, dist, bits, cbp);
  }

  bool rd_trellis(const int *which, int nmb, int nper, int q, float lambda, int *coeffs,
                  int *cbp) override {
    if (!which || !coeffs || !cbp || nmb <= 0 || nper <= 0 || q < 1 || !d_rd_dct_ ||
        nmb > (int)rd_nmb_)
      return false;
    if (cudaMemcpyAsync(d_which_, which, (size_t)nmb * sizeof(int), cudaMemcpyHostToDevice,
                        stream_) != cudaSuccess)
      return false;
    cuda::launch_rd_trellis(d_rd_dct_, d_which_, nmb, nper, q, lambda, d_coef_, d_out_cbp_,
                            stream_);
    const size_t ncoef = (size_t)nmb * 384;
    if (cudaMemcpyAsync(h_coef_, d_coef_, ncoef * sizeof(int), cudaMemcpyDeviceToHost, stream_) !=
            cudaSuccess ||
        cudaMemcpyAsync(h_out_cbp_, d_out_cbp_, (size_t)nmb * sizeof(int), cudaMemcpyDeviceToHost,
                        stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess)
      return false;
    std::memcpy(coeffs, h_coef_, ncoef * sizeof(int));
    std::memcpy(cbp, h_out_cbp_, (size_t)nmb * sizeof(int));
    return true;
  }

  bool rd_gather_dct(const int *which, int nmb, int nper, float *dct) override {
    if (!which || !dct || nmb <= 0 || nper <= 0 || !d_rd_dct_ || !d_gather_ || nmb > (int)rd_nmb_)
      return false;
    if (cudaMemcpyAsync(d_which_, which, (size_t)nmb * sizeof(int), cudaMemcpyHostToDevice,
                        stream_) != cudaSuccess)
      return false;
    cuda::launch_rd_gather(d_rd_dct_, d_which_, nmb, nper, d_gather_, stream_);
    const size_t floats = (size_t)nmb * 384;
    if (cudaMemcpyAsync(h_rd_dct_, d_gather_, floats * sizeof(float), cudaMemcpyDeviceToHost,
                        stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess)
      return false;
    std::memcpy(dct, h_rd_dct_, floats * sizeof(float));
    return true;
  }

  bool start_gather_levels(const int *which, int nmb, int nper) override {
    if (!which || nmb <= 0 || nper <= 0 || !d_levels_ || !h_which_ || nmb > (int)rd_nmb_)
      return false;
    std::memcpy(h_which_, which, (size_t)nmb * sizeof(int));
    if (cudaMemcpyAsync(d_which_, h_which_, (size_t)nmb * sizeof(int), cudaMemcpyHostToDevice,
                        stream_) != cudaSuccess)
      return false;
    cuda::launch_rd_gather_levels(d_levels_, d_which_, nmb, nper, d_lev_out_, stream_);
    const size_t nlev = (size_t)nmb * 384;
    if (cudaMemcpyAsync(h_lev_out_, d_lev_out_, nlev * sizeof(short), cudaMemcpyDeviceToHost,
                        stream_) != cudaSuccess)
      return false;
    return !gather_ev_ || cudaEventRecord(gather_ev_, stream_) == cudaSuccess;
  }

  const short *finish_gather_levels() override {
    if (!h_lev_out_)
      return nullptr;
    if (gather_ev_) {
      if (cudaEventSynchronize(gather_ev_) != cudaSuccess)
        return nullptr;
    } else if (cudaStreamSynchronize(stream_) != cudaSuccess) {
      return nullptr;
    }
    return h_lev_out_;
  }

  bool rd_gather_levels(const int *which, int nmb, int nper, short *levels) override {
    if (!levels || !start_gather_levels(which, nmb, nper))
      return false;
    const short *p = finish_gather_levels();
    if (!p)
      return false;
    std::memcpy(levels, p, (size_t)nmb * 384 * sizeof(short));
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
      if (s.started && s.done && cudaEventSynchronize(s.done) != cudaSuccess)
        return false;
      const unsigned char *src = cur;
      if (!range_pinned(cur, plane)) {
        std::memcpy(s.h_cur, cur, plane);
        src = s.h_cur;
      }
      if (cudaMemcpyAsync(s.d_cur, src, plane, cudaMemcpyHostToDevice, stream_) !=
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

  bool b_chroma(int slot, const unsigned char *u, const unsigned char *v, int w, int h,
                int lambda, int *mv_fwd, int *sad_fwd, int *mv_bwd, int *sad_bwd) override {
    if (slot < 0 || slot >= kBSlots || !u || !v || !mv_fwd || !mv_bwd || !sad_fwd || !sad_bwd ||
        lambda < 0 || !d_ref_u_ || !d_next_u_ || !chroma_ready_)
      return false;
    BSlot &s = bslot_[slot];
    const int nmb = (w >> 4) * (h >> 4);
    if (!s.d_cur || !s.d_u || !s.d_mv_src || s.mb != nmb)
      return false;
    const size_t ch = (size_t)w * (size_t)h / 4;
    std::memcpy(s.h_u, u, ch);
    std::memcpy(s.h_v, v, ch);
    if (cudaMemcpyAsync(s.d_u, s.h_u, ch, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
        cudaMemcpyAsync(s.d_v, s.h_v, ch, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
      return false;
    unsigned char *refs_y[2] = {d_next_y_, d_ref_};
    unsigned char *refs_u[2] = {d_next_u_, d_ref_u_};
    unsigned char *refs_v[2] = {d_next_v_, d_ref_v_};
    int *mvs[2] = {mv_fwd, mv_bwd};
    int *sads[2] = {sad_fwd, sad_bwd};
    for (int dir = 0; dir < 2; dir++) {
      int *dmv = s.d_mv + dir * nmb * 2;
      int *dsad = s.d_sad + dir * nmb;
      if (cudaMemcpyAsync(dmv, mvs[dir], (size_t)nmb * 2 * sizeof(int), cudaMemcpyHostToDevice,
                          stream_) != cudaSuccess ||
          cudaMemcpyAsync(dsad, sads[dir], (size_t)nmb * sizeof(int), cudaMemcpyHostToDevice,
                          stream_) != cudaSuccess ||
          cudaMemcpyAsync(s.d_mv_src, dmv, (size_t)nmb * 2 * sizeof(int),
                          cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
        return false;
      cuda::launch_chroma_refine(s.d_cur, refs_y[dir], s.d_u, refs_u[dir], s.d_v, refs_v[dir], w,
                                 h, w, s.d_mv_src, dsad, dmv, dsad, lambda, stream_);
      if (cudaMemcpyAsync(s.h_out + dir * nmb * 2, dmv, (size_t)nmb * 2 * sizeof(int),
                          cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
          cudaMemcpyAsync(s.h_out + nmb * 4 + dir * nmb, dsad, (size_t)nmb * sizeof(int),
                          cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
        return false;
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
      return false;
    std::memcpy(mv_fwd, s.h_out, (size_t)nmb * 2 * sizeof(int));
    std::memcpy(mv_bwd, s.h_out + (size_t)nmb * 2, (size_t)nmb * 2 * sizeof(int));
    std::memcpy(sad_fwd, s.h_out + (size_t)nmb * 4, (size_t)nmb * sizeof(int));
    std::memcpy(sad_bwd, s.h_out + (size_t)nmb * 5, (size_t)nmb * sizeof(int));
    return true;
  }

  bool estimate_motion(const unsigned char *cur, const unsigned char *ref,
                       int w, int h, int stride, int range, int skip_sad,
                       int *mv_xy, int *sad_out) override {
    if (!start_estimate_motion(cur, ref, w, h, stride, range, skip_sad, nullptr, nullptr, -1))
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

  void pin_host(void *p, size_t n) override {
    if (!p || n == 0 || range_pinned(p, n) || npin_ >= 24)
      return;
    if (cudaHostRegister(p, n, cudaHostRegisterDefault) != cudaSuccess)
      return;
    pins_[npin_++] = PinRange{p, n};
  }

private:
  /* One B-VOP in flight: its luma, forward + backward results, and the event after both. */
  struct BSlot {
    unsigned char *d_cur = nullptr, *h_cur = nullptr;
    unsigned char *d_u = nullptr, *d_v = nullptr, *h_u = nullptr, *h_v = nullptr;
    int *d_mv = nullptr, *d_mv_src = nullptr, *d_sad = nullptr, *h_out = nullptr;
    cudaEvent_t done = nullptr, ev[4] = {};
    int mb = 0;
    int started = 0; /* bit 0 forward queued, bit 1 backward queued */
    size_t plane = 0, mbs = 0;
  };

  unsigned char *d_cur_ = nullptr;
  unsigned char *d_ref_ = nullptr;
  unsigned char *d_next_y_ = nullptr, *d_next_u_ = nullptr, *d_next_v_ = nullptr;
  unsigned char *h_rec_y_ = nullptr, *h_rec_u_ = nullptr, *h_rec_v_ = nullptr;
  unsigned char *d_kind_ = nullptr, *h_kind_ = nullptr;
  int *d_rmv_ = nullptr, *d_rcbp_ = nullptr, *h_rmv_ = nullptr, *h_rcbp_ = nullptr;
  short *d_rcoef_ = nullptr, *h_rcoef_ = nullptr, *d_rintra_ = nullptr;
  int *d_ridx_ = nullptr, *h_ridx_ = nullptr;
  bool recon_pending_ = false;
  int recon_w_ = 0, recon_h_ = 0;
  unsigned char *d_cur_u_ = nullptr, *d_cur_v_ = nullptr, *d_ref_u_ = nullptr, *d_ref_v_ = nullptr;
  int *d_mv_ = nullptr, *d_mv_src_ = nullptr;
  int *d_sad_ = nullptr, *d_sad_out_ = nullptr;
  unsigned char *h_cur_ = nullptr, *h_ref_ = nullptr;
  unsigned char *h_cur_u_ = nullptr, *h_cur_v_ = nullptr, *h_ref_u_ = nullptr, *h_ref_v_ = nullptr;
  int *h_out_ = nullptr;
  int *d_rd_dx_ = nullptr, *d_rd_dy_ = nullptr, *h_rd_dx_ = nullptr, *h_rd_dy_ = nullptr;
  int *d_rd_bits_ = nullptr, *d_rd_cbp_ = nullptr, *h_rd_bits_ = nullptr, *h_rd_cbp_ = nullptr;
  int *d_which_ = nullptr, *h_which_ = nullptr, *d_coef_ = nullptr, *h_coef_ = nullptr;
  int *d_out_cbp_ = nullptr, *h_out_cbp_ = nullptr;
  float *d_rd_dct_ = nullptr, *d_rd_dist_ = nullptr, *h_rd_dist_ = nullptr;
  float *d_gather_ = nullptr, *h_rd_dct_ = nullptr;
  short *d_levels_ = nullptr, *d_lev_out_ = nullptr, *h_lev_out_ = nullptr;
  size_t rd_nmb_ = 0;
  int rd_nper_ = 0;
  bool len_ready_ = false;
  BSlot bslot_[kBSlots];
  float *d_dct_ = nullptr;
  size_t plane_bytes_ = 0;
  size_t chroma_bytes_ = 0;
  size_t mb_count_ = 0;
  size_t dct_floats_ = 0;
  bool ref_ready_ = false;
  bool chroma_ready_ = false;
  bool cur_chroma_ = false;
  bool chroma_queued_ = false;
  int me_w_ = 0, me_h_ = 0, me_stride_ = 0;
  cudaStream_t stream_ = nullptr;
  cudaStream_t stream_pre_ = nullptr;
  cudaEvent_t recon_ev_ = nullptr;
  cudaEvent_t gather_ev_ = nullptr;
  cudaEvent_t up_cur_ev_ = nullptr;
  cudaEvent_t up_ref_ev_ = nullptr;
  cudaEvent_t up_ch_ev_ = nullptr;
  cudaEvent_t me_done_ = nullptr;
  cudaEvent_t rd_done_ = nullptr;
  unsigned char *d_rpack_ = nullptr;
  unsigned char *h_rpack_ = nullptr;
  size_t rpack_bytes_ = 0;
  unsigned char *d_cur_base_ = nullptr;
  unsigned char *h_cur_base_ = nullptr;
  unsigned char *d_rd_pack_ = nullptr;
  unsigned char *h_rd_pack_ = nullptr;
  bool recon_adopted_ = false;
  unsigned char *d_pre_y_ = nullptr, *d_pre_u_ = nullptr, *d_pre_v_ = nullptr;
  unsigned char *h_pre_y_ = nullptr, *h_pre_u_ = nullptr, *h_pre_v_ = nullptr;
  int *d_pre_mv_ = nullptr, *d_pre_mv_src_ = nullptr, *d_pre_sad_ = nullptr, *h_pre_out_ = nullptr;
  size_t pre_plane_ = 0, pre_mb_ = 0;
  int pre_nmb_ = 0;
  bool pre_pending_ = false, pre_chroma_ = false;
  bool pending_ = false;
  int pending_mb_ = 0;
  int pending_sets_ = 0;
  struct PinRange {
    void *p;
    size_t n;
  };
  PinRange pins_[24] = {};
  int npin_ = 0;

  bool range_pinned(const void *p, size_t n) const {
    const auto *b = static_cast<const unsigned char *>(p);
    for (int i = 0; i < npin_; i++) {
      const auto *s = static_cast<const unsigned char *>(pins_[i].p);
      if (b >= s && b + n <= s + pins_[i].n)
        return true;
    }
    return false;
  }

  bool prof_ = false;
  cudaEvent_t ev0_ = nullptr, ev1_ = nullptr;
  double prof_ms_ = 0.0;
  int prof_calls_ = 0;
  double rd_ms_ = 0.0;
  int rd_calls_ = 0;
  double ch_ms_ = 0.0;
  int ch_calls_ = 0;

  bool upload_plane(const unsigned char *src, int w, int h, int stride, unsigned char *&dev,
                    unsigned char *&host) {
    if (!src || w < 16 || h < 16 || (w & 15) || (h & 15) || stride != w)
      return false;
    if (!ensure_me((size_t)w * (size_t)h, (size_t)((w >> 4) * (h >> 4))))
      return false;
    /* Wait only until the previous copy out of this staging buffer finished, not for kernels
     * queued behind it on the same stream. */
    cudaEvent_t ev = (host == h_cur_) ? up_cur_ev_ : up_ref_ev_;
    if (ev && cudaEventSynchronize(ev) != cudaSuccess)
      return false;
    std::memcpy(host, src, plane_bytes_);
    if (cudaMemcpyAsync(dev, host, plane_bytes_, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
      return false;
    return !ev || cudaEventRecord(ev, stream_) == cudaSuccess;
  }

  bool upload_chroma(const unsigned char *u, const unsigned char *v, int w, int h,
                     unsigned char *d_u, unsigned char *d_v, unsigned char *h_u,
                     unsigned char *h_v) {
    if (!u || !v || !d_u || !d_v || !h_u || !h_v)
      return false;
    const size_t n = (size_t)(w / 2) * (size_t)(h / 2);
    if (n != chroma_bytes_)
      return false;
    if (up_ch_ev_ && cudaEventSynchronize(up_ch_ev_) != cudaSuccess)
      return false;
    std::memcpy(h_u, u, n);
    std::memcpy(h_v, v, n);
    if (cudaMemcpyAsync(d_u, h_u, n, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
        cudaMemcpyAsync(d_v, h_v, n, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
      return false;
    return !up_ch_ev_ || cudaEventRecord(up_ch_ev_, stream_) == cudaSuccess;
  }

  bool queue_results(int mb, int sets) {
    const size_t n = (size_t)mb * sets;
    if (cudaMemcpyAsync(h_out_, d_mv_, n * 2 * sizeof(int), cudaMemcpyDeviceToHost, stream_) !=
            cudaSuccess ||
        cudaMemcpyAsync(h_out_ + n * 2, d_sad_, n * sizeof(int), cudaMemcpyDeviceToHost,
                        stream_) != cudaSuccess)
      return false;
    if (me_done_ && cudaEventRecord(me_done_, stream_) != cudaSuccess)
      return false;
    pending_mb_ = mb;
    pending_sets_ = sets;
    pending_ = true;
    return true;
  }

  bool take_results(int *mv0, int *sad0, int *mv1, int *sad1) {
    if (me_done_) {
      if (cudaEventSynchronize(me_done_) != cudaSuccess)
        return false;
    } else if (cudaStreamSynchronize(stream_) != cudaSuccess) {
      return false;
    }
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
    cudaFree(s.d_u);
    cudaFree(s.d_v);
    cudaFree(s.d_mv);
    cudaFree(s.d_mv_src);
    cudaFree(s.d_sad);
    cudaFreeHost(s.h_cur);
    cudaFreeHost(s.h_u);
    cudaFreeHost(s.h_v);
    cudaFreeHost(s.h_out);
    s.d_cur = s.h_cur = s.d_u = s.d_v = s.h_u = s.h_v = nullptr;
    s.d_mv = s.d_mv_src = s.d_sad = s.h_out = nullptr;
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
        cudaMalloc(&s.d_u, chroma_bytes_) != cudaSuccess ||
        cudaMalloc(&s.d_v, chroma_bytes_) != cudaSuccess ||
        cudaHostAlloc(&s.h_u, chroma_bytes_, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&s.h_v, chroma_bytes_, cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&s.d_mv, mb_count_ * 4 * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&s.d_mv_src, mb_count_ * 2 * sizeof(int)) != cudaSuccess ||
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
    if (d_cur_base_) {
      cudaFree(d_cur_base_);
      d_cur_base_ = nullptr;
      d_cur_ = d_cur_u_ = d_cur_v_ = nullptr;
    }
    if (h_cur_base_) {
      cudaFreeHost(h_cur_base_);
      h_cur_base_ = nullptr;
      h_cur_ = h_cur_u_ = h_cur_v_ = nullptr;
    }
    if (d_rpack_) {
      cudaFree(d_rpack_);
      cudaFreeHost(h_rpack_);
      d_rpack_ = h_rpack_ = nullptr;
      rpack_bytes_ = 0;
    }
    if (d_rd_pack_) {
      cudaFree(d_rd_pack_);
      cudaFreeHost(h_rd_pack_);
      d_rd_pack_ = h_rd_pack_ = nullptr;
      d_rd_dist_ = nullptr;
      d_rd_bits_ = d_rd_cbp_ = nullptr;
      h_rd_dist_ = nullptr;
      h_rd_bits_ = h_rd_cbp_ = nullptr;
    }
    cudaFree(d_cur_);
    cudaFree(d_ref_);
    cudaFree(d_next_y_);
    cudaFree(d_next_u_);
    cudaFree(d_next_v_);
    cudaFreeHost(h_rec_y_);
    cudaFreeHost(h_rec_u_);
    cudaFreeHost(h_rec_v_);
    cudaFree(d_kind_);
    cudaFreeHost(h_kind_);
    cudaFree(d_rmv_);
    cudaFreeHost(h_rmv_);
    cudaFree(d_rcbp_);
    cudaFreeHost(h_rcbp_);
    cudaFree(d_rcoef_);
    cudaFreeHost(h_rcoef_);
    cudaFree(d_rintra_);
    cudaFree(d_ridx_);
    cudaFreeHost(h_ridx_);
    cudaFree(d_cur_u_);
    cudaFree(d_cur_v_);
    cudaFree(d_ref_u_);
    cudaFree(d_ref_v_);
    cudaFree(d_mv_);
    cudaFree(d_mv_src_);
    cudaFree(d_sad_);
    cudaFree(d_sad_out_);
    cudaFreeHost(h_cur_);
    cudaFreeHost(h_ref_);
    cudaFreeHost(h_cur_u_);
    cudaFreeHost(h_cur_v_);
    cudaFreeHost(h_ref_u_);
    cudaFreeHost(h_ref_v_);
    cudaFreeHost(h_out_);
    cudaFree(d_rd_dx_);
    cudaFree(d_rd_dy_);
    cudaFreeHost(h_rd_dx_);
    cudaFreeHost(h_rd_dy_);
    cudaFree(d_rd_bits_);
    cudaFree(d_rd_cbp_);
    cudaFree(d_which_);
    cudaFreeHost(h_which_);
    cudaFree(d_coef_);
    cudaFree(d_out_cbp_);
    cudaFreeHost(h_coef_);
    cudaFreeHost(h_out_cbp_);
    cudaFree(d_rd_dct_);
    cudaFree(d_rd_dist_);
    cudaFree(d_gather_);
    cudaFree(d_levels_);
    cudaFree(d_lev_out_);
    cudaFreeHost(h_lev_out_);
    cudaFreeHost(h_rd_bits_);
    cudaFreeHost(h_rd_cbp_);
    cudaFreeHost(h_rd_dist_);
    cudaFreeHost(h_rd_dct_);
    for (BSlot &s : bslot_)
      free_slot(s);
    d_cur_ = d_ref_ = d_cur_u_ = d_cur_v_ = d_ref_u_ = d_ref_v_ = nullptr;
    d_next_y_ = d_next_u_ = d_next_v_ = h_rec_y_ = h_rec_u_ = h_rec_v_ = nullptr;
    d_kind_ = h_kind_ = nullptr;
    d_rmv_ = d_rcbp_ = h_rmv_ = h_rcbp_ = nullptr;
    d_rcoef_ = h_rcoef_ = d_rintra_ = nullptr;
    d_ridx_ = h_ridx_ = nullptr;
    recon_pending_ = false;
    h_cur_ = h_ref_ = h_cur_u_ = h_cur_v_ = h_ref_u_ = h_ref_v_ = nullptr;
    h_out_ = nullptr;
    d_mv_ = d_mv_src_ = d_sad_ = d_sad_out_ = nullptr;
    d_rd_dx_ = d_rd_dy_ = h_rd_dx_ = h_rd_dy_ = d_rd_bits_ = d_rd_cbp_ = d_which_ = h_which_ = d_coef_ = d_out_cbp_ = nullptr;
    h_coef_ = h_out_cbp_ = nullptr;
    h_rd_bits_ = h_rd_cbp_ = nullptr;
    d_rd_dct_ = d_rd_dist_ = d_gather_ = h_rd_dist_ = h_rd_dct_ = nullptr;
    d_levels_ = d_lev_out_ = h_lev_out_ = nullptr;
    plane_bytes_ = chroma_bytes_ = 0;
    mb_count_ = 0;
    rd_nmb_ = 0;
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
      const size_t ch = plane / 4;
      if (cudaMalloc(&d_cur_base_, plane + 2 * ch) != cudaSuccess ||
        cudaMalloc(&d_ref_, plane) != cudaSuccess ||
        cudaHostAlloc(&h_cur_base_, plane + 2 * ch, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_ref_, plane, cudaHostAllocDefault) != cudaSuccess)
      return false;
    d_cur_ = d_cur_base_;
    d_cur_u_ = d_cur_base_ + plane;
    d_cur_v_ = d_cur_u_ + ch;
    h_cur_ = h_cur_base_;
    h_cur_u_ = h_cur_base_ + plane;
    h_cur_v_ = h_cur_u_ + ch;
    if (cudaMalloc(&d_ref_u_, ch) != cudaSuccess || cudaMalloc(&d_ref_v_, ch) != cudaSuccess ||
        cudaHostAlloc(&h_ref_u_, ch, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_ref_v_, ch, cudaHostAllocDefault) != cudaSuccess ||
          cudaMalloc(&d_next_y_, plane) != cudaSuccess ||
          cudaMalloc(&d_next_u_, ch) != cudaSuccess ||
          cudaMalloc(&d_next_v_, ch) != cudaSuccess ||
          cudaHostAlloc(&h_rec_y_, plane, cudaHostAllocDefault) != cudaSuccess ||
          cudaHostAlloc(&h_rec_u_, ch, cudaHostAllocDefault) != cudaSuccess ||
          cudaHostAlloc(&h_rec_v_, ch, cudaHostAllocDefault) != cudaSuccess)
        return false;
      plane_bytes_ = plane;
      chroma_bytes_ = ch;
    }
    if (mb > mb_count_) {
      cudaFree(d_mv_);
      cudaFree(d_mv_src_);
      cudaFree(d_sad_);
      cudaFree(d_sad_out_);
      cudaFreeHost(h_out_);
      cudaFree(d_kind_);
      cudaFreeHost(h_kind_);
      cudaFree(d_rmv_);
      cudaFreeHost(h_rmv_);
      cudaFree(d_rcbp_);
      cudaFreeHost(h_rcbp_);
      cudaFree(d_rcoef_);
      cudaFreeHost(h_rcoef_);
      cudaFree(d_rintra_);
      cudaFree(d_ridx_);
      cudaFreeHost(h_ridx_);
      cudaFree(d_rpack_);
      cudaFreeHost(h_rpack_);
      d_rpack_ = h_rpack_ = nullptr;
      rpack_bytes_ = 0;
      d_mv_ = d_mv_src_ = d_sad_ = d_sad_out_ = h_out_ = nullptr;
      d_kind_ = h_kind_ = nullptr;
      d_rmv_ = d_rcbp_ = h_rmv_ = h_rcbp_ = nullptr;
      d_rcoef_ = h_rcoef_ = d_rintra_ = nullptr;
      d_ridx_ = h_ridx_ = nullptr;
      if (cudaMalloc(&d_mv_, mb * 2 * sizeof(int)) != cudaSuccess ||
          cudaMalloc(&d_mv_src_, mb * 2 * sizeof(int)) != cudaSuccess ||
          cudaMalloc(&d_sad_, mb * sizeof(int)) != cudaSuccess ||
          cudaMalloc(&d_sad_out_, mb * sizeof(int)) != cudaSuccess ||
          cudaHostAlloc(&h_out_, mb * 3 * sizeof(int), cudaHostAllocDefault) != cudaSuccess ||
          cudaMalloc(&d_kind_, mb) != cudaSuccess ||
          cudaHostAlloc(&h_kind_, mb, cudaHostAllocDefault) != cudaSuccess ||
          cudaMalloc(&d_rmv_, mb * 2 * sizeof(int)) != cudaSuccess ||
          cudaHostAlloc(&h_rmv_, mb * 2 * sizeof(int), cudaHostAllocDefault) != cudaSuccess ||
          cudaMalloc(&d_rcbp_, mb * sizeof(int)) != cudaSuccess ||
          cudaHostAlloc(&h_rcbp_, mb * sizeof(int), cudaHostAllocDefault) != cudaSuccess ||
          cudaMalloc(&d_rcoef_, mb * 384 * sizeof(short)) != cudaSuccess ||
          cudaHostAlloc(&h_rcoef_, mb * 384 * sizeof(short), cudaHostAllocDefault) != cudaSuccess ||
          cudaMalloc(&d_rintra_, mb * 384 * sizeof(short)) != cudaSuccess ||
          cudaMalloc(&d_ridx_, mb * sizeof(int)) != cudaSuccess ||
          cudaHostAlloc(&h_ridx_, mb * sizeof(int), cudaHostAllocDefault) != cudaSuccess)
        return false;
      const size_t kind_bytes = (mb + 3u) & ~3u;
      const size_t pack = kind_bytes + mb * 3 * sizeof(int) + mb * sizeof(int) + mb * 384 * sizeof(short);
      if (cudaMalloc(&d_rpack_, pack) != cudaSuccess ||
          cudaHostAlloc(&h_rpack_, pack, cudaHostAllocDefault) != cudaSuccess)
        return false;
      rpack_bytes_ = pack;
      mb_count_ = mb;
    }
    return d_cur_ && d_ref_ && d_mv_ && d_sad_ && h_out_;
  }

  bool ensure_rd(int nmb, int nper) {
    const size_t n = (size_t)nmb * (size_t)nper;
    if ((size_t)nmb <= rd_nmb_ && d_rd_dx_ && d_rd_dct_ && d_gather_)
      return true;
    cudaFree(d_rd_dx_);
    cudaFree(d_rd_dy_);
    cudaFreeHost(h_rd_dx_);
    cudaFreeHost(h_rd_dy_);
    if (d_rd_pack_) {
      cudaFree(d_rd_pack_);
      cudaFreeHost(h_rd_pack_);
      d_rd_pack_ = h_rd_pack_ = nullptr;
      d_rd_dist_ = nullptr;
      d_rd_bits_ = d_rd_cbp_ = nullptr;
      h_rd_dist_ = nullptr;
      h_rd_bits_ = h_rd_cbp_ = nullptr;
    }
    cudaFree(d_rd_bits_);
    cudaFree(d_rd_cbp_);
    cudaFree(d_which_);
    cudaFreeHost(h_which_);
    cudaFree(d_coef_);
    cudaFree(d_out_cbp_);
    cudaFreeHost(h_coef_);
    cudaFreeHost(h_out_cbp_);
    cudaFree(d_rd_dct_);
    cudaFree(d_rd_dist_);
    cudaFree(d_gather_);
    cudaFree(d_levels_);
    cudaFree(d_lev_out_);
    cudaFreeHost(h_lev_out_);
    cudaFreeHost(h_rd_bits_);
    cudaFreeHost(h_rd_cbp_);
    cudaFreeHost(h_rd_dist_);
    cudaFreeHost(h_rd_dct_);
    d_rd_dx_ = d_rd_dy_ = h_rd_dx_ = h_rd_dy_ = d_rd_bits_ = d_rd_cbp_ = d_which_ = h_which_ = d_coef_ = d_out_cbp_ = nullptr;
    h_coef_ = h_out_cbp_ = nullptr;
    h_rd_bits_ = h_rd_cbp_ = nullptr;
    d_rd_dct_ = d_rd_dist_ = d_gather_ = h_rd_dist_ = h_rd_dct_ = nullptr;
    d_levels_ = d_lev_out_ = h_lev_out_ = nullptr;
    rd_nmb_ = 0;
    const size_t dct_floats = n * 384;
    const size_t one_floats = (size_t)nmb * 384;
    if (cudaMalloc(&d_rd_dx_, n * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&d_rd_dy_, n * sizeof(int)) != cudaSuccess ||
        cudaHostAlloc(&h_rd_dx_, n * sizeof(int), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_rd_dy_, n * sizeof(int), cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&d_rd_pack_, n * 12) != cudaSuccess ||
        cudaHostAlloc(&h_rd_pack_, n * 12, cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&d_rd_dct_, dct_floats * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_which_, (size_t)nmb * sizeof(int)) != cudaSuccess ||
        cudaHostAlloc(&h_which_, (size_t)nmb * sizeof(int), cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&d_coef_, (size_t)nmb * 384 * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&d_out_cbp_, (size_t)nmb * sizeof(int)) != cudaSuccess ||
        cudaHostAlloc(&h_coef_, (size_t)nmb * 384 * sizeof(int), cudaHostAllocDefault) !=
            cudaSuccess ||
        cudaHostAlloc(&h_out_cbp_, (size_t)nmb * sizeof(int), cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&d_gather_, one_floats * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_levels_, dct_floats * sizeof(short)) != cudaSuccess ||
        cudaMalloc(&d_lev_out_, one_floats * sizeof(short)) != cudaSuccess ||
        cudaHostAlloc(&h_lev_out_, one_floats * sizeof(short), cudaHostAllocDefault) !=
            cudaSuccess ||
        cudaHostAlloc(&h_rd_dct_, one_floats * sizeof(float), cudaHostAllocDefault) != cudaSuccess)
      return false;
    d_rd_dist_ = reinterpret_cast<float *>(d_rd_pack_);
    d_rd_bits_ = reinterpret_cast<int *>(d_rd_pack_ + n * sizeof(float));
    d_rd_cbp_ = d_rd_bits_ + n;
    h_rd_dist_ = reinterpret_cast<float *>(h_rd_pack_);
    h_rd_bits_ = reinterpret_cast<int *>(h_rd_pack_ + n * sizeof(float));
    h_rd_cbp_ = h_rd_bits_ + n;
    rd_nmb_ = (size_t)nmb;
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
