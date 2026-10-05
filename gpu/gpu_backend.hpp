#ifndef XVIDGPU_GPU_BACKEND_HPP
#define XVIDGPU_GPU_BACKEND_HPP

#if defined(_MSC_VER) && !defined(__clang__)
#include <stddef.h>
#else
#include <cstddef>
#endif
#include <memory>

namespace xvidgpu {

/** Opaque device buffer (GPU-side). */
struct GpuBuffer {
  virtual ~GpuBuffer() = default;
  virtual void *ptr() const = 0;
  virtual size_t bytes() const = 0;
};

/** GPU engine abstraction: init, buffers, kernels (ME, DCT). */
struct GpuBackend {
  virtual ~GpuBackend() = default;

  /** Initialize device. Return true on success. */
  virtual bool init() = 0;

  /** Allocate device buffer (bytes). Returns nullptr on failure. */
  virtual std::unique_ptr<GpuBuffer> alloc(size_t bytes) = 0;

  /** Copy host -> device. */
  virtual bool copy_to_device(GpuBuffer &buf, const void *host_src, size_t bytes) = 0;

  /** Copy device -> host. */
  virtual bool copy_to_host(void *host_dst, const GpuBuffer &buf, size_t bytes) = 0;

  /** Motion estimation stub: in/out can be on device; for now no-op. */
  virtual void run_me(unsigned int width, unsigned int height,
                      GpuBuffer *current, GpuBuffer *reference,
                      GpuBuffer *motion_vectors) {}

  /** DCT 8x8: block data on device. No-op if not supported. */
  virtual void run_dct_8x8(GpuBuffer *blocks, int num_blocks) {}

  /**
   * Integer-pel 16×16 ME for a whole frame. mv_xy: 2*mb (dx,dy pixels),
   * sad_out: mb. false → Encoder uses CPU ME.
   */
  /** Keep reconstructed YUV on device for the next P-VOP ME and GPU RD. */
  virtual bool upload_reference(const unsigned char *y, const unsigned char *u,
                                const unsigned char *v, int w, int h, int stride) {
    (void)y; (void)u; (void)v; (void)w; (void)h; (void)stride;
    return false;
  }

  /** ref == nullptr uses the last upload_reference() planes. cur_u/cur_v enable GPU RD. */
  virtual bool estimate_motion(const unsigned char *cur, const unsigned char *ref,
                               int w, int h, int stride, int range, int skip_sad,
                               int *mv_xy, int *sad_out) {
    (void)cur; (void)ref; (void)w; (void)h; (void)stride; (void)range;
    (void)skip_sad; (void)mv_xy; (void)sad_out;
    return false;
  }

  /** H2D + kernel only. Pair with finish_estimate_motion. Optional chroma for GPU RD. */
  virtual bool start_estimate_motion(const unsigned char *cur, const unsigned char *ref,
                                     int w, int h, int stride, int range, int skip_sad,
                                     const unsigned char *cur_u = nullptr,
                                     const unsigned char *cur_v = nullptr) {
    (void)cur; (void)ref; (void)w; (void)h; (void)stride; (void)range; (void)skip_sad;
    (void)cur_u; (void)cur_v;
    return false;
  }

  virtual bool finish_estimate_motion(int *mv_xy, int *sad_out) {
    (void)mv_xy; (void)sad_out;
    return false;
  }

  /**
   * Score P-VOP inter candidates on the GPU using planes from the last ME.
   * dx/dy: nmb * nper, sentinel 32767 = skip. dist/bits/cbp: same layout.
   */
  virtual bool rd_inter_cands(const int *dx, const int *dy, int nmb, int nper, int q,
                              float *dist, int *bits, int *cbp) {
    (void)dx; (void)dy; (void)nmb; (void)nper; (void)q; (void)dist; (void)bits; (void)cbp;
    return false;
  }

  /** Number of B-VOP ME slots for start_b_me / finish_b_me. */
  static constexpr int kBSlots = 4;

  /**
   * Queue B-VOP ME of picture `slot` against the current upload_reference plane, without
   * waiting: dir 0 (forward) before the anchor's recon replaces the reference, uploading cur;
   * dir 1 (backward) after it, reusing the cur uploaded by dir 0.
   */
  virtual bool start_b_me(int slot, int dir, const unsigned char *cur, int w, int h, int stride,
                          int range, int skip_sad) {
    (void)slot; (void)dir; (void)cur; (void)w; (void)h; (void)stride; (void)range;
    (void)skip_sad;
    return false;
  }

  /** Wait for both directions of a slot started with start_b_me. */
  virtual bool finish_b_me(int slot, int *mv_fwd, int *sad_fwd, int *mv_bwd, int *sad_bwd) {
    (void)slot; (void)mv_fwd; (void)sad_fwd; (void)mv_bwd; (void)sad_bwd;
    return false;
  }

  /** In-place orthonormal DCT-II on num_blocks × 64 floats. false → CPU DCT. */
  virtual bool transform_dct(float *blocks, int num_blocks) {
    (void)blocks;
    (void)num_blocks;
    return false;
  }

  virtual bool supports_me() const { return false; }
  virtual bool supports_dct() const { return false; }
};

/** Create CUDA backend if available. */
std::unique_ptr<GpuBackend> create_cuda_backend();

/** Create null backend (no GPU). */
std::unique_ptr<GpuBackend> create_null_backend();

}  // namespace xvidgpu

#endif
