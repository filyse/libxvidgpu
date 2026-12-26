#ifndef XVIDGPU_GPU_BACKEND_HPP
#define XVIDGPU_GPU_BACKEND_HPP

#if defined(_MSC_VER) && !defined(__clang__)
#include <stddef.h>
#else
#include <cstddef>
#endif
#include <memory>

namespace xvidgpu {

/* Values are shared by the raster selector, CUDA MC and CPU VLC. */
enum BMode { B_SKIP = 0, B_DIRECT = 1, B_FWD = 2, B_BWD = 3, B_BI = 4 };

/** Opaque device buffer (GPU-side). */
struct GpuBuffer {
  virtual ~GpuBuffer() = default;
  virtual void *ptr() const = 0;
  virtual size_t bytes() const = 0;
};

/** Host VLC and device reconstruction share the winning P mode. */
struct PChoice {
  short dx, dy, px, py;
  int best, cbp;  // low six bits: pattern, upper bits: optional inter quantizer
};

/** GPU engine abstraction: init, buffers, kernels (ME, DCT). */
struct GpuBackend {
  virtual ~GpuBackend() = default;
  // Candidate 2 on a P picture with no colocated B prediction.
  bool split4 = false;
  int *vectors4 = nullptr;  // 4 (x,y) pairs per MB, valid after finish_rd_inter

  // Configured once per encoder. Concurrent jobs may use different quantizers.
  bool motion_quality = false;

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

  /** Pair with finish_estimate_motion. Optional device is a ready I420 frame
   *  from the scaler, valid through the last use of this picture. */
  virtual bool start_estimate_motion(const unsigned char *cur, const unsigned char *ref,
                                     int w, int h, int stride, int range, int skip_sad,
                                     const unsigned char *cur_u = nullptr,
                                     const unsigned char *cur_v = nullptr,
                                     int chroma_lambda = -1, unsigned char *device = nullptr) {
    (void)device;
    (void)cur; (void)ref; (void)w; (void)h; (void)stride; (void)range; (void)skip_sad;
    (void)cur_u; (void)cur_v; (void)chroma_lambda;
    return false;
  }

  virtual bool finish_estimate_motion(int *mv_xy, int *sad_out) {
    (void)mv_xy; (void)sad_out;
    return false;
  }

  /** Half-pel chroma refine using planes from the last ME. False → CPU refine. */
  virtual bool chroma_refine(int *mv_xy, int *sad, int nmb, int w, int h, int lambda) {
    (void)mv_xy; (void)sad; (void)nmb; (void)w; (void)h; (void)lambda;
    return false;
  }

  /**
   * After successful select_p, pass null kind/mv/cbp to reuse its device metadata.
   * Queue reconstruction of the device reference. Inter levels are the ones just gathered
   * on the device. intra_coef is n_intra blocks of 384 shorts; intra_mb is their MB index.
   * finish_recon copies the picture to the host and swaps it in as the next reference.
   */
  virtual bool launch_recon(const unsigned char *kind, const int *mv, const int *cbp,
                            const short *intra_coef, const int *intra_mb, int n_intra, int nmb,
                            int w, int h, int q) {
    (void)kind; (void)mv; (void)cbp; (void)intra_coef; (void)intra_mb; (void)n_intra;
    (void)nmb; (void)w; (void)h; (void)q;
    return false;
  }
  virtual bool finish_recon(unsigned char *rec_y, unsigned char *rec_u, unsigned char *rec_v) {
    (void)rec_y; (void)rec_u; (void)rec_v;
    return false;
  }

  /** Attach this thread to the CUDA device. The recon worker calls it once. */
  virtual void bind_thread() {}

  /**
   * P ME of the next frame on a side stream, so it overlaps VLC.
   * use_next_ref searches the reference launch_recon is writing.
   * The caller drops the result when rc.q changes, so the bitstream stays the same.
   */
  virtual bool preload_p_me(const unsigned char *y, const unsigned char *u,
                            const unsigned char *v, int w, int h, int skip_sad,
                            int chroma_lambda, bool use_next_ref) {
    (void)y; (void)u; (void)v; (void)w; (void)h; (void)skip_sad;
    (void)chroma_lambda; (void)use_next_ref;
    return false;
  }
  virtual bool finish_preload_p_me(int *mv_xy, int *sad_out) {
    (void)mv_xy; (void)sad_out;
    return false;
  }
  virtual void drop_preload_p_me() {}

  /**
   * Half-pel MC + DCT of P-VOP inter candidates, scored with H.263 quant.
   * dx/dy: nmb * nper, sentinel 32767 = skip. dist/bits/cbp use the same layout.
   * The DCT stays on the device until rd_gather_dct.
   */
  virtual bool rd_inter_scores(const int *dx, const int *dy, int nmb, int nper, int q,
                               float *dist, int *bits, int *cbp) {
    (void)dx; (void)dy; (void)nmb; (void)nper; (void)q;
    (void)dist; (void)bits; (void)cbp;
    return false;
  }

  /** Queue GPU RD inter scoring without blocking; pair with finish_rd_inter. */
  virtual bool start_rd_inter(const int *dx, const int *dy, int nmb, int nper, int q) {
    (void)dx; (void)dy; (void)nmb; (void)nper; (void)q;
    return false;
  }
  virtual bool finish_rd_inter(int nmb, int nper, float *dist, int *bits, int *cbp) {
    (void)nmb; (void)nper; (void)dist; (void)bits; (void)cbp;
    return false;
  }

  /** Optional device selection for 3 inter candidates + intra. Fill one cost per MB
   *  after start_rd_inter. Success also queues the gather for finish_gather_levels.
   *  On failure fall back to finish_rd_inter and the host decision loop. */
  virtual float *p_intra_costs() { return nullptr; }
  virtual const PChoice *select_p(int nmb, float lambda) {
    (void)nmb; (void)lambda;
    return nullptr;
  }

  /** Trellis of the chosen candidate. coeffs: nmb * 384 levels, cbp: one per MB.
   *  which[mb] < 0 skips that MB. */
  virtual bool rd_trellis(const int *which, int nmb, int nper, int q, float lambda, int *coeffs,
                          int *cbp) {
    (void)which; (void)nmb; (void)nper; (void)q; (void)lambda; (void)coeffs; (void)cbp;
    return false;
  }

  /** Chosen candidate's DCT, nmb * 384 floats. which[mb] < 0 writes zeros. */
  virtual bool rd_gather_dct(const int *which, int nmb, int nper, float *dct) {
    (void)which; (void)nmb; (void)nper; (void)dct;
    return false;
  }

  /** H.263 levels of the chosen candidate, nmb * 384. */
  virtual bool rd_gather_levels(const int *which, int nmb, int nper, short *levels) {
    (void)which; (void)nmb; (void)nper; (void)levels;
    return false;
  }

  /**
   * Queue gather of chosen inter levels to pinned host memory without syncing.
   * finish_gather_levels syncs and returns a pointer to the internal nmb * 384 short buffer.
   * With coded_only, read only blocks selected by the winning candidate's CBP.
   */
  virtual bool start_gather_levels(const int *which, int nmb, int nper, bool coded_only = false) {
    (void)which; (void)nmb; (void)nper; (void)coded_only;
    return false;
  }
  virtual const short *finish_gather_levels() { return nullptr; }

  /** Number of B-VOP ME slots for start_b_me / finish_b_me. */
  static constexpr int kBSlots = 4;

  /* Shared by CUDA mode selection, motion compensation and CPU VLC writing. */
  struct BChoice {
    int mode, cost;
    int dx, dy, dx2, dy2, ddx, ddy;
  };

  /**
   * Queue B-VOP ME of picture `slot` against the current upload_reference plane, without
   * waiting: dir 0 (forward) before the anchor's recon replaces the reference, uploading cur;
   * dir 1 (backward) after it, reusing the cur uploaded by dir 0.
   */
  virtual bool start_b_me(int slot, int dir, const unsigned char *cur, int w, int h, int stride,
                          int range, int skip_sad, const unsigned char *cur_u = nullptr,
                          const unsigned char *cur_v = nullptr, unsigned char *device = nullptr) {
    (void)device;
    (void)slot; (void)dir; (void)cur; (void)w; (void)h; (void)stride; (void)range;
    (void)skip_sad; (void)cur_u; (void)cur_v;
    return false;
  }

  /** Both ME directions must be ready. Select and quantize in one device pass.
   *  The three outputs are indexed by MB and valid until the next B call.
   *  Only read CBP for non-skipped MBs and levels for blocks set in that CBP. */
  virtual bool b_encode_slot(int slot, const int *coloc_mv, const unsigned char *coloc_skip,
                             int nmb, int w, int h, int trb, int trd, int skip_sad, int lambda,
                             int q, const BChoice **choices, const short **levels, const int **cbp) {
    return false;
  }

  /**
   * Chroma refine both B directions. Forward reference is the previous device ref
   * (still held after a GPU recon swap), backward is the current one.
   * Replaces the CPU refine when it returns true. mv/sad are updated in place.
   */
  virtual bool b_chroma(int slot, const unsigned char *u, const unsigned char *v, int w, int h,
                        int lambda, int *mv_fwd, int *sad_fwd, int *mv_bwd, int *sad_bwd) {
    (void)slot; (void)u; (void)v; (void)w; (void)h; (void)lambda;
    (void)mv_fwd; (void)sad_fwd; (void)mv_bwd; (void)sad_bwd;
    return false;
  }

  /**
   * MC + DCT + H.263 quant of a B-VOP whose mode is already chosen, reusing `slot`'s
   * device planes when available (or uploading y/u/v if slot < 0).
   * Writes compact `n_inter` blocks of 384 shorts and `n_inter` CBPs into internal pinned
   * buffers and returns pointers valid until the next b_quantize_slot call.
   */
  virtual bool b_quantize_slot(int slot, const unsigned char *y, const unsigned char *u,
                               const unsigned char *v, const unsigned char *mode,
                               const int *inter_of, const int *dx, const int *dy, const int *dx2,
                               const int *dy2, int nmb, int n_inter, int w, int h, int q,
                               const short **out_levels, const int **out_cbp) {
    (void)slot; (void)y; (void)u; (void)v; (void)mode; (void)inter_of;
    (void)dx; (void)dy; (void)dx2; (void)dy2; (void)nmb; (void)n_inter;
    (void)w; (void)h; (void)q; (void)out_levels; (void)out_cbp;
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

  /** Page-lock a host buffer the encoder will upload. No-op if CUDA cannot lock it. */
  virtual bool pin_host(void *p, size_t n) {
    (void)p;
    (void)n;
    return false;
  }
};

/** Create CUDA backend if available. */
std::unique_ptr<GpuBackend> create_cuda_backend();

/** Create null backend (no GPU). */
std::unique_ptr<GpuBackend> create_null_backend();

}  // namespace xvidgpu

#endif
