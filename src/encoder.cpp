#include "xvidgpu.h"
#include "gpu_backend.hpp"
#include "quadrant_bitstream.hpp"
#include "dct_8x8.hpp"
#include "idct_xvid.hpp"
#include "quant.hpp"
#include "mpeg4_syntax.hpp"
#include "rate_control.hpp"
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cmath>
#include <memory>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <emmintrin.h>
#include <intrin.h>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace xvidgpu { struct EncoderImpl; }

struct xvidgpu_encoder {
  xvidgpu_params params;
  bool vol_written;
  unsigned int frame_count;
  xvidgpu::EncoderImpl *impl;
};

namespace xvidgpu {

/* XVIDGPU_PROF=1: wall time per encoder stage, printed when the encoder is destroyed. */
enum ProfStage {
  kProfIngest, kProfMotion, kProfI, kProfPMe, kProfPChroma, kProfPRd, kProfPSel, kProfPVlc, kProfPRec,
  kProfBMe, kProfBChroma, kProfBCand, kProfBSel, kProfBGpu, kProfBDct, kProfBVlc, kProfTotal,
  kProfN
};
static const char *const kProfName[kProfN] = {
  "ingest copy", "motion_score", "I-VOP", "P me", "P chroma refine", "P rd eval", "P select+mc",
  "P vlc", "P recon+upload", "B me", "B chroma refine", "B cand", "B select",
  "B GPU pipeline", "B fallback MC/Q", "B vlc", "encode total"};
static double g_prof[kProfN];
static double g_rd_gpu = 0, g_rd_score = 0;
static bool g_prof_on = std::getenv("XVIDGPU_PROF") != nullptr;

struct ProfScope {
  int id;
  std::chrono::steady_clock::time_point t0;
  explicit ProfScope(int i) : id(i) {
    if (g_prof_on)
      t0 = std::chrono::steady_clock::now();
  }
  void lap(int next) {
    if (!g_prof_on)
      return;
    const auto t1 = std::chrono::steady_clock::now();
    g_prof[id] += std::chrono::duration<double>(t1 - t0).count();
    t0 = t1;
    id = next;
  }
  ~ProfScope() { lap(id); }
};

static int g_bq_ok = 0, g_bq_skip = 0;

static void prof_report() {
  if (!g_prof_on || g_prof[kProfTotal] <= 0)
    return;
  for (int i = 0; i < kProfN; i++)
    std::fprintf(stderr, "prof %-16s %8.3f s %5.1f%%\n", kProfName[i], g_prof[i],
                 100.0 * g_prof[i] / g_prof[kProfTotal]);
  std::fprintf(stderr, "prof rd gpu call      %8.3f s\nprof rd cpu score    %8.3f s\n",
               g_rd_gpu, g_rd_score);
  std::fprintf(stderr, "prof b quant gpu      %d ok, %d cpu\n", g_bq_ok, g_bq_skip);
}

struct PendingPic {
  std::shared_ptr<unsigned char> device;
  std::vector<unsigned char> buf;
  size_t ysz = 0, uvsz = 0;
  unsigned display = 0;
  /* Half-res motion-compensated SAD vs the previous source frame, x16 per pixel. */
  int motion = 0;
  int future = -1;  // Mean motion forecast, -1 for a frame with no lookahead.
  bool use_preload = false;
  int cut_gen = -1;
  bool cut_val = false;
  unsigned char *y() { return buf.data(); }
  const unsigned char *y() const { return buf.data(); }
  unsigned char *u() { return buf.data() + ysz; }
  const unsigned char *u() const { return buf.data() + ysz; }
  unsigned char *v() { return buf.data() + ysz + uvsz; }
  const unsigned char *v() const { return buf.data() + ysz + uvsz; }
  void allocate(unsigned w, unsigned h) {
    ysz = (size_t)w * (size_t)h;
    uvsz = ysz / 4;
    const size_t n = ysz + 2 * uvsz;
    if (buf.size() != n)
      buf.resize(n);
  }
};

struct BCand {
  int dir0 = 0, dir = 0, ddx = 0, ddy = 0, bi = 0, bfx = 0, bfy = 0, bbx = 0, bby = 0;
  int ink = 0;
  int pre = 0; /* dir0 and ink already filled; the cand loop must not recompute them */
};

struct ReadyVop {
  std::vector<unsigned char> bytes;
  int keyframe = 0;
};

/* Rate-distortion candidate of a P-VOP MB: squared error in the DCT domain and coefficient
 * bits; bits < 0 marks a candidate that was not evaluated. */
struct RdCand {
  int dx, dy, cbp, bits;
  float d;
};

struct EncoderImpl {
  BitstreamWriter bs;
  std::vector<unsigned char> extra;
  std::unique_ptr<GpuBackend> gpu;
  std::unique_ptr<GpuBuffer> scaled_frames;

  unsigned mb_w = 0, mb_h = 0, width = 0, height = 0;
  std::vector<unsigned char> rec_y, rec_u, rec_v;
  std::vector<unsigned char> cur_y, cur_u, cur_v;
  std::vector<int> dc_lum;   /* (2*mb_h+1) * (2*mb_w+1), border = 1024 */
  std::vector<int> dc_cb, dc_cr;
  int dc_lum_stride = 0;
  int last_time_base = 0;
  int past_ref_time_base = 0;
  int qscale = 8;
  /* ±32 px search, half-pel: mvd can reach ~128 hp → fcode 4. */
  int fcode = 4;
  std::vector<int> sad_scratch;
  int keyint = 100;
  RateControl rc;
  bool have_ref = false;
  int stat_skip = 0, stat_intra = 0, stat_inter = 0;
  int64_t stat_sad = 0, stat_absmv = 0;
  bool gpu_ref_ready = false;
  bool chroma_gpu = false;
  /* B-VOPs of the group being coded; bit i of b_gpu_fwd / b_gpu_both: slot i has forward /
   * both directions of GPU ME queued. */
  const PendingPic *b_group[GpuBackend::kBSlots] = {};
  int b_group_n = 0;
  int b_slot = -1;
  bool b_fwd_tried = false;
  unsigned b_gpu_fwd = 0, b_gpu_both = 0;
  std::vector<float> intra_blocks;
  /* Intra MB levels, DC diffs and cbp between DC prediction and the row-parallel VLC. */
  std::vector<int> intra_levels, intra_dcd, intra_cbp;
  /* One writer per MB row; rows are written in parallel and appended in order. */
  std::vector<BitstreamWriter> row_bs;
  bool env_dc_only = false;
  bool env_cpu_me = false;
  bool env_gpu_rd = false;
  bool env_cpu_recon = false;
  bool env_mv0 = false;
  bool env_p_skip = false;
  bool env_no_intra_p = false;
  bool env_stats = false;
  int env_debug_mb = -1;
  int nthreads = 1;
  bool me_launched = false;
  unsigned me_launched_disp = ~0u;
  int me_launched_q = -1;
  const unsigned char *pic_y = nullptr, *pic_u = nullptr, *pic_v = nullptr;
  std::vector<int> inter_cbp;
  std::vector<int> inter_coeffs;
  /* B-VOP levels from the GPU quantizer, one MB at a time (skipped MBs stay unread). */
  std::vector<short> b_levels;
  std::vector<int> mean_sad;
  std::vector<RdCand> rd_cands;
  std::vector<int> rd_coeffs;
  /* GPU MC+DCT of inter candidates: num_mb * 3 * 384 floats. Trellis runs on the winner only. */
  std::vector<float> rd_dct;
  std::vector<float> all_scratch;
  std::vector<int> mv_scratch;
  std::vector<unsigned char> pred_y, pred_u, pred_v;
  /* Persistent P-VOP recon upload: kind, mv, cbp, 384 levels per MB. */
  std::vector<unsigned char> recon_kind;
  std::vector<int> recon_mv, recon_cbp, recon_intra;
  std::vector<short> recon_coef;
  std::vector<unsigned char> mb_kind, mb_q;
  std::vector<signed char> mb_dquant;
  std::vector<int> mb_dx, mb_dy, mb_px, mb_py, inter_of;
  std::vector<int> mvd4;
  std::unique_ptr<GpuBuffer> gpu_coeff;
  std::unique_ptr<GpuBuffer> gpu_cur_y;
  std::unique_ptr<GpuBuffer> gpu_ref_y;
  std::unique_ptr<GpuBuffer> gpu_mv;

  int max_bframes = 0;
  int bcode = 4;
  float inter_deadzone = 0.f;
  /* Trellis lambda = trellis_k * q^2 (squared error per bit); 0 = plain rounding. Swept
   * 0.15..2 against xvid_encraw: below ~0.4 it codes more coefficients than plain rounding. */
  float trellis_k = 0.45f;
  /* P-VOP MB mode by min D + rd_k * q^2 * bits over transformed candidates; 0 = SAD heuristics. */
  float rd_k = 0.45f;
  /* PendingPic::motion at which a frame ends the B run (becomes P): 2 per half-res pixel,
   * swept 12..120 on the bench clips. */
  int b_motion_thresh = 32;
  int mv_lambda = 12;
  /* VOP header fields known before coding; P/B write it once MVs fix fcode/bcode. */
  struct {
    int coding_type;
    unsigned modulo, time_mod;
    int tbits;
  } hdr = {};
  unsigned next_display = 0;
  unsigned last_ref_display = 0;
  unsigned future_ref_display = 0;
  std::vector<unsigned char> half_plane;
  std::vector<int> half_mv, half_sad;
  std::vector<PendingPic> pending;
  std::vector<PendingPic> pic_free;
  const short *gpu_lev = nullptr;
  std::vector<int> p_gdx, p_gdy, p_gbits, p_gcbp, p_which;
  std::vector<int> p_row_mx, p_row_my, p_prev_mx, p_prev_my;
  std::vector<float> p_gd;
  std::vector<unsigned char> b_alt_y, b_alt_u, b_alt_v;
  std::vector<int> b_bdx2, b_bdy2, b_ddx, b_ddy;
  std::vector<BCand> b_cand;
  std::vector<unsigned char> b_chroma_skip;
  bool env_gpu_bchroma = false;
  bool env_cpu_bvop = false;
  /* Last anchor reconstruction is on the device, so a B-VOP can quantize there. */
  bool b_refs_on_gpu = false;
  std::vector<unsigned char> prev_half;
  std::vector<ReadyVop> ready;
  size_t ready_r = 0;
  std::vector<unsigned char> last_y, last_u, last_v;
  std::vector<int> coloc_mv;
  std::vector<unsigned char> coloc_skip;
  std::vector<int> mv_bwd;
  std::vector<int> sad_bwd;
  std::vector<int> mv_field;

  /* Next frame the job has already read. pre_* is a ME queued against it. */
  std::atomic<const unsigned char *> hint_y{nullptr};
  const unsigned char *hint_u = nullptr, *hint_v = nullptr;
  const unsigned char *pre_y = nullptr;
  int pre_q = -1;
  bool pre_armed = false;
  bool pre_did_chroma = false;
  bool use_preload = false;
  unsigned pre_sum = 0;
  int pre_gen = 0;
  int ref_gen = 0;
  bool me_check = false;
  std::vector<int> me_check_mv, me_check_sad;
  /* Both the new reference and the previous one are still on the device. */
  bool plate = false;
  bool card_q2 = false;
  bool host_recon_pending = false;
  bool dual_ref = false;

  std::thread recon_th;
  std::mutex recon_mu;
  std::condition_variable recon_cv;
  bool recon_stop = false, recon_req = false, recon_ack = false, recon_ok = false;
  const unsigned char *rj_kind = nullptr;
  const int *rj_mv = nullptr, *rj_cbp = nullptr, *rj_intra = nullptr;
  const short *rj_coef = nullptr;
  int rj_nintra = 0, rj_nmb = 0, rj_w = 0, rj_h = 0, rj_q = 0;

  ~EncoderImpl();
  void recon_worker_main();
  void stop_recon_worker();
  bool queue_recon(const unsigned char *kind, const int *mv, const int *cbp, const short *coef,
                   const int *intra_at, int n_intra, int nmb, int w, int h, int q);
  bool wait_recon();
  void arm_preload(bool use_next);
  void settle_preload();
  void drop_preload();
};

EncoderImpl::~EncoderImpl() {
  stop_recon_worker();
  gpu.reset();  // Unregister swapped host buffers before PendingPic releases storage.
}

void EncoderImpl::stop_recon_worker() {
  {
    std::lock_guard<std::mutex> lk(recon_mu);
    recon_stop = true;
  }
  recon_cv.notify_all();
  if (recon_th.joinable())
    recon_th.join();
}

void EncoderImpl::recon_worker_main() {
  if (gpu)
    gpu->bind_thread();
  for (;;) {
    std::unique_lock<std::mutex> lk(recon_mu);
    recon_cv.wait(lk, [&] { return recon_req || recon_stop; });
    if (recon_stop && !recon_req)
      return;
    GpuBackend *g = gpu.get();
    const unsigned char *kind = rj_kind;
    const int *mv = rj_mv, *cbp = rj_cbp, *intra = rj_intra;
    const short *coef = rj_coef;
    const int n_intra = rj_nintra, nmb = rj_nmb, w = rj_w, h = rj_h, q = rj_q;
    lk.unlock();
    const bool ok = g && g->launch_recon(kind, mv, cbp, coef, intra, n_intra, nmb, w, h, q);
    if (ok)
      arm_preload(true);
    lk.lock();
    recon_ok = ok;
    recon_req = false;
    recon_ack = true;
    lk.unlock();
    recon_cv.notify_all();
  }
}

void EncoderImpl::arm_preload(bool use_next) {
  /* Off until the side-stream search matches the normal ME bit for bit.
   * A single mismatched frame changes every picture after it. */
  (void)use_next;
  return;
  if (std::getenv("XVIDGPU_NO_PRELOAD") || pre_armed || env_cpu_me || !gpu ||
      !hint_y.load(std::memory_order_acquire))
    return;
  /* A B-run means the prefetched frame is the next B, not the next P. */
  if (max_bframes > 0 && b_group_n > 0)
    return;
  const unsigned char *y = hint_y.load(std::memory_order_acquire);
  const int q = rc.q;
  const int skip = std::min(16 * q, 240);
  const int lam = env_gpu_rd && !env_mv0 ? mv_lambda * q : -1;
  if (!gpu->preload_p_me(y, hint_u, hint_v, (int)width, (int)height, skip, lam, use_next))
    return;
  pre_y = y;
  pre_q = q;
  pre_did_chroma = lam >= 0;
  pre_sum = 2166136261u;
  const int npx = (int)width * (int)height;
  for (int i = 0; i < npx; i++)
    pre_sum = (pre_sum ^ y[i]) * 16777619u;
  pre_gen = ref_gen;
  pre_armed = true;
}

void EncoderImpl::drop_preload() {
  if (gpu && pre_armed)
    gpu->drop_preload_p_me();
  pre_armed = false;
  pre_y = nullptr;
  use_preload = false;
}

void EncoderImpl::settle_preload() {
  if (!pre_armed)
    return;
  if (rc.q != pre_q)
    drop_preload();
}

bool EncoderImpl::queue_recon(const unsigned char *kind, const int *mv, const int *cbp,
                              const short *coef, const int *intra_at, int n_intra, int nmb, int w,
                              int h, int q) {
  if (!gpu)
    return false;
  if (!recon_th.joinable())
    recon_th = std::thread([this] { recon_worker_main(); });
  {
    std::lock_guard<std::mutex> lk(recon_mu);
    rj_kind = kind;
    rj_mv = mv;
    rj_cbp = cbp;
    rj_coef = coef;
    rj_intra = intra_at;
    rj_nintra = n_intra;
    rj_nmb = nmb;
    rj_w = w;
    rj_h = h;
    rj_q = q;
    recon_ack = false;
    recon_req = true;
  }
  recon_cv.notify_all();
  return true;
}

bool EncoderImpl::wait_recon() {
  std::unique_lock<std::mutex> lk(recon_mu);
  recon_cv.wait(lk, [&] { return recon_ack; });
  recon_ack = false;
  return recon_ok;
}

static const char *g_backend_name = "cpu";

static int choose_thread_count(bool cuda_sd) {
  if (const char *e = std::getenv("XVIDGPU_THREADS")) {
    const int n = std::atoi(e);
    return n > 0 ? n : 1;
  }
  int n = (int)std::thread::hardware_concurrency();
  if (n > 2)
    n -= 1;
  // Small GPU frames leave only a few dozen CPU rows per barrier. Reserve
  // cores for decode and audio, unless the caller explicitly chose a size.
  n = std::min(n, cuda_sd ? 8 : 16);
  if (n < 1)
    n = 1;
  return n;
}

template <typename Fn>
static void parallel_static(int nthreads, int count, Fn &&fn) {
  if (count <= 0)
    return;
  if (count == 1 || nthreads <= 1) {
    fn(0, count);
    return;
  }
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(nthreads)
  for (int t = 0; t < nthreads; t++) {
    const int a = (int)((long long)count * t / nthreads);
    const int b = (int)((long long)count * (t + 1) / nthreads);
    if (a < b)
      fn(a, b);
  }
#else
  parallel_range(nthreads, count, std::forward<Fn>(fn));
#endif
}

template <typename Fn>
static void parallel_range(int nthreads, int count, Fn &&fn) {
  if (count <= 0)
    return;
  if (count == 1 || nthreads <= 1) {
    fn(0, count);
    return;
  }
#ifdef _OPENMP
  /* MB cost varies by orders of magnitude (skip vs RD intra): equal static slices leave
   * threads idle behind the one that got the detailed area. */
  const int grain = std::max(1, count / (nthreads * 8));
  const int nchunks = (count + grain - 1) / grain;
#pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
  for (int c = 0; c < nchunks; c++)
    fn(c * grain, std::min(count, (c + 1) * grain));
#else
  const int nt = std::min(nthreads, count);
  std::vector<std::thread> th;
  th.reserve((size_t)nt - 1);
  const int chunk = (count + nt - 1) / nt;
  for (int tid = 1; tid < nt; tid++) {
    const int a = tid * chunk;
    const int b = std::min(count, a + chunk);
    if (a < b)
      th.emplace_back([=, &fn] { fn(a, b); });
  }
  fn(0, std::min(count, chunk));
  for (auto &t : th)
    t.join();
#endif
}

static void fill_plane(std::vector<unsigned char> &dst, int dw, int dh,
                       const unsigned char *src, int src_stride, int fill) {
  const size_t n = (size_t)dw * (size_t)dh;
  if (dst.size() != n)
    dst.resize(n);
  if (!src) {
    std::memset(dst.data(), fill, n);
    return;
  }
  if (src_stride == dw) {
    std::memcpy(dst.data(), src, n);
    return;
  }
  for (int y = 0; y < dh; y++)
    std::memcpy(dst.data() + y * dw, src + y * src_stride, (size_t)dw);
}

static void load_block(float *b, const unsigned char *plane, int stride, int x, int y) {
  const __m128i z = _mm_setzero_si128();
  for (int i = 0; i < 8; i++) {
    const __m128i v = _mm_loadl_epi64((const __m128i *)(plane + (y + i) * stride + x));
    const __m128i w = _mm_unpacklo_epi8(v, z);
    const __m128i sign = _mm_setzero_si128();
    _mm_storeu_ps(b + i * 8, _mm_cvtepi32_ps(_mm_unpacklo_epi16(w, sign)));
    _mm_storeu_ps(b + i * 8 + 4, _mm_cvtepi32_ps(_mm_unpackhi_epi16(w, sign)));
  }
}

static void load_residual(float *b, const unsigned char *cur, const unsigned char *ref,
                          int stride, int x, int y) {
  for (int i = 0; i < 8; i++) {
    const __m128i vc = _mm_loadl_epi64((const __m128i *)(cur + (y + i) * stride + x));
    const __m128i vr = _mm_loadl_epi64((const __m128i *)(ref + (y + i) * stride + x));
    const __m128i z = _mm_setzero_si128();
    const __m128i d = _mm_sub_epi16(_mm_unpacklo_epi8(vc, z), _mm_unpacklo_epi8(vr, z));
    const __m128i sign = _mm_srai_epi16(d, 15);
    _mm_storeu_ps(b + i * 8, _mm_cvtepi32_ps(_mm_unpacklo_epi16(d, sign)));
    _mm_storeu_ps(b + i * 8 + 4, _mm_cvtepi32_ps(_mm_unpackhi_epi16(d, sign)));
  }
}

static void scale_mpeg(float *b) {
  /* Orthonormal 2D DCT-II DC is already 8*mean, same as MPEG FDCT. */
  (void)b;
}

static void unscale_mpeg(float *b) {
  (void)b;
}

static void store_idct_add(const int16_t *b, unsigned char *plane, int stride, int x, int y, int add) {
  const __m128i z = _mm_setzero_si128();
  for (int i = 0; i < 8; i++) {
    unsigned char *p = plane + (y + i) * stride + x;
    const __m128i id = _mm_loadu_si128((const __m128i *)(b + i * 8));
    if (add) {
      const __m128i pix = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)p), z);
      _mm_storel_epi64((__m128i *)p, _mm_packus_epi16(_mm_adds_epi16(id, pix), z));
    } else {
      _mm_storel_epi64((__m128i *)p, _mm_packus_epi16(id, z));
    }
  }
}

static void store_idct(const int16_t *b, unsigned char *plane, int stride, int x, int y) {
  store_idct_add(b, plane, stride, x, y, 0);
}

static void recon_block(float *coeffs, int qscale, bool intra, int dc_scale,
                        unsigned char *plane, int stride, int x, int y, int add) {
  float tmp[64];
  std::memcpy(tmp, coeffs, sizeof(tmp));
  if (intra)
    dequant_intra_h263(tmp, qscale, dc_scale);
  else
    dequant_inter_h263(tmp, qscale);
  int16_t ib[64];
  for (int k = 0; k < 64; k++)
    ib[k] = (int16_t)std::lround(tmp[k]);
  idct_xvid(ib);
  store_idct_add(ib, plane, stride, x, y, add);
}

static void dct_all(EncoderImpl *impl, float *all, int num_blocks) {
  parallel_range(impl->nthreads, num_blocks, [&](int a, int b) {
    for (int i = a; i < b; i++)
      dct_8x8_fwd(&all[i * 64]);
  });
}

static int sad16(const unsigned char *a, const unsigned char *b, int stride, int ax, int ay, int bx, int by) {
  __m128i acc = _mm_setzero_si128();
  for (int y = 0; y < 16; y++) {
    const __m128i pa = _mm_loadu_si128((const __m128i *)(a + (ay + y) * stride + ax));
    const __m128i pb = _mm_loadu_si128((const __m128i *)(b + (by + y) * stride + bx));
    acc = _mm_add_epi64(acc, _mm_sad_epu8(pa, pb));
  }
  return _mm_cvtsi128_si32(acc) + _mm_cvtsi128_si32(_mm_srli_si128(acc, 8));
}

static int sad16_buf(const unsigned char *cur, int stride, int bx, int by, const unsigned char pred[256]) {
  __m128i acc = _mm_setzero_si128();
  for (int y = 0; y < 16; y++) {
    const __m128i pa = _mm_loadu_si128((const __m128i *)(cur + (by + y) * stride + bx));
    const __m128i pb = _mm_loadu_si128((const __m128i *)(pred + y * 16));
    acc = _mm_add_epi64(acc, _mm_sad_epu8(pa, pb));
  }
  return _mm_cvtsi128_si32(acc) + _mm_cvtsi128_si32(_mm_srli_si128(acc, 8));
}

static int sad8_buf(const unsigned char *cur, int stride, int bx, int by, const unsigned char pred[64]) {
  __m128i acc = _mm_setzero_si128();
  for (int y = 0; y < 8; y += 2) {
    const __m128i pa = _mm_unpacklo_epi64(
        _mm_loadl_epi64((const __m128i *)(cur + (by + y) * stride + bx)),
        _mm_loadl_epi64((const __m128i *)(cur + (by + y + 1) * stride + bx)));
    const __m128i pb = _mm_loadu_si128((const __m128i *)(pred + y * 8));
    acc = _mm_add_epi64(acc, _mm_sad_epu8(pa, pb));
  }
  return _mm_cvtsi128_si32(acc) + _mm_cvtsi128_si32(_mm_srli_si128(acc, 8));
}

/* Mostly one flat colour, with a thin stroke. Titles and logos, not a photograph. */
static bool letter_block(const unsigned char *y, int stride, int x, int y0) {
  int mn = 255, mx = 0;
  for (int r = 0; r < 16; r++) {
    const unsigned char *p = y + (y0 + r) * stride + x;
    for (int c = 0; c < 16; c++) {
      const int v = p[c];
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    }
  }
  if (mx - mn < 32)
    return false;
  int near = 0;
  for (int r = 0; r < 16; r++) {
    const unsigned char *p = y + (y0 + r) * stride + x;
    for (int c = 0; c < 16; c++) {
      const int v = p[c];
      if (v - mn <= 24 || mx - v <= 24)
        near++;
    }
  }
  return near >= 192;
}

/* Black plate with some edges: end credits, a title card. Not a night scene full of detail.
 * Rows are stepped: a full scan was visible at 1000 fps. Dense type is allowed. */
static bool graphics_plate(const unsigned char *y, int w, int h) {
  int dark = 0, edges = 0, n = 0;
  const int total = ((h + 3) / 4) * (w / 2);
  for (int row = 0; row < h; row += 4) {
    const unsigned char *r = y + row * w;
    for (int x = 0; x + 1 < w; x += 2) {
      const int p = r[x];
      int d = p - r[x + 1];
      if (d < 0)
        d = -d;
      if (row + 1 < h) {
        int dv = p - y[(row + 1) * w + x];
        if (dv < 0)
          dv = -dv;
        if (dv > d)
          d = dv;
      }
      if (p < 28)
        dark++;
      if (d >= 40)
        edges++;
      n++;
    }
    if ((row & 28) == 28) {
      const int left = total - n;
      if (left > 0 && (dark + left) * 5 < total * 4)
        return false;
    }
  }
  return n > 0 && dark * 5 >= n * 4 && edges >= 16;
}

/* A new title card: the frame is a plate and the strokes do not match the previous picture. */
static bool card_changed(const unsigned char *cur, const unsigned char *ref, int w, int h) {
  if (!cur || !graphics_plate(cur, w, h))
    return false;
  if (!ref)
    return true;
  int n = 0;
  int sum = 0;
  for (int my = 0; my < h / 16; my++) {
    for (int mx = 0; mx < w / 16; mx++) {
      const int x = mx * 16, y = my * 16;
      if (!letter_block(cur, w, x, y))
        continue;
      const int s = sad16(cur, ref, w, x, y, x, y);
      if (s < 128)
        continue;
      sum += s;
      n++;
    }
  }
  return n >= 8 && sum / n >= 400;
}

static int sad16_mean(const unsigned char *p, int stride, int x, int y) {
  __m128i acc = _mm_setzero_si128();
  const __m128i zero = _mm_setzero_si128();
  for (int i = 0; i < 16; i++) {
    const __m128i r = _mm_loadu_si128((const __m128i *)(p + (y + i) * stride + x));
    acc = _mm_add_epi64(acc, _mm_sad_epu8(r, zero));
  }
  const int sum = _mm_cvtsi128_si32(acc) + _mm_cvtsi128_si32(_mm_srli_si128(acc, 8));
  const int mean = (sum + 128) >> 8;
  const __m128i m = _mm_set1_epi8((char)mean);
  acc = _mm_setzero_si128();
  for (int i = 0; i < 16; i++) {
    const __m128i r = _mm_loadu_si128((const __m128i *)(p + (y + i) * stride + x));
    acc = _mm_add_epi64(acc, _mm_sad_epu8(r, m));
  }
  return _mm_cvtsi128_si32(acc) + _mm_cvtsi128_si32(_mm_srli_si128(acc, 8));
}

static int clip_mv(int v, int lo, int hi) {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

static void copy_block_hp(unsigned char *dst, int dst_stride,
                          const unsigned char *src, int src_stride, int sw, int sh,
                          int x0, int y0, int bw, int bh, int hx, int hy);

static int mv_cost(int sad, int dx, int dy, int px, int py, int q) {
  return sad + q * (std::abs(dx - px) + std::abs(dy - py));
}

/* Hexagon + diamond, ±range px. Coarse steps first so fast motion is not a 1-pel walk. */
static void me_cpu(const unsigned char *cur, const unsigned char *ref,
                   int w, int h, int stride, int *mv, int *sad_out, int range, int qscale,
                   int nthreads = 1, bool reset_rows = false) {
  static const int kDia[4][2] = {{0, -1}, {0, 1}, {-1, 0}, {1, 0}};
  static const int kHex[6][2] = {{2, 0}, {-2, 0}, {1, 2}, {-1, 2}, {1, -2}, {-1, -2}};
  static const int kCoarse[20][2] = {
      {16, 0}, {-16, 0}, {0, 16}, {0, -16}, {16, 16}, {16, -16}, {-16, 16}, {-16, -16},
      {32, 0}, {-32, 0}, {0, 32}, {0, -32},
      {48, 0}, {-48, 0}, {0, 48}, {0, -48}, {48, 48}, {48, -48}, {-48, 48}, {-48, -48}};
  const int mb_w = w / 16, mb_h = h / 16;
  /* q-scaled early-out becomes a no-search skip at q=31 (24*31=744). Cap it. */
  const int good_enough = std::min(16 * (qscale > 0 ? qscale : 8), 240);
  /* nthreads > 1: rows run in parallel, so a row starts from a zero predictor instead of the
   * row above. */
  const bool row_par = nthreads > 1 || reset_rows;
  parallel_range(nthreads, mb_h, [&](int ra, int rb) {
  for (int my = ra; my < rb; my++) {
    for (int mx = 0; mx < mb_w; mx++) {
      const int bx = mx * 16, by = my * 16;
      const int min_dx = std::max(-bx, -range);
      const int max_dx = std::min(w - 16 - bx, range);
      const int min_dy = std::max(-by, -range);
      const int max_dy = std::min(h - 16 - by, range);
      int pred_x = 0, pred_y = 0;
      if (mx > 0) {
        pred_x = mv[(my * mb_w + mx - 1) * 2 + 0];
        pred_y = mv[(my * mb_w + mx - 1) * 2 + 1];
      } else if (my > 0 && !row_par) {
        pred_x = mv[((my - 1) * mb_w + mx) * 2 + 0];
        pred_y = mv[((my - 1) * mb_w + mx) * 2 + 1];
      }
      pred_x = clip_mv(pred_x, min_dx, max_dx);
      pred_y = clip_mv(pred_y, min_dy, max_dy);

      int bdx = 0, bdy = 0;
      int best_sad = sad16(cur, ref, stride, bx, by, bx, by);
      int best_cost = mv_cost(best_sad, 0, 0, pred_x, pred_y, qscale);

      auto consider = [&](int dx, int dy) {
        if (dx < min_dx || dx > max_dx || dy < min_dy || dy > max_dy)
          return;
        const int s = sad16(cur, ref, stride, bx, by, bx + dx, by + dy);
        const int c = mv_cost(s, dx, dy, pred_x, pred_y, qscale);
        if (c < best_cost) {
          best_cost = c;
          best_sad = s;
          bdx = dx;
          bdy = dy;
        }
      };

      consider(pred_x, pred_y);
      if (best_sad > good_enough) {
        for (int i = 0; i < 20; i++)
          consider(kCoarse[i][0], kCoarse[i][1]);
        bool moved = true;
        for (int iter = 0; moved && iter < 8; iter++) {
          moved = false;
          const int cx = bdx, cy = bdy;
          for (int i = 0; i < 6; i++) {
            const int odx = bdx, ody = bdy;
            consider(cx + kHex[i][0], cy + kHex[i][1]);
            if (bdx != odx || bdy != ody)
              moved = true;
          }
        }
        moved = true;
        for (int iter = 0; moved && iter < 8; iter++) {
          moved = false;
          for (int i = 0; i < 4; i++) {
            const int odx = bdx, ody = bdy;
            consider(bdx + kDia[i][0], bdy + kDia[i][1]);
            if (bdx != odx || bdy != ody)
              moved = true;
          }
        }
      }

      mv[(my * mb_w + mx) * 2 + 0] = bdx;
      mv[(my * mb_w + mx) * 2 + 1] = bdy;
      if (sad_out)
        sad_out[my * mb_w + mx] = best_sad;
    }
  }
  });
}

static void me_hpel_refine(const unsigned char *cur, const unsigned char *ref,
                           int w, int h, int stride, int *mv, int *sad_out, int qscale,
                           int nthreads) {
  const int mb_w = w / 16, mb_h = h / 16;
  const int num_mb = mb_w * mb_h;
  parallel_range(nthreads, num_mb, [&](int a, int b) {
    unsigned char tmp[256];
    for (int mvi = a; mvi < b; mvi++) {
      const int mx = mvi % mb_w;
      const int my = mvi / mb_w;
      const int bx = mx * 16, by = my * 16;
      int dx = mv[mvi * 2] * 2;
      int dy = mv[mvi * 2 + 1] * 2;
      int best = sad_out ? sad_out[mvi] : 0x7fffffff;
      int bdx = dx, bdy = dy;
      for (int hy = -1; hy <= 1; hy++) {
        for (int hx = -1; hx <= 1; hx++) {
          if (hx == 0 && hy == 0)
            continue;
          const int ndx = dx + hx, ndy = dy + hy;
          const int x0 = bx + (ndx >> 1), y0 = by + (ndy >> 1);
          if (x0 < -1 || y0 < -1 || x0 + 16 > w || y0 + 16 > h)
            continue;
          copy_block_hp(tmp, 16, ref, stride, w, h, x0, y0, 16, 16, ndx & 1, ndy & 1);
          const int s = sad16_buf(cur, stride, bx, by, tmp);
          if (s < best) {
            best = s;
            bdx = ndx;
            bdy = ndy;
          }
        }
      }
      mv[mvi * 2] = bdx;
      mv[mvi * 2 + 1] = bdy;
      if (sad_out)
        sad_out[mvi] = best;
    }
  });
}

/* After the first search, steal a neighbor MV if this MB still looks unmatched.
 * Radial / zoom motion (POV rides) is poorly captured by a left-only predictor. */
static void me_neighbor_rescue(const unsigned char *cur, const unsigned char *ref,
                               int w, int h, int stride, int *mv, int *sad_out, int range) {
  const int mb_w = w / 16, mb_h = h / 16;
  static const int kOff[8][2] = {
      {-1, 0}, {1, 0}, {0, -1}, {0, 1}, {-1, -1}, {1, -1}, {-1, 1}, {1, 1}};
  static const int kDia[4][2] = {{0, -1}, {0, 1}, {-1, 0}, {1, 0}};
  for (int my = 0; my < mb_h; my++) {
    for (int mx = 0; mx < mb_w; mx++) {
      const int i = my * mb_w + mx;
      if (sad_out[i] < 800)
        continue;
      const int bx = mx * 16, by = my * 16;
      const int min_dx = std::max(-bx, -range);
      const int max_dx = std::min(w - 16 - bx, range);
      const int min_dy = std::max(-by, -range);
      const int max_dy = std::min(h - 16 - by, range);
      int bdx = mv[i * 2], bdy = mv[i * 2 + 1], best = sad_out[i];
      auto try_mv = [&](int dx, int dy) {
        dx = clip_mv(dx, min_dx, max_dx);
        dy = clip_mv(dy, min_dy, max_dy);
        const int s = sad16(cur, ref, stride, bx, by, bx + dx, by + dy);
        if (s < best) {
          best = s;
          bdx = dx;
          bdy = dy;
        }
      };
      for (int k = 0; k < 8; k++) {
        const int nx = mx + kOff[k][0], ny = my + kOff[k][1];
        if (nx < 0 || ny < 0 || nx >= mb_w || ny >= mb_h)
          continue;
        try_mv(mv[(ny * mb_w + nx) * 2], mv[(ny * mb_w + nx) * 2 + 1]);
      }
      for (int k = 0; k < 4; k++)
        try_mv(bdx + kDia[k][0], bdy + kDia[k][1]);
      mv[i * 2] = bdx;
      mv[i * 2 + 1] = bdy;
      sad_out[i] = best;
    }
  }
}

static int avg_colocated_sad(const unsigned char *cur, const unsigned char *ref, int w, int h,
                             int nthreads) {
  const int mb_w = w / 16, mb_h = h / 16;
  const int n = mb_w * mb_h;
  if (n <= 0)
    return 0;
  std::atomic<int64_t> sum{0};
  parallel_static(nthreads, n, [&](int a, int b) {
    int64_t s = 0;
    for (int i = a; i < b; i++) {
      const int mx = i % mb_w, my = i / mb_w;
      s += sad16(cur, ref, w, mx * 16, my * 16, mx * 16, my * 16);
    }
    sum.fetch_add(s, std::memory_order_relaxed);
  });
  return (int)(sum.load(std::memory_order_relaxed) / n);
}

static int median3(int a, int b, int c) {
  if (a > b) std::swap(a, b);
  if (b > c) std::swap(b, c);
  if (a > b) std::swap(a, b);
  return b;
}

static void reset_dc(EncoderImpl *impl) {
  std::fill(impl->dc_lum.begin(), impl->dc_lum.end(), 1024);
  std::fill(impl->dc_cb.begin(), impl->dc_cb.end(), 1024);
  std::fill(impl->dc_cr.begin(), impl->dc_cr.end(), 1024);
}

static void store_dc_invalid(EncoderImpl *impl, int mx, int my) {
  const int sl = impl->dc_lum_stride;
  for (int i = 0; i < 4; i++) {
    const int lx = mx * 2 + (i & 1);
    const int ly = my * 2 + (i >> 1);
    impl->dc_lum[(ly + 1) * sl + (lx + 1)] = 1024;
  }
  const int sw = (int)impl->mb_w + 1;
  impl->dc_cb[(my + 1) * sw + (mx + 1)] = 1024;
  impl->dc_cr[(my + 1) * sw + (mx + 1)] = 1024;
}

/* DC prediction reads the left/top neighbours' DC, so it runs in raster order; the VLC
 * (write_intra_coded) can then run on any thread. Stores the clamped DC level in coeffs and
 * returns cbp. */
static int predict_intra_dc(EncoderImpl *impl, int coeffs[6][64], int mx, int my,
                            int dc_diff[6]) {
  const int sl = impl->dc_lum_stride;
  int cbp = 0;
  int recon_dc[6];

  const int y_scale = mpeg4_y_dc_scale(impl->qscale);
  const int c_scale = mpeg4_c_dc_scale(impl->qscale);
  for (int i = 0; i < 6; i++) {
    const int is_luma = i < 4;
    const int dc_scale = is_luma ? y_scale : c_scale;
    int left, top, diag;
    if (is_luma) {
      const int lx = mx * 2 + (i & 1);
      const int ly = my * 2 + (i >> 1);
      const int x = lx + 1, y = ly + 1;
      left = impl->dc_lum[y * sl + (x - 1)];
      diag = impl->dc_lum[(y - 1) * sl + (x - 1)];
      top = impl->dc_lum[(y - 1) * sl + x];
    } else {
      auto &plane = (i == 4) ? impl->dc_cb : impl->dc_cr;
      const int sw = (int)impl->mb_w + 1;
      const int x = mx + 1, y = my + 1;
      left = plane[y * sw + (x - 1)];
      diag = plane[(y - 1) * sw + (x - 1)];
      top = plane[(y - 1) * sw + x];
    }
    const int pred = mpeg4_pred_dc(left, diag, top);
    int pred_q = (pred + (dc_scale >> 1)) / dc_scale;
    int quant_dc = coeffs[i][0];
    const int max_qdc = 2047 / dc_scale;
    if (quant_dc < 0) quant_dc = 0;
    if (quant_dc > max_qdc) quant_dc = max_qdc;
    dc_diff[i] = quant_dc - pred_q;
    if (dc_diff[i] > 255) dc_diff[i] = 255;
    if (dc_diff[i] < -255) dc_diff[i] = -255;
    int level = pred_q + dc_diff[i];
    if (level < 0) {
      dc_diff[i] = -pred_q;
      level = 0;
    }
    if (level > max_qdc) {
      dc_diff[i] = max_qdc - pred_q;
      level = max_qdc;
    }
    coeffs[i][0] = level;
    recon_dc[i] = level * dc_scale;
    if (recon_dc[i] > 2047) recon_dc[i] = 2047;
    /* Store immediately so later blocks in this MB see the same neighbors as the decoder. */
    if (i < 4) {
      const int lx = mx * 2 + (i & 1);
      const int ly = my * 2 + (i >> 1);
      impl->dc_lum[(ly + 1) * sl + (lx + 1)] = recon_dc[i];
    } else {
      auto &plane = (i == 4) ? impl->dc_cb : impl->dc_cr;
      const int sw = (int)impl->mb_w + 1;
      plane[(my + 1) * sw + (mx + 1)] = recon_dc[i];
    }
    if (impl->env_debug_mb >= 0 && my * (int)impl->mb_w + mx == impl->env_debug_mb)
      std::fprintf(stderr, "  blk%d qdc=%d pred=%d pred_q=%d diff=%d recon=%d scale=%d L=%d T=%d D=%d\n",
                   i, quant_dc, pred, pred_q, dc_diff[i], recon_dc[i], dc_scale, left, top, diag);
    if (block_last_ac(coeffs[i]) > 0)
      cbp |= 1 << (5 - i);
  }
  return cbp;
}

static void write_intra_coded(BitstreamWriter &bs, const int coeffs[6][64], const int dc_diff[6],
                              int cbp, bool p_vop, int delta = 0) {
  if (p_vop)
    write_mb_p_intra_header(bs, cbp & 3, cbp >> 2, delta);
  else
    write_mb_intra_header(bs, cbp & 3, cbp >> 2);
  for (int i = 0; i < 6; i++)
    write_intra_block_coeffs(bs, coeffs[i], dc_diff[i], i < 4);
}

/* Writes each MB row into its own writer in parallel, then appends the rows to impl->bs. */
template <class F>
static void write_rows(EncoderImpl *impl, F &&write_row) {
  const int rows = (int)impl->mb_h;
  if (impl->row_bs.size() < (size_t)rows)
    impl->row_bs.resize((size_t)rows);
  parallel_static(impl->nthreads, rows, [&](int a, int b) {
    for (int my = a; my < b; my++) {
      impl->row_bs[my].clear();
      write_row(impl->row_bs[my], my);
    }
  });
  for (int my = 0; my < rows; my++)
    impl->bs.append(impl->row_bs[my]);
}

static void ensure_intra_levels(EncoderImpl *impl, int num_mb) {
  if (impl->intra_levels.size() < (size_t)num_mb * 384) {
    impl->intra_levels.resize((size_t)num_mb * 384);
    impl->intra_dcd.resize((size_t)num_mb * 6);
    impl->intra_cbp.resize((size_t)num_mb);
  }
}

/* Integer levels of a quantized intra MB, AC clamped to the escape-3 range. */
static void round_intra_levels(const float *src, bool dc_only, int coeffs[6][64]) {
  for (int b = 0; b < 6; b++) {
    const float *blk = src + b * 64;
    int *out = coeffs[b];
    /* Quant wrote integer-valued floats, so nearest-even matches lround. */
    for (int k = 0; k < 64; k += 4) {
      const __m128i v = _mm_cvtps_epi32(_mm_loadu_ps(blk + k));
      _mm_storeu_si128((__m128i *)(out + k), v);
    }
    out[0] = (int)std::lround(blk[0]);
    for (int k = 1; k < 64; k++) {
      int v = out[k];
      if (v > 2047) v = 2047;
      if (v < -2048) v = -2048;
      if (dc_only) v = 0;
      out[k] = v;
    }
  }
}

static void reconstruct_intra(float *blocks, int qscale,
                              unsigned char *y, unsigned char *u, unsigned char *v,
                              int yw, int mw, int mx, int my) {
  const int ystride = yw;
  const int uvstride = yw / 2;
  for (int i = 0; i < 6; i++) {
    const int dc_scale = (i < 4) ? mpeg4_y_dc_scale(qscale) : mpeg4_c_dc_scale(qscale);
    if (i < 4) {
      int bx = mx * 16 + (i & 1) * 8;
      int by = my * 16 + (i >> 1) * 8;
      recon_block(&blocks[i * 64], qscale, true, dc_scale, y, ystride, bx, by, 0);
    } else {
      unsigned char *p = (i == 4) ? u : v;
      recon_block(&blocks[i * 64], qscale, true, dc_scale, p, uvstride, mx * 8, my * 8, 0);
    }
  }
  (void)mw;
}

static void emit_vop_header(EncoderImpl *impl) {
  write_vop_header(impl->bs, impl->hdr.coding_type, impl->hdr.modulo, impl->hdr.time_mod,
                   impl->hdr.tbits, impl->qscale, impl->fcode, impl->bcode);
}

/* Tracks the half-pel MV extent of a VOP. f_code f allows [-32<<(f-1), (32<<(f-1))-1];
 * every step below 4 saves a bit per nonzero MVD component. */
struct McodeRange {
  int need = 0;
  void add(int dx, int dy) {
    need = std::max(need, std::max(std::max(dx + 1, -dx), std::max(dy + 1, -dy)));
  }
  int fcode() const {
    int f = 1;
    while (f < 7 && need > (32 << (f - 1)))
      f++;
    return f;
  }
};

static void encode_i_vop(xvidgpu_encoder *enc, EncoderImpl *impl) {
  const unsigned w = impl->width, h = impl->height;
  const int num_mb = (int)(impl->mb_w * impl->mb_h);
  const int num_blocks = num_mb * 6;
  if (impl->all_scratch.size() < (size_t)num_blocks * 64)
    impl->all_scratch.resize((size_t)num_blocks * 64);
  float *all = impl->all_scratch.data();

  parallel_range(impl->nthreads, num_mb, [&](int a, int b) {
    for (int mvi = a; mvi < b; mvi++) {
      const int mx = mvi % (int)impl->mb_w;
      const int my = mvi / (int)impl->mb_w;
      float *base = all + (size_t)mvi * 6 * 64;
      for (int i = 0; i < 4; i++) {
        load_block(&base[i * 64], impl->pic_y, (int)w,
                   mx * 16 + (i & 1) * 8, my * 16 + (i >> 1) * 8);
      }
      load_block(&base[4 * 64], impl->pic_u, (int)(w / 2), mx * 8, my * 8);
      load_block(&base[5 * 64], impl->pic_v, (int)(w / 2), mx * 8, my * 8);
    }
  });

  dct_all(impl, all, num_blocks);
  ensure_intra_levels(impl, num_mb);
  int (*lv)[6][64] = (int (*)[6][64])impl->intra_levels.data();
  parallel_range(impl->nthreads, num_mb, [&](int a, int b) {
    for (int mvi = a; mvi < b; mvi++) {
      for (int i = 0; i < 6; i++) {
        float *blk = &all[((size_t)mvi * 6 + i) * 64];
        scale_mpeg(blk);
        const int dc_scale = i < 4 ? mpeg4_y_dc_scale(impl->qscale)
                                   : mpeg4_c_dc_scale(impl->qscale);
        quantize_intra_h263(blk, impl->qscale, dc_scale);
      }
      round_intra_levels(all + (size_t)mvi * 6 * 64, impl->env_dc_only, lv[mvi]);
    }
  });

  reset_dc(impl);
  for (int mvi = 0; mvi < num_mb; mvi++)
    impl->intra_cbp[mvi] = predict_intra_dc(impl, lv[mvi], mvi % (int)impl->mb_w,
                                            mvi / (int)impl->mb_w, &impl->intra_dcd[mvi * 6]);
  write_rows(impl, [&](BitstreamWriter &rbs, int my) {
    for (int mvi = my * (int)impl->mb_w; mvi < (my + 1) * (int)impl->mb_w; mvi++)
      write_intra_coded(rbs, lv[mvi], &impl->intra_dcd[mvi * 6], impl->intra_cbp[mvi], false);
  });

  parallel_range(impl->nthreads, num_mb, [&](int a, int b) {
    for (int mvi = a; mvi < b; mvi++) {
      const int mx = mvi % (int)impl->mb_w;
      const int my = mvi / (int)impl->mb_w;
      reconstruct_intra(&all[(size_t)mvi * 6 * 64], impl->qscale,
                        impl->rec_y.data(), impl->rec_u.data(), impl->rec_v.data(),
                        (int)w, (int)impl->mb_w, mx, my);
    }
  });
  impl->have_ref = true;
  impl->ref_gen++;
  if (impl->gpu && impl->gpu->supports_me()) {
    impl->gpu_ref_ready = impl->gpu->upload_reference(
        impl->rec_y.data(), impl->env_gpu_rd ? impl->rec_u.data() : nullptr,
        impl->env_gpu_rd ? impl->rec_v.data() : nullptr, (int)impl->width, (int)impl->height,
        (int)impl->width);
  }
}

/* VOP header + I-VOP. The quant came from the previous scene; after a cut the trial size tells
 * the RC what the new scene costs, and a soft I-VOP would blur the whole GOP predicting from it. */
static void encode_i_vop_rc(xvidgpu_encoder *enc, EncoderImpl *impl) {
  ProfScope ps(kProfI);
  const BitstreamWriter::Mark m = impl->bs.mark();
  const size_t start_bits = m.bytes ? (m.bytes - 1) * 8 + m.bit_pos : 0;
  emit_vop_header(impl);
  encode_i_vop(enc, impl);
  int q2 = impl->rc.q_for_intra_probe((unsigned)(impl->bs.bits_written() - start_bits),
                                     impl->qscale);
  if (impl->card_q2)
    q2 = 2;
  else if (impl->plate)
    q2 = std::clamp(q2, 2, 4);
  if (std::abs(q2 - impl->qscale) >= 2) {
    impl->bs.rewind(m);
    impl->qscale = q2;
    emit_vop_header(impl);
    encode_i_vop(enc, impl);
  }
}

static int sample_clip(const unsigned char *src, int stride, int w, int h, int x, int y) {
  if (x < 0) x = 0;
  if (y < 0) y = 0;
  if (x >= w) x = w - 1;
  if (y >= h) y = h - 1;
  return (int)src[y * stride + x];
}

/* FMT_H263 / MPEG-4 16×16 chroma dxy from luma half-pel MV (ffmpeg mpeg_motion). */
static int h263_chroma_dxy(int mx_hp, int my_hp) {
  const int dxy = ((my_hp & 1) << 1) | (mx_hp & 1);
  return dxy | (my_hp & 2) | ((mx_hp & 2) >> 1);
}

static __m128i avg4_epu8(__m128i a, __m128i b, __m128i c, __m128i d) {
  const __m128i z = _mm_setzero_si128();
  const __m128i two = _mm_set1_epi16(2);
  __m128i lo = _mm_add_epi16(_mm_unpacklo_epi8(a, z), _mm_unpacklo_epi8(b, z));
  lo = _mm_add_epi16(lo, _mm_unpacklo_epi8(c, z));
  lo = _mm_add_epi16(lo, _mm_unpacklo_epi8(d, z));
  lo = _mm_srli_epi16(_mm_add_epi16(lo, two), 2);
  __m128i hi = _mm_add_epi16(_mm_unpackhi_epi8(a, z), _mm_unpackhi_epi8(b, z));
  hi = _mm_add_epi16(hi, _mm_unpackhi_epi8(c, z));
  hi = _mm_add_epi16(hi, _mm_unpackhi_epi8(d, z));
  hi = _mm_srli_epi16(_mm_add_epi16(hi, two), 2);
  return _mm_packus_epi16(lo, hi);
}

/* rounding_type=0 → (a+b+1)>>1 ; both-odd → (a+b+c+d+2)>>2 */
static void copy_block_hp(unsigned char *dst, int dst_stride,
                          const unsigned char *src, int src_stride, int sw, int sh,
                          int x0, int y0, int bw, int bh, int hx, int hy) {
  const int x1 = x0 + bw + (hx ? 1 : 0);
  const int y1 = y0 + bh + (hy ? 1 : 0);
  const bool inside = x0 >= 0 && y0 >= 0 && x1 <= sw && y1 <= sh;
  if (inside && !hx && !hy) {
    for (int y = 0; y < bh; y++)
      std::memcpy(dst + y * dst_stride, src + (y0 + y) * src_stride + x0, (size_t)bw);
    return;
  }
  if (inside && (bw == 16 || bw == 8)) {
    for (int y = 0; y < bh; y++) {
      const unsigned char *s0 = src + (y0 + y) * src_stride + x0;
      unsigned char *d = dst + y * dst_stride;
      if (!hx && !hy) {
        if (bw == 16)
          _mm_storeu_si128((__m128i *)d, _mm_loadu_si128((const __m128i *)s0));
        else
          _mm_storel_epi64((__m128i *)d, _mm_loadl_epi64((const __m128i *)s0));
      } else if (hx && !hy) {
        if (bw == 16) {
          _mm_storeu_si128((__m128i *)d,
                           _mm_avg_epu8(_mm_loadu_si128((const __m128i *)s0),
                                        _mm_loadu_si128((const __m128i *)(s0 + 1))));
        } else {
          _mm_storel_epi64((__m128i *)d,
                           _mm_avg_epu8(_mm_loadl_epi64((const __m128i *)s0),
                                        _mm_loadl_epi64((const __m128i *)(s0 + 1))));
        }
      } else if (!hx && hy) {
        const unsigned char *s1 = s0 + src_stride;
        if (bw == 16) {
          _mm_storeu_si128((__m128i *)d,
                           _mm_avg_epu8(_mm_loadu_si128((const __m128i *)s0),
                                        _mm_loadu_si128((const __m128i *)s1)));
        } else {
          _mm_storel_epi64((__m128i *)d,
                           _mm_avg_epu8(_mm_loadl_epi64((const __m128i *)s0),
                                        _mm_loadl_epi64((const __m128i *)s1)));
        }
      } else {
        const unsigned char *s1 = s0 + src_stride;
        if (bw == 16) {
          _mm_storeu_si128((__m128i *)d,
                           avg4_epu8(_mm_loadu_si128((const __m128i *)s0),
                                     _mm_loadu_si128((const __m128i *)(s0 + 1)),
                                     _mm_loadu_si128((const __m128i *)s1),
                                     _mm_loadu_si128((const __m128i *)(s1 + 1))));
        } else {
          _mm_storel_epi64((__m128i *)d,
                           avg4_epu8(_mm_loadl_epi64((const __m128i *)s0),
                                     _mm_loadl_epi64((const __m128i *)(s0 + 1)),
                                     _mm_loadl_epi64((const __m128i *)s1),
                                     _mm_loadl_epi64((const __m128i *)(s1 + 1))));
        }
      }
    }
    return;
  }
  for (int y = 0; y < bh; y++) {
    for (int x = 0; x < bw; x++) {
      const int a = sample_clip(src, src_stride, sw, sh, x0 + x, y0 + y);
      int v = a;
      if (hx && hy) {
        const int b = sample_clip(src, src_stride, sw, sh, x0 + x + 1, y0 + y);
        const int c = sample_clip(src, src_stride, sw, sh, x0 + x, y0 + y + 1);
        const int d = sample_clip(src, src_stride, sw, sh, x0 + x + 1, y0 + y + 1);
        v = (a + b + c + d + 2) >> 2;
      } else if (hx) {
        v = (a + sample_clip(src, src_stride, sw, sh, x0 + x + 1, y0 + y) + 1) >> 1;
      } else if (hy) {
        v = (a + sample_clip(src, src_stride, sw, sh, x0 + x, y0 + y + 1) + 1) >> 1;
      }
      dst[y * dst_stride + x] = (unsigned char)v;
    }
  }
}

/* Last half-pel step on luma + chroma SAD (XviD CHROMA_PVOP/BVOP): a luma-only match drags
 * color on flat areas. sad[] stays luma-only: skip and intra thresholds are tuned on it. */
/* Bits of one MVD component at f_code 2 (typical once fcode adapts). */
static int mvd_bits(int v) {
  if (v == 0)
    return 1;
  const int a = std::abs(v) - 1;
  const int code = std::min((a >> 1) + 1, 32);
  static const unsigned char kLen[33] = {1, 2, 3, 4, 6, 7, 7, 7, 9, 9, 9, 10, 10, 10, 10, 10, 10,
                                         10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11,
                                         12, 12};
  return kLen[code] + 1 + 1;
}

/* Direct-mode delta: always f_code 1, no residual bits. */
static int mvd_bits_f1(int v) {
  static const unsigned char kLen[33] = {1, 2, 3, 4, 6, 7, 7, 7, 9, 9, 9, 10, 10, 10, 10, 10, 10,
                                         10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11,
                                         12, 12};
  return v == 0 ? 1 : kLen[std::min(std::abs(v), 32)] + 1;
}

static int sad_hp16(const unsigned char *cur, int stride, int bx, int by, const unsigned char *ref,
                    int sw, int sh, int x0, int y0, int hx, int hy) {
  const bool inside = x0 >= 0 && y0 >= 0 && x0 + 16 + hx <= sw && y0 + 16 + hy <= sh;
  if (inside) {
    __m128i acc = _mm_setzero_si128();
    for (int y = 0; y < 16; y++) {
      const unsigned char *c = cur + (by + y) * stride + bx;
      const unsigned char *s0 = ref + (y0 + y) * stride + x0;
      __m128i pred;
      if (!hx && !hy)
        pred = _mm_loadu_si128((const __m128i *)s0);
      else if (hx && !hy)
        pred = _mm_avg_epu8(_mm_loadu_si128((const __m128i *)s0),
                            _mm_loadu_si128((const __m128i *)(s0 + 1)));
      else if (!hx && hy)
        pred = _mm_avg_epu8(_mm_loadu_si128((const __m128i *)s0),
                            _mm_loadu_si128((const __m128i *)(s0 + stride)));
      else
        pred = avg4_epu8(_mm_loadu_si128((const __m128i *)s0),
                         _mm_loadu_si128((const __m128i *)(s0 + 1)),
                         _mm_loadu_si128((const __m128i *)(s0 + stride)),
                         _mm_loadu_si128((const __m128i *)(s0 + stride + 1)));
      acc = _mm_add_epi64(acc, _mm_sad_epu8(_mm_loadu_si128((const __m128i *)c), pred));
    }
    return _mm_cvtsi128_si32(acc) + _mm_cvtsi128_si32(_mm_srli_si128(acc, 8));
  }
  alignas(16) unsigned char tmp[256];
  copy_block_hp(tmp, 16, ref, stride, sw, sh, x0, y0, 16, 16, hx, hy);
  return sad16_buf(cur, stride, bx, by, tmp);
}

static int sad_hp8(const unsigned char *cur, int stride, int bx, int by, const unsigned char *ref,
                   int sw, int sh, int x0, int y0, int hx, int hy) {
  const bool inside = x0 >= 0 && y0 >= 0 && x0 + 8 + hx <= sw && y0 + 8 + hy <= sh;
  if (inside) {
    __m128i acc = _mm_setzero_si128();
    for (int y = 0; y < 8; y++) {
      const unsigned char *c = cur + (by + y) * stride + bx;
      const unsigned char *s0 = ref + (y0 + y) * stride + x0;
      __m128i pred;
      if (!hx && !hy)
        pred = _mm_loadl_epi64((const __m128i *)s0);
      else if (hx && !hy)
        pred = _mm_avg_epu8(_mm_loadl_epi64((const __m128i *)s0),
                            _mm_loadl_epi64((const __m128i *)(s0 + 1)));
      else if (!hx && hy)
        pred = _mm_avg_epu8(_mm_loadl_epi64((const __m128i *)s0),
                            _mm_loadl_epi64((const __m128i *)(s0 + stride)));
      else
        pred = avg4_epu8(_mm_loadl_epi64((const __m128i *)s0), _mm_loadl_epi64((const __m128i *)(s0 + 1)),
                         _mm_loadl_epi64((const __m128i *)(s0 + stride)),
                         _mm_loadl_epi64((const __m128i *)(s0 + stride + 1)));
      acc = _mm_add_epi64(acc, _mm_sad_epu8(_mm_loadl_epi64((const __m128i *)c), pred));
    }
    return _mm_cvtsi128_si32(acc);
  }
  alignas(16) unsigned char tmp[64];
  copy_block_hp(tmp, 8, ref, stride, sw, sh, x0, y0, 8, 8, hx, hy);
  return sad8_buf(cur, stride, bx, by, tmp);
}

static void me_refine_chroma(EncoderImpl *impl, const unsigned char *ry, const unsigned char *ru,
                             const unsigned char *rv, int *mv, int *sad,
                             const unsigned char *skip) {
  const int w = (int)impl->width, h = (int)impl->height, cw = w / 2, ch = h / 2;
  const int mb_w = (int)impl->mb_w, num_mb = mb_w * (int)impl->mb_h;
  if (impl->mv_field.size() < (size_t)num_mb * 2)
    impl->mv_field.resize((size_t)num_mb * 2);
  std::memcpy(impl->mv_field.data(), mv, (size_t)num_mb * 2 * sizeof(int));
  const int *field = impl->mv_field.data();
  const int lambda = impl->mv_lambda * impl->qscale;
  parallel_range(impl->nthreads, num_mb, [&](int a, int b) {
    for (int mvi = a; mvi < b; mvi++) {
      /* coloc_skip and a direct match under skip_sad never read the refined vector. */
      if (skip && skip[mvi])
        continue;
      const int mx = mvi % mb_w, my = mvi / mb_w;
      const int bx = mx * 16, by = my * 16;
      const int cx = mv[mvi * 2], cy = mv[mvi * 2 + 1];
      int px = 0, py = 0;
      if (my == 0) {
        if (mx) { px = field[(mvi - 1) * 2]; py = field[(mvi - 1) * 2 + 1]; }
      } else {
        const int l = mx ? mvi - 1 : -1, t = mvi - mb_w, tr = mx + 1 < mb_w ? t + 1 : -1;
        const int lx = l >= 0 ? field[l * 2] : 0, ly = l >= 0 ? field[l * 2 + 1] : 0;
        const int trx = tr >= 0 ? field[tr * 2] : 0, try_ = tr >= 0 ? field[tr * 2 + 1] : 0;
        px = median3(lx, field[t * 2], trx);
        py = median3(ly, field[t * 2 + 1], try_);
      }
      int best = INT_MAX, best_y = sad[mvi], bdx = cx, bdy = cy;
      for (int k = 0; k < 10; k++) {
        const int ndx = k < 9 ? cx + (k % 3) - 1 : 0, ndy = k < 9 ? cy + (k / 3) - 1 : 0;
        if (k == 9 && std::abs(cx) <= 1 && std::abs(cy) <= 1)
          break;
        const int x0 = bx + (ndx >> 1), y0 = by + (ndy >> 1);
        if (x0 < -1 || y0 < -1 || x0 + 16 > w || y0 + 16 > h)
          continue;
        const int mvc = (ndx == 0 && ndy == 0)
                            ? 0
                            : (lambda * (mvd_bits(ndx - px) + mvd_bits(ndy - py))) >> 3;
        const int sy = sad_hp16(impl->pic_y, w, bx, by, ry, w, h, x0, y0, ndx & 1, ndy & 1);
        if (sy + mvc >= best)
          continue;
        const int uv = h263_chroma_dxy(ndx, ndy);
        const int c = sy + mvc +
                      sad_hp8(impl->pic_u, cw, bx / 2, by / 2, ru, cw, ch, x0 >> 1, y0 >> 1, uv & 1,
                              (uv >> 1) & 1) +
                      sad_hp8(impl->pic_v, cw, bx / 2, by / 2, rv, cw, ch, x0 >> 1, y0 >> 1, uv & 1,
                              (uv >> 1) & 1);
        if (c < best) {
          best = c;
          best_y = sy;
          bdx = ndx;
          bdy = ndy;
        }
      }
      mv[mvi * 2] = bdx;
      mv[mvi * 2 + 1] = bdy;
      sad[mvi] = best_y;
    }
  });
}

/* Intra MB in three steps: transform + quant (parallel), DC prediction + VLC (raster order),
 * reconstruction (parallel). blocks holds the quantized levels between the steps. */
static void intra_quant_mb(const EncoderImpl *impl, int mx, int my, float blocks[6 * 64],
                           int levels[6][64]) {
  const int w = (int)impl->width;
  for (int i = 0; i < 4; i++) {
    load_block(&blocks[i * 64], impl->pic_y, w,
               mx * 16 + (i & 1) * 8, my * 16 + (i >> 1) * 8);
  }
  load_block(&blocks[4 * 64], impl->pic_u, w / 2, mx * 8, my * 8);
  load_block(&blocks[5 * 64], impl->pic_v, w / 2, mx * 8, my * 8);
  for (int i = 0; i < 6; i++) {
    dct_8x8_fwd(&blocks[i * 64]);
    scale_mpeg(&blocks[i * 64]);
    const int dc_scale = (i < 4) ? mpeg4_y_dc_scale(impl->qscale)
                                 : mpeg4_c_dc_scale(impl->qscale);
    quantize_intra_h263(&blocks[i * 64], impl->qscale, dc_scale);
  }
  round_intra_levels(blocks, false, levels);
}

static void mc_mb_ref(EncoderImpl *impl,
                      const unsigned char *ry, const unsigned char *ru, const unsigned char *rv,
                      unsigned char *pred_y, unsigned char *pred_u, unsigned char *pred_v,
                      int mx, int my, int dx, int dy) {
  const int w = (int)impl->width, h = (int)impl->height;
  copy_block_hp(pred_y + my * 16 * w + mx * 16, w, ry, w, w, h,
                mx * 16 + (dx >> 1), my * 16 + (dy >> 1), 16, 16, dx & 1, dy & 1);
  const int uvdxy = h263_chroma_dxy(dx, dy);
  const int uvx = (mx * 16 + (dx >> 1)) >> 1;
  const int uvy = (my * 16 + (dy >> 1)) >> 1;
  copy_block_hp(pred_u + my * 8 * (w / 2) + mx * 8, w / 2,
                ru, w / 2, w / 2, h / 2,
                uvx, uvy, 8, 8, uvdxy & 1, (uvdxy >> 1) & 1);
  copy_block_hp(pred_v + my * 8 * (w / 2) + mx * 8, w / 2,
                rv, w / 2, w / 2, h / 2,
                uvx, uvy, 8, 8, uvdxy & 1, (uvdxy >> 1) & 1);
}

static void mc_mb(EncoderImpl *impl, unsigned char *pred_y, unsigned char *pred_u,
                  unsigned char *pred_v, int mx, int my, int dx, int dy) {
  mc_mb_ref(impl, impl->rec_y.data(), impl->rec_u.data(), impl->rec_v.data(),
            pred_y, pred_u, pred_v, mx, my, dx, dy);
}

static void load_inter_residuals(EncoderImpl *impl, float *blocks, int mx, int my,
                                 const unsigned char *pred_y, const unsigned char *pred_u,
                                 const unsigned char *pred_v) {
  const int w = (int)impl->width;
  for (int i = 0; i < 4; i++) {
    load_residual(&blocks[i * 64], impl->pic_y, pred_y, w,
                  mx * 16 + (i & 1) * 8, my * 16 + (i >> 1) * 8);
  }
  load_residual(&blocks[4 * 64], impl->pic_u, pred_u, w / 2, mx * 8, my * 8);
  load_residual(&blocks[5 * 64], impl->pic_v, pred_v, w / 2, mx * 8, my * 8);
}

static int quantize_inter_dcted(EncoderImpl *impl, float *blocks, int coeffs[6][64]) {
  const float lambda = impl->trellis_k * (float)(impl->qscale * impl->qscale);
  for (int i = 0; i < 6; i++) {
    if (lambda > 0.f)
      quantize_inter_trellis(&blocks[i * 64], impl->qscale, lambda);
    else
      quantize_inter_h263(&blocks[i * 64], impl->qscale, impl->inter_deadzone);
  }
  int cbp = 0;
  for (int b = 0; b < 6; b++) {
    for (int k = 0; k < 64; k++)
      coeffs[b][k] = (int)std::lround(blocks[b * 64 + k]);
    if (block_last_any(coeffs[b]) >= 0)
      cbp |= 1 << (5 - b);
  }
  return cbp;
}

template<class Level>
static void recon_inter_mb(EncoderImpl *impl, int q, const Level *coeffs, int mx, int my, int cbp,
                           unsigned char *pred_y, unsigned char *pred_u, unsigned char *pred_v) {
  if (cbp == 0)
    return;
  const int w = (int)impl->width;
  for (int b = 0; b < 6; b++) {
    if (!((cbp >> (5 - b)) & 1))
      continue;
    float tmp[64];
    for (int k = 0; k < 64; k++)
      tmp[k] = (float)coeffs[b * 64 + k];
    if (b < 4) {
      recon_block(tmp, q, false, 0, pred_y, w,
                  mx * 16 + (b & 1) * 8, my * 16 + (b >> 1) * 8, 1);
    } else {
      unsigned char *pp = (b == 4) ? pred_u : pred_v;
      recon_block(tmp, q, false, 0, pp, w / 2, mx * 8, my * 8, 1);
    }
  }
}

static void load_residual_pred(float *b, const unsigned char *cur, int stride, int x, int y,
                               const unsigned char *pred, int pstride) {
  const __m128i z = _mm_setzero_si128();
  for (int i = 0; i < 8; i++) {
    const __m128i vc = _mm_loadl_epi64((const __m128i *)(cur + (y + i) * stride + x));
    const __m128i vr = _mm_loadl_epi64((const __m128i *)(pred + i * pstride));
    const __m128i d = _mm_sub_epi16(_mm_unpacklo_epi8(vc, z), _mm_unpacklo_epi8(vr, z));
    const __m128i sign = _mm_srai_epi16(d, 15);
    _mm_storeu_ps(b + i * 8, _mm_cvtepi32_ps(_mm_unpacklo_epi16(d, sign)));
    _mm_storeu_ps(b + i * 8 + 4, _mm_cvtepi32_ps(_mm_unpackhi_epi16(d, sign)));
  }
}

static void eval_inter_cand(const EncoderImpl *impl, int mx, int my, int dx, int dy,
                            int coeffs[6][64], RdCand *c) {
  const int w = (int)impl->width, h = (int)impl->height, cw = w / 2, ch = h / 2;
  const int q = impl->qscale, qmul = 2 * q, qadd = (q - 1) | 1;
  const float lambda = impl->trellis_k * (float)(q * q);
  alignas(16) unsigned char py[256], pu[64], pv[64];
  const int x0 = mx * 16 + (dx >> 1), y0 = my * 16 + (dy >> 1);
  copy_block_hp(py, 16, impl->rec_y.data(), w, w, h, x0, y0, 16, 16, dx & 1, dy & 1);
  const int uv = h263_chroma_dxy(dx, dy);
  copy_block_hp(pu, 8, impl->rec_u.data(), cw, cw, ch, x0 >> 1, y0 >> 1, 8, 8, uv & 1, (uv >> 1) & 1);
  copy_block_hp(pv, 8, impl->rec_v.data(), cw, cw, ch, x0 >> 1, y0 >> 1, 8, 8, uv & 1, (uv >> 1) & 1);
  c->dx = dx;
  c->dy = dy;
  c->cbp = 0;
  c->bits = 0;
  c->d = 0.f;
  for (int b = 0; b < 6; b++) {
    float blk[64], orig[64];
    if (b < 4)
      load_residual_pred(blk, impl->pic_y, w, mx * 16 + (b & 1) * 8, my * 16 + (b >> 1) * 8,
                         py + (b >> 1) * 128 + (b & 1) * 8, 16);
    else
      load_residual_pred(blk, b == 4 ? impl->pic_u : impl->pic_v, cw, mx * 8, my * 8,
                         b == 4 ? pu : pv, 8);
    dct_8x8_fwd(blk);
    std::memcpy(orig, blk, sizeof(orig));
    if (lambda > 0.f)
      quantize_inter_trellis(blk, q, lambda);
    else
      quantize_inter_h263(blk, q, impl->inter_deadzone);
    for (int k = 0; k < 64; k++) {
      const int l = (int)std::lround(blk[k]);
      coeffs[b][k] = l;
      const float rec = l == 0 ? 0.f : (float)(l > 0 ? l * qmul + qadd : l * qmul - qadd);
      const float e = orig[k] - rec;
      c->d += e * e;
    }
    const int bits = inter_block_bits(coeffs[b]);
    if (bits) {
      c->cbp |= 1 << (5 - b);
      c->bits += bits;
    }
  }
}

/* Intra MB estimate; DC prediction is approximated (neighbours in a P-VOP are mostly inter,
 * whose DC predictor is the 1024 reset value). */
static void eval_intra_cand(const EncoderImpl *impl, int mx, int my, RdCand *c, float *iblk,
                            int levels[6][64]) {
  const int w = (int)impl->width, cw = w / 2;
  const int q = impl->qscale, qmul = 2 * q, qadd = (q - 1) | 1;
  c->dx = c->dy = 0;
  c->cbp = 0;
  c->bits = 0;
  c->d = 0.f;
  int luma_dc = -1;
  for (int b = 0; b < 6; b++) {
    float *blk = iblk + b * 64, orig[64];
    if (b < 4)
      load_block(blk, impl->pic_y, w, mx * 16 + (b & 1) * 8, my * 16 + (b >> 1) * 8);
    else
      load_block(blk, b == 4 ? impl->pic_u : impl->pic_v, cw, mx * 8, my * 8);
    dct_8x8_fwd(blk);
    std::memcpy(orig, blk, sizeof(orig));
    const int dcs = b < 4 ? mpeg4_y_dc_scale(q) : mpeg4_c_dc_scale(q);
    quantize_intra_h263(blk, q, dcs);
    int coeffs[64];
    for (int k = 0; k < 64; k++) {
      const int l = (int)std::lround(blk[k]);
      coeffs[k] = l;
      int lv_v = l;
      if (k > 0) {
        if (lv_v > 2047) lv_v = 2047;
        if (lv_v < -2048) lv_v = -2048;
      }
      levels[b][k] = lv_v;
      const float rec = k == 0 ? (float)(l * dcs)
                        : l == 0 ? 0.f
                                 : (float)(l > 0 ? l * qmul + qadd : l * qmul - qadd);
      const float e = orig[k] - rec;
      c->d += e * e;
    }
    const int pred = (b > 0 && b < 4) ? luma_dc : (1024 + dcs / 2) / dcs;
    if (b == 0) luma_dc = coeffs[0];
    c->bits += dc_diff_bits(coeffs[0] - pred, b < 4);
    const int ac = intra_block_ac_bits(coeffs);
    if (ac) {
      c->cbp |= 1 << (5 - b);
      c->bits += ac;
    }
  }
}

/* Forward ME of the group's B-VOPs runs against the GPU reference (the past anchor) before the
 * new anchor's recon replaces it, so the GPU computes it while the CPU codes the anchor. */
static void start_b_forward(EncoderImpl *impl) {
  if (impl->b_fwd_tried || impl->b_group_n == 0)
    return;
  impl->b_fwd_tried = true;
  if (impl->env_cpu_me || !impl->gpu || !impl->gpu_ref_ready)
    return;
  const int w = (int)impl->width, h = (int)impl->height;
  const int skip_sad = std::min(16 * impl->rc.q_for_b(), 240);
  for (int i = 0; i < impl->b_group_n; i++) {
    if (impl->gpu->start_b_me(i, 0, impl->b_group[i]->y(), w, h, w, 48, skip_sad,
                              impl->b_group[i]->u(), impl->b_group[i]->v(),
                              impl->b_group[i]->device.get()))
      impl->b_gpu_fwd |= 1u << i;
  }
}

/* After the anchor's recon upload: backward ME of one B-VOP slot so B[0] does not
 * sit behind B[1]'s backward ME, and B[1] overlaps B[0]'s VLC. */
static void start_b_backward_one(EncoderImpl *impl, int i) {
  if (i < 0 || i >= impl->b_group_n || !impl->b_gpu_fwd || !impl->gpu_ref_ready)
    return;
  if (((impl->b_gpu_both >> i) & 1) || !((impl->b_gpu_fwd >> i) & 1))
    return;
  const int w = (int)impl->width, h = (int)impl->height;
  const int skip_sad = std::min(16 * impl->rc.q_for_b(), 240);
  if (impl->gpu->start_b_me(i, 1, nullptr, w, h, w, 48, skip_sad))
    impl->b_gpu_both |= 1u << i;
}

// CPU reconstruction fallback for an already selected INTER4V MB.
static void mc_four(EncoderImpl *impl, int mx, int my, const int *v) {
  const int w = (int)impl->width, h = (int)impl->height;
  int sx = 0, sy = 0;
  for (int k = 0; k < 4; ++k) {
    const int x = mx * 16 + 8 * (k & 1), y = my * 16 + 8 * (k >> 1);
    const int dx = v[k * 2], dy = v[k * 2 + 1];
    copy_block_hp(impl->pred_y.data() + y * w + x, w, impl->rec_y.data(), w, w, h,
                  x + (dx >> 1), y + (dy >> 1), 8, 8, dx & 1, dy & 1);
    sx += dx;
    sy += dy;
  }
  auto chroma = [](int a) {
    const int r = a & 15;
    return (a >> 3) + ((r >= 3 && r <= 7) || r >= 14);
  };
  const int u = chroma(sx), t = chroma(sy), cw = w / 2;
  for (int p = 0; p < 2; ++p) {
    unsigned char *dst = p ? impl->pred_v.data() : impl->pred_u.data();
    const unsigned char *src = p ? impl->rec_v.data() : impl->rec_u.data();
    copy_block_hp(dst + my * 8 * cw + mx * 8, cw, src, cw, cw, h / 2,
                  mx * 8 + (u >> 1), my * 8 + (t >> 1), 8, 8, u & 1, t & 1);
  }
}

static void encode_p_vop(xvidgpu_encoder *enc, EncoderImpl *impl) {
  // A B direct prediction needs all colocated vectors. Keep such anchors
  // in 16x16 mode until the B path can consume a full 8x8 field.
  if (impl->gpu)
    impl->gpu->split4 = impl->gpu->motion_quality && !impl->b_group_n &&
                        std::getenv("XVIDGPU_NO_4MV") == nullptr;
  BitstreamWriter &bs = impl->bs;
  const int w = (int)impl->width, h = (int)impl->height;
  const int num_mb = (int)(impl->mb_w * impl->mb_h);
  if (impl->mv_scratch.size() < (size_t)num_mb * 2)
    impl->mv_scratch.resize((size_t)num_mb * 2);
  if (impl->sad_scratch.size() < (size_t)num_mb)
    impl->sad_scratch.resize((size_t)num_mb);
  int *mv = impl->mv_scratch.data();
  int *sad = impl->sad_scratch.data();
  std::fill(mv, mv + num_mb * 2, 0);
  impl->gpu_lev = nullptr;
  ProfScope ps(kProfPMe);
  bool gpu_me = false;
  bool queued_rd = false;
  unsigned pre_pic_sum = 2166136261u;
  if (impl->use_preload && impl->pre_armed) {
    for (int i = 0; i < w * h; i++)
      pre_pic_sum = (pre_pic_sum ^ impl->pic_y[i]) * 16777619u;
    if (pre_pic_sum != impl->pre_sum || impl->ref_gen != impl->pre_gen)
      impl->use_preload = false;
  }
  if (impl->pre_armed && !impl->use_preload)
    impl->drop_preload();
  if (impl->use_preload && impl->pre_armed && impl->gpu &&
      impl->gpu->finish_preload_p_me(mv, sad)) {
    if (std::getenv("XVIDGPU_PRELOAD_CHECK")) {
      std::vector<int> pmv(mv, mv + num_mb * 2), psad(sad, sad + num_mb);
      gpu_me = false;
      impl->pre_armed = false;
      impl->pre_y = nullptr;
      impl->use_preload = false;
      impl->me_check_mv = std::move(pmv);
      impl->me_check_sad = std::move(psad);
      impl->me_check = true;
    } else {
    gpu_me = true;
    impl->chroma_gpu = impl->pre_did_chroma;
      impl->pre_armed = false;
      impl->pre_y = nullptr;
      impl->use_preload = false;
      impl->me_launched = false;
    }
  } else if (impl->pre_armed) {
    impl->drop_preload();
  }
  if (gpu_me) {
    /* ME already overlapped the previous frame's VLC. */
  } else if (impl->me_launched && impl->gpu) {
    // ME already recorded its completion event. RD reads the device vectors
    // in the same stream and can start while the host consumes ME results.
    if (impl->chroma_gpu && impl->env_gpu_rd && impl->rd_k > 0.f &&
        !impl->env_p_skip && !impl->env_mv0 && impl->inter_deadzone == 0.f)
      queued_rd = impl->gpu->start_rd_inter(nullptr, nullptr, num_mb, 3, impl->qscale);
    gpu_me = impl->gpu->finish_estimate_motion(mv, sad);
    impl->me_launched = false;
    if (!gpu_me)
      impl->chroma_gpu = false;
  } else if (!impl->env_cpu_me && impl->gpu && impl->gpu->supports_me()) {
    if (!impl->gpu_ref_ready)
      impl->gpu_ref_ready = impl->gpu->upload_reference(
          impl->rec_y.data(), impl->env_gpu_rd ? impl->rec_u.data() : nullptr,
          impl->env_gpu_rd ? impl->rec_v.data() : nullptr, w, h, w);
    const int ch_lambda = impl->env_gpu_rd && !impl->env_mv0 ? impl->mv_lambda * impl->qscale : -1;
    gpu_me = impl->gpu->start_estimate_motion(
                 impl->pic_y, nullptr, w, h, w, 48, std::min(16 * impl->qscale, 240),
                 impl->env_gpu_rd ? impl->pic_u : nullptr,
                 impl->env_gpu_rd ? impl->pic_v : nullptr, ch_lambda) &&
             impl->gpu->finish_estimate_motion(mv, sad);
    impl->chroma_gpu = gpu_me && ch_lambda >= 0;
  }
  if (!gpu_me) {
    me_cpu(impl->pic_y, impl->rec_y.data(), w, h, w, mv, sad, 48, impl->qscale, impl->nthreads);
    me_neighbor_rescue(impl->pic_y, impl->rec_y.data(), w, h, w, mv, sad, 48);
  }
  if (impl->env_mv0) {
    std::fill(mv, mv + num_mb * 2, 0);
    for (int i = 0; i < num_mb; i++)
      sad[i] = sad16(impl->pic_y, impl->rec_y.data(), w,
                     (i % (int)impl->mb_w) * 16, (i / (int)impl->mb_w) * 16,
                     (i % (int)impl->mb_w) * 16, (i / (int)impl->mb_w) * 16);
  } else if (!gpu_me) {
    /* GPU ME already returns half-pel MVs. CPU path is still integer-pel here. */
    me_hpel_refine(impl->pic_y, impl->rec_y.data(), w, h, w, mv, sad, impl->qscale,
                   impl->nthreads);
  }
  if (impl->me_check) {
    int diff = 0;
    for (int i = 0; i < num_mb * 2; i++)
      if (mv[i] != impl->me_check_mv[i])
        diff++;
    unsigned sum = 0;
    for (int i = 0; i < w * h; i += 64)
      sum += impl->pic_y[i];
    std::fprintf(stderr, "preload mv mismatch %d  sum pre %u pic %u\n", diff, impl->pre_sum, sum);
    impl->me_check = false;
  }
  ps.lap(kProfPChroma);
  if (!impl->env_mv0 && !impl->chroma_gpu)
    me_refine_chroma(impl, impl->rec_y.data(), impl->rec_u.data(), impl->rec_v.data(), mv, sad,
                     nullptr);
  impl->chroma_gpu = false;
  ps.lap(kProfPRd);

  if (impl->p_row_mx.size() != (size_t)impl->mb_w) {
    impl->p_row_mx.assign((size_t)impl->mb_w, 0);
    impl->p_row_my.assign((size_t)impl->mb_w, 0);
    impl->p_prev_mx.assign((size_t)impl->mb_w, 0);
    impl->p_prev_my.assign((size_t)impl->mb_w, 0);
  } else {
    std::fill(impl->p_row_mx.begin(), impl->p_row_mx.end(), 0);
    std::fill(impl->p_row_my.begin(), impl->p_row_my.end(), 0);
    std::fill(impl->p_prev_mx.begin(), impl->p_prev_mx.end(), 0);
    std::fill(impl->p_prev_my.begin(), impl->p_prev_my.end(), 0);
  }
  std::vector<int> &row_mx = impl->p_row_mx, &row_my = impl->p_row_my;
  std::vector<int> &prev_row_mx = impl->p_prev_mx, &prev_row_my = impl->p_prev_my;

  if (impl->pred_y.size() != (size_t)w * h)
    impl->pred_y.resize((size_t)w * h);
  if (impl->pred_u.size() != (size_t)(w / 2) * (h / 2))
    impl->pred_u.resize((size_t)(w / 2) * (h / 2));
  if (impl->pred_v.size() != impl->pred_u.size())
    impl->pred_v.resize(impl->pred_u.size());
  unsigned char *pred_y = impl->pred_y.data();
  unsigned char *pred_u = impl->pred_u.data();
  unsigned char *pred_v = impl->pred_v.data();

  reset_dc(impl);
  const bool force_skip = impl->env_p_skip;
  const bool no_intra_p = impl->env_no_intra_p;
  /* High q used to make skip/no-intra almost certain (48*31=1488). Cap both. */
  const int skip_sad = std::min(16 * impl->qscale, 224);
  const int intra_margin = impl->plate ? 64 : std::max(256, 16 * impl->qscale);
  impl->stat_skip = impl->stat_intra = impl->stat_inter = 0;
  impl->stat_sad = impl->stat_absmv = 0;

  enum { MB_SKIP = 0, MB_INTRA = 1, MB_INTER = 2 };
  if (impl->mb_kind.size() < (size_t)num_mb) {
    impl->mb_kind.resize((size_t)num_mb);
    impl->mb_dx.resize((size_t)num_mb);
    impl->mb_dy.resize((size_t)num_mb);
    impl->mb_px.resize((size_t)num_mb);
    impl->mb_py.resize((size_t)num_mb);
    impl->inter_of.resize((size_t)num_mb);
  }
  std::vector<unsigned char> &kind = impl->mb_kind;
  auto &mb_q = impl->mb_q;
  auto &delta = impl->mb_dquant;
  mb_q.assign(num_mb, (unsigned char)impl->qscale);
  delta.resize(num_mb);
  std::vector<int> &mb_dx = impl->mb_dx, &mb_dy = impl->mb_dy;
  std::vector<int> &mb_px = impl->mb_px, &mb_py = impl->mb_py;
  std::vector<int> &inter_of = impl->inter_of;
  int n_inter = 0;
  if (impl->all_scratch.size() < (size_t)num_mb * 6 * 64)
    impl->all_scratch.resize((size_t)num_mb * 6 * 64);
  if (impl->mean_sad.size() < (size_t)num_mb)
    impl->mean_sad.resize((size_t)num_mb);
  float *all = impl->all_scratch.data();

  const bool rd = impl->rd_k > 0.f && !force_skip && !impl->env_mv0;
  bool gpu_rd = false;
  bool recon_gpu = false;
  bool defer_mc = false;
  if (impl->intra_blocks.size() < (size_t)num_mb * 384)
    impl->intra_blocks.resize((size_t)num_mb * 384);
  float *iblk = impl->intra_blocks.data();
  ensure_intra_levels(impl, num_mb);
  int (*lv)[6][64] = (int (*)[6][64])impl->intra_levels.data();
  const int mean_from = rd ? 256 : intra_margin;
  if (!rd && !no_intra_p && !force_skip) {
    parallel_static(impl->nthreads, num_mb, [&](int a, int b) {
      for (int mvi = a; mvi < b; mvi++) {
        if (sad[mvi] > mean_from) {
          const int mx = mvi % (int)impl->mb_w;
          const int my = mvi / (int)impl->mb_w;
          impl->mean_sad[mvi] = sad16_mean(impl->pic_y, w, mx * 16, my * 16);
        } else {
          impl->mean_sad[mvi] = 0;
        }
      }
    });
  }

  const int *vectors4 = nullptr;
  auto &mvd4 = impl->mvd4;
  auto is_four = [&](int i) { return vectors4 && impl->p_which[i] == 2; };
  auto component = [&](int i, int block, int axis) {
    if (i < 0 || kind[i] != MB_INTER) return 0;
    if (is_four(i)) return vectors4[i * 8 + block * 2 + axis];
    return axis ? mb_dy[i] : mb_dx[i];
  };
  auto predict_mb = [&](int i) {
    const int mx = i % (int)impl->mb_w, my = i / (int)impl->mb_w;
    if (is_four(i))
      mc_four(impl, mx, my, vectors4 + i * 8);
    else if (kind[i] != MB_INTRA)
      mc_mb(impl, pred_y, pred_u, pred_v, mx, my, mb_dx[i], mb_dy[i]);
  };

  if (rd) {
    /* Inter (ME vector, zero, ME-field median) and intra are scored in parallel.
     * CUDA wavefront and host raster passes use the same selected-MV predictor. */
    constexpr int kCand = 4, kIntra = 3;
    const int mb_w = (int)impl->mb_w;
    if (impl->rd_cands.size() < (size_t)num_mb * kCand)
      impl->rd_cands.resize((size_t)num_mb * kCand);
    if (impl->rd_coeffs.size() < (size_t)num_mb * 3 * 384)
      impl->rd_coeffs.resize((size_t)num_mb * 3 * 384);
    if (impl->inter_cbp.size() < (size_t)num_mb)
      impl->inter_cbp.resize((size_t)num_mb);
    if (impl->inter_coeffs.size() < (size_t)num_mb * 384)
      impl->inter_coeffs.resize((size_t)num_mb * 384);
    RdCand *cands = impl->rd_cands.data();
    int *rcoef = impl->rd_coeffs.data();
    const int gate = 16 * impl->qscale;
    const size_t n3 = (size_t)num_mb * 3;
    if (impl->p_gdx.size() < n3) {
      impl->p_gdx.resize(n3);
      impl->p_gdy.resize(n3);
      impl->p_gd.resize(n3);
      impl->p_gbits.resize(n3);
      impl->p_gcbp.resize(n3);
    }
    int *gdx = impl->p_gdx.data();
    int *gdy = impl->p_gdy.data();
    float *gd = impl->p_gd.data();
    int *gbits = impl->p_gbits.data();
    int *gcbp = impl->p_gcbp.data();
    const auto rd_t0 = std::chrono::steady_clock::now();
    const bool started_rd =
        impl->env_gpu_rd && gpu_me && impl->inter_deadzone == 0.f && impl->gpu &&
        (queued_rd || impl->gpu->start_rd_inter(nullptr, nullptr, num_mb, 3, impl->qscale));
    const float lm = impl->rd_k * (float)(impl->qscale * impl->qscale);
    const PChoice *choices = nullptr;
    if (started_rd) {
      float *intra = impl->gpu->p_intra_costs();
      parallel_range(impl->nthreads, num_mb, [&](int a, int b) {
        for (int mvi = a; mvi < b; mvi++) {
          RdCand *c = cands + (size_t)mvi * kCand;
          c[kIntra].bits = -1;
          const int s = sad[mvi];
          const int mx = mvi % mb_w, my = mvi / mb_w;
          const bool text = impl->plate && letter_block(impl->pic_y, w, mx * 16, my * 16);
          if (!no_intra_p && s > (impl->plate ? 64 : 256)) {
            const int mean = sad16_mean(impl->pic_y, w, mx * 16, my * 16);
            impl->mean_sad[mvi] = mean;
            if (text || s * 4 > mean * 3)
              eval_intra_cand(impl, mx, my, &c[kIntra], iblk + (size_t)mvi * 384, lv[mvi]);
          } else {
            impl->mean_sad[mvi] = 0;
          }
          if (intra) {
            const RdCand &ic = c[kIntra];
            intra[mvi] = ic.bits < 0 ? 1e30f
                                     : ic.d + lm * (float)(p_intra_header_bits(ic.cbp) + ic.bits);
          }
        }
      });
      if (intra)
        choices = impl->gpu->select_p(num_mb, lm);
      gpu_rd = choices || impl->gpu->finish_rd_inter(num_mb, 3, gd, gbits, gcbp);
      if (gpu_rd && !choices) {
        vectors4 = impl->gpu->vectors4;
        if (vectors4)
          mvd4.resize((size_t)num_mb * 8);
        // Only valid scores are consumed. Candidate 1 is always the zero vector.
        for (int mvi = 0; mvi < num_mb; ++mvi) {
          const int mx = mvi % mb_w, my = mvi / mb_w;
          const int dx = mv[mvi * 2], dy = mv[mvi * 2 + 1];
          gdx[(size_t)mvi * 3] = dx;
          gdy[(size_t)mvi * 3] = dy;
          if (dx || dy) {
            gdx[(size_t)mvi * 3 + 1] = 0;
            gdy[(size_t)mvi * 3 + 1] = 0;
          }
          int pfx = 0, pfy = 0;
          if (my == 0) {
            if (mx) { pfx = mv[(mvi - 1) * 2]; pfy = mv[(mvi - 1) * 2 + 1]; }
          } else {
            const int l = mx ? mvi - 1 : -1, t = mvi - mb_w, tr = mx + 1 < mb_w ? t + 1 : -1;
            pfx = median3(l >= 0 ? mv[l * 2] : 0, mv[t * 2], tr >= 0 ? mv[tr * 2] : 0);
            pfy = median3(l >= 0 ? mv[l * 2 + 1] : 0, mv[t * 2 + 1], tr >= 0 ? mv[tr * 2 + 1] : 0);
          }
          if ((pfx != dx || pfy != dy) && (pfx || pfy)) {
            gdx[(size_t)mvi * 3 + 2] = pfx;
            gdy[(size_t)mvi * 3 + 2] = pfy;
          }
        }
      }
    }
    const auto rd_t1 = std::chrono::steady_clock::now();
    if (g_prof_on)
      g_rd_gpu += std::chrono::duration<double>(rd_t1 - rd_t0).count();
    if (gpu_rd) {
      if (g_prof_on)
        g_rd_score += std::chrono::duration<double>(std::chrono::steady_clock::now() - rd_t1).count();
    } else {
      // Only the CPU RD loop uses a sentinel for missing candidates.
      std::fill(gdx, gdx + n3, 32767);
      parallel_range(impl->nthreads, num_mb, [&](int a, int b) {
        alignas(16) unsigned char tmp[256];
        for (int mvi = a; mvi < b; mvi++) {
          const int mx = mvi % mb_w, my = mvi / mb_w;
          RdCand *c = cands + (size_t)mvi * kCand;
          for (int k = 0; k < kCand; k++)
            c[k].bits = -1;
          const int dx = mv[mvi * 2], dy = mv[mvi * 2 + 1], s = sad[mvi];
          gdx[(size_t)mvi * 3] = dx;
          gdy[(size_t)mvi * 3] = dy;
          if (dx || dy) {
            const int s0 = sad16(impl->pic_y, impl->rec_y.data(), w, mx * 16, my * 16, mx * 16, my * 16);
            if (s0 < s + gate) {
              gdx[(size_t)mvi * 3 + 1] = 0;
              gdy[(size_t)mvi * 3 + 1] = 0;
            }
          }
          int pfx = 0, pfy = 0;
          if (my == 0) {
            if (mx) { pfx = mv[(mvi - 1) * 2]; pfy = mv[(mvi - 1) * 2 + 1]; }
          } else {
            const int l = mx ? mvi - 1 : -1, t = mvi - mb_w, tr = mx + 1 < mb_w ? t + 1 : -1;
            pfx = median3(l >= 0 ? mv[l * 2] : 0, mv[t * 2], tr >= 0 ? mv[tr * 2] : 0);
            pfy = median3(l >= 0 ? mv[l * 2 + 1] : 0, mv[t * 2 + 1], tr >= 0 ? mv[tr * 2 + 1] : 0);
          }
          if ((pfx != dx || pfy != dy) && (pfx || pfy)) {
            copy_block_hp(tmp, 16, impl->rec_y.data(), w, w, h, mx * 16 + (pfx >> 1),
                          my * 16 + (pfy >> 1), 16, 16, pfx & 1, pfy & 1);
            if (sad16_buf(impl->pic_y, w, mx * 16, my * 16, tmp) < s + gate) {
              gdx[(size_t)mvi * 3 + 2] = pfx;
              gdy[(size_t)mvi * 3 + 2] = pfy;
            }
          }
          const bool text = impl->plate && letter_block(impl->pic_y, w, mx * 16, my * 16);
          if (!no_intra_p && s > (impl->plate ? 64 : 256) &&
              (text || s * 4 > impl->mean_sad[mvi] * 3))
            c[kIntra].bits = -2;
          auto coef = [&](int k) { return (int (*)[64])(rcoef + ((size_t)mvi * 3 + k) * 384); };
          for (int k = 0; k < 3; k++) {
            if (gdx[(size_t)mvi * 3 + k] == 32767)
              continue;
            eval_inter_cand(impl, mx, my, gdx[(size_t)mvi * 3 + k], gdy[(size_t)mvi * 3 + k],
                            coef(k), &c[k]);
          }
          if (c[kIntra].bits == -2)
            eval_intra_cand(impl, mx, my, &c[kIntra], iblk + (size_t)mvi * 384, lv[mvi]);
        }
      });
    }
    ps.lap(kProfPSel);

    const bool pack_recon = gpu_rd && !impl->env_cpu_recon && impl->gpu_ref_ready && impl->gpu;
    int n_intra = 0;
    int *which = nullptr;
    unsigned char *kind_b = nullptr;
    int *mv_b = nullptr, *cbp_b = nullptr, *intra_at = nullptr;
    short *coef = nullptr;
    if (gpu_rd && !choices) {
      if (impl->p_which.size() < (size_t)num_mb)
        impl->p_which.resize((size_t)num_mb);
      std::fill(impl->p_which.begin(), impl->p_which.begin() + num_mb, -1);
      which = impl->p_which.data();
    }
    if (pack_recon) {
      if (!choices) {
        if (impl->recon_kind.size() < (size_t)num_mb)
          impl->recon_kind.resize((size_t)num_mb);
        if (impl->recon_mv.size() < (size_t)num_mb * 2)
          impl->recon_mv.resize((size_t)num_mb * 2);
        if (impl->recon_cbp.size() < (size_t)num_mb)
          impl->recon_cbp.resize((size_t)num_mb);
        kind_b = impl->recon_kind.data();
        mv_b = impl->recon_mv.data();
        cbp_b = impl->recon_cbp.data();
      }
      if (impl->recon_intra.size() < (size_t)num_mb)
        impl->recon_intra.resize((size_t)num_mb);
      if (impl->recon_coef.size() < (size_t)num_mb * 384)
        impl->recon_coef.resize((size_t)num_mb * 384);
      intra_at = impl->recon_intra.data();
      coef = impl->recon_coef.data();
    }
    auto store = [&](int mvi, int best, const RdCand &cb, int px, int py) {
      impl->stat_sad += sad[mvi];
      mb_px[mvi] = px;
      mb_py[mvi] = py;
      mb_dx[mvi] = best == kIntra ? 0 : cb.dx;
      mb_dy[mvi] = best == kIntra ? 0 : cb.dy;
      inter_of[mvi] = -1;
      if (best == kIntra) {
        kind[mvi] = MB_INTRA;
        if (kind_b) {
          kind_b[mvi] = MB_INTRA;
          mv_b[mvi * 2] = mv_b[mvi * 2 + 1] = 0;
          cbp_b[mvi] = 63;
        }
        if (pack_recon) {
          intra_at[n_intra] = mvi;
          const int *src = &lv[mvi][0][0];
          short *dst = coef + (size_t)n_intra * 384;
          for (int i = 0; i < 384; i++)
            dst[i] = (short)src[i];
          n_intra++;
        }
      } else if (cb.cbp == 0 && cb.dx == 0 && cb.dy == 0 && !(vectors4 && best == 2)) {
        kind[mvi] = MB_SKIP;
        if (kind_b) {
          kind_b[mvi] = MB_SKIP;
          mv_b[mvi * 2] = mv_b[mvi * 2 + 1] = 0;
          cbp_b[mvi] = 0;
        }
      } else {
        kind[mvi] = MB_INTER;
        inter_of[mvi] = n_inter;
        impl->inter_cbp[n_inter] = cb.cbp;
        if (which)
          which[mvi] = best;
        if (!gpu_rd) {
          std::memcpy(impl->inter_coeffs.data() + (size_t)n_inter * 384,
                      rcoef + ((size_t)mvi * 3 + best) * 384, 384 * sizeof(int));
        }
        if (kind_b) {
          kind_b[mvi] = MB_INTER;
          mv_b[mvi * 2] = cb.dx;
          mv_b[mvi * 2 + 1] = cb.dy;
          cbp_b[mvi] = cb.cbp | (mb_q[mvi] << 6);
        }
        n_inter++;
      }
    };
    if (choices) {
      for (int i = 0; i < num_mb; ++i) {
        const PChoice &p = choices[i];
        if (p.cbp >> 6)
          mb_q[i] = (unsigned char)(p.cbp >> 6);
        store(i, p.best, {p.dx, p.dy, p.cbp & 63, 0, 0.f}, p.px, p.py);
      }
    } else {
      int coded_q = impl->qscale;
      for (int my = 0; my < (int)impl->mb_h; my++) {
        for (int mx = 0; mx < mb_w; mx++) {
          const int mvi = my * mb_w + mx;
          int px = mx ? row_mx[mx - 1] : 0, py = mx ? row_my[mx - 1] : 0;
          if (my) {
            const int tr = mx + 1 < mb_w;
            px = median3(px, prev_row_mx[mx], tr ? prev_row_mx[mx + 1] : 0);
            py = median3(py, prev_row_my[mx], tr ? prev_row_my[mx + 1] : 0);
          }
          const int left = mx ? mvi - 1 : -1;
          const int top = my ? mvi - mb_w : -1;
          const int tr = my && mx + 1 < mb_w ? top + 1 : -1;
          if (vectors4 && my) {
            px = median3(component(left, 1, 0), component(top, 2, 0), component(tr, 2, 0));
            py = median3(component(left, 1, 1), component(top, 2, 1), component(tr, 2, 1));
          }
          RdCand local[4];
          int best = 0;
          float bj = 1e30f;
          for (int k = 0; k < kCand; k++) {
            RdCand &ck = local[k];
            if (gpu_rd && k < 3) {
              ck.bits = gbits[(size_t)mvi * 3 + k];
              if (ck.bits >= 0) {
                ck.dx = gdx[(size_t)mvi * 3 + k];
                ck.dy = gdy[(size_t)mvi * 3 + k];
                ck.d = gd[(size_t)mvi * 3 + k];
                ck.cbp = gcbp[(size_t)mvi * 3 + k] & 63;
              }
            } else {
              ck = cands[(size_t)mvi * kCand + k];
            }
            if (ck.bits < 0)
              continue;
            int r;
            if (vectors4 && k == 2) {
              // INTER4V carries no DQUANT. A quantizer transition always
              // needs a regular mode, even across skipped MBs or rows.
              const int mq = gcbp[(size_t)mvi * 3 + k] >> 6;
              if ((mq ? mq : impl->qscale) != coded_q)
                continue;
              const int *v = vectors4 + mvi * 8;
              int *d = mvd4.data() + mvi * 8;
              ck.dx = v[0];
              ck.dy = v[1];
              for (int a = 0; a < 2; ++a) {
                d[a] = v[a] - (a ? py : px);
                d[2+a] = v[2+a] - median3(v[a], component(top, 3, a), component(tr, 2, a));
                d[4+a] = v[4+a] - median3(component(left, 3, a), v[a], v[2+a]);
                d[6+a] = v[6+a] - median3(v[4+a], v[2+a], v[a]);
              }
              const int extra[] = {2, 3, 3, 2};
              r = p_inter_header_bits(ck.cbp) + extra[ck.cbp & 3] + ck.bits;
              for (int a = 0; a < 8; ++a) r += mvd_bits(d[a]);
            } else if (k == kIntra)
              r = p_intra_header_bits(ck.cbp) + ck.bits;
            else if (ck.cbp == 0 && ck.dx == 0 && ck.dy == 0)
              r = 1;
            else
              r = p_inter_header_bits(ck.cbp) + mvd_bits(ck.dx - px) +
                  mvd_bits(ck.dy - py) + ck.bits;
            const float j = ck.d + lm * (float)r;
            if (j < bj) {
              bj = j;
              best = k;
            }
          }
          if (gpu_rd && best != kIntra) {
            const int q = gcbp[(size_t)mvi * 3 + best] >> 6;
            if (q) mb_q[mvi] = (unsigned char)q;
          }
          store(mvi, best, local[best], px, py);
          if (kind[mvi] != MB_SKIP)
            coded_q = mb_q[mvi];
          row_mx[mx] = mb_dx[mvi];
          row_my[mx] = mb_dy[mvi];
        }
        prev_row_mx.swap(row_mx);
        prev_row_my.swap(row_my);
        std::fill(row_mx.begin(), row_mx.end(), 0);
        std::fill(row_my.begin(), row_my.end(), 0);
      }
    }

    defer_mc = !impl->env_cpu_recon && gpu_rd && impl->gpu_ref_ready && impl->gpu;
    if (!defer_mc) {
      parallel_range(impl->nthreads, num_mb, [&](int a, int b) {
        for (int mvi = a; mvi < b; mvi++) {
          predict_mb(mvi);
        }
      });
    }
    if (gpu_rd) {
      // Device selection queued the gather before returning the winners.
      if (!choices && !impl->gpu->start_gather_levels(which, num_mb, 3, true)) {
        gpu_rd = false;
      } else {
        /* B forward ME uses the current device reference. Queue it after the level D2H
         * event and before recon, so finish_rd is not stuck behind it and VLC overlaps it. */
        start_b_forward(impl);
        if (pack_recon)
          recon_gpu = impl->gpu->launch_recon(kind_b, mv_b, cbp_b, coef, intra_at, n_intra, num_mb,
                                              w, h, impl->qscale);
      }
    }
  }

  for (unsigned my = 0; !rd && my < impl->mb_h; my++) {
    for (unsigned mx = 0; mx < impl->mb_w; mx++) {
      const int mvi = (int)(my * impl->mb_w + mx);
      int dx = mv[mvi * 2], dy = mv[mvi * 2 + 1];
      const int inter_sad = sad[mvi];

      int left_x = mx ? row_mx[mx - 1] : 0;
      int left_y = mx ? row_my[mx - 1] : 0;
      int top_x = my ? prev_row_mx[mx] : 0;
      int top_y = my ? prev_row_my[mx] : 0;
      int tr_x = (my && mx + 1 < impl->mb_w) ? prev_row_mx[mx + 1] : 0;
      int tr_y = (my && mx + 1 < impl->mb_w) ? prev_row_my[mx + 1] : 0;
      int px = median3(left_x, top_x, tr_x);
      int py = median3(left_y, top_y, tr_y);
      if (my == 0) { px = left_x; py = left_y; }

      if (force_skip) {
        dx = 0;
        dy = 0;
      }

      const bool early_skip = force_skip ||
          (dx == 0 && dy == 0 && inter_sad < skip_sad &&
           !(impl->plate && letter_block(impl->pic_y, w, (mvi % (int)impl->mb_w) * 16,
                                         (mvi / (int)impl->mb_w) * 16)));
      bool as_intra = false;
      if (!early_skip && !no_intra_p && inter_sad > intra_margin)
        as_intra = inter_sad > impl->mean_sad[mvi] + intra_margin;

      mb_dx[mvi] = dx;
      mb_dy[mvi] = dy;
      mb_px[mvi] = px;
      mb_py[mvi] = py;
      impl->stat_sad += inter_sad;

      if (early_skip) {
        kind[mvi] = MB_SKIP;
        inter_of[mvi] = -1;
        row_mx[mx] = 0;
        row_my[mx] = 0;
      } else if (as_intra) {
        kind[mvi] = MB_INTRA;
        inter_of[mvi] = -1;
        row_mx[mx] = 0;
        row_my[mx] = 0;
      } else {
        kind[mvi] = MB_INTER;
        inter_of[mvi] = n_inter++;
        row_mx[mx] = dx;
        row_my[mx] = dy;
      }
    }
    prev_row_mx.swap(row_mx);
    prev_row_my.swap(row_my);
    std::fill(row_mx.begin(), row_mx.end(), 0);
    std::fill(row_my.begin(), row_my.end(), 0);
  }

  if (!rd) {
    parallel_range(impl->nthreads, num_mb, [&](int a, int b) {
      for (int mvi = a; mvi < b; mvi++) {
        const int mx = mvi % (int)impl->mb_w;
        const int my = mvi / (int)impl->mb_w;
        if (kind[mvi] == MB_SKIP) {
          if (!gpu_rd)
            mc_mb(impl, pred_y, pred_u, pred_v, mx, my, 0, 0);
        } else if (kind[mvi] == MB_INTER) {
          if (!gpu_rd)
            mc_mb(impl, pred_y, pred_u, pred_v, mx, my, mb_dx[mvi], mb_dy[mvi]);
          load_inter_residuals(impl, all + (size_t)inter_of[mvi] * 6 * 64,
                               mx, my, pred_y, pred_u, pred_v);
        }
      }
    });

    if (n_inter > 0)
      dct_all(impl, all, n_inter * 6);

    if (impl->inter_cbp.size() < (size_t)n_inter)
      impl->inter_cbp.resize((size_t)n_inter);
    if (impl->inter_coeffs.size() < (size_t)n_inter * 384)
      impl->inter_coeffs.resize((size_t)n_inter * 384);
    parallel_range(impl->nthreads, n_inter, [&](int a, int b) {
      for (int k = a; k < b; k++) {
        int coeffs[6][64];
        impl->inter_cbp[k] = quantize_inter_dcted(impl, all + (size_t)k * 6 * 64, coeffs);
        std::memcpy(impl->inter_coeffs.data() + (size_t)k * 384, coeffs, 384 * sizeof(int));
      }
    });
  }

  if (!rd) {
    parallel_range(impl->nthreads, num_mb, [&](int a, int b) {
      for (int mvi = a; mvi < b; mvi++) {
        if (kind[mvi] == MB_INTRA)
          intra_quant_mb(impl, mvi % (int)impl->mb_w, mvi / (int)impl->mb_w,
                         iblk + (size_t)mvi * 384, lv[mvi]);
      }
    });
  }

  ps.lap(kProfPVlc);
  start_b_forward(impl);
  McodeRange mv_range;
  impl->coloc_mv.assign((size_t)num_mb * 2, 0);
  impl->coloc_skip.assign((size_t)num_mb, 0);
  // Compute the serial DQUANT chain before VLC fans out to parallel rows.
  int prev_q = impl->qscale;
  for (int mvi = 0; mvi < num_mb; mvi++) {
    delta[mvi] = (signed char)(mb_q[mvi] - prev_q);
    const int mx = mvi % (int)impl->mb_w, my = mvi / (int)impl->mb_w;
    if (is_four(mvi)) {
      const int *v = vectors4 + mvi * 8;
      for (int k = 0; k < 8; k += 2)
        mv_range.add(v[k], v[k + 1]);
    } else if (kind[mvi] == MB_INTER) {
      mv_range.add(mb_dx[mvi], mb_dy[mvi]);
    }
    if (kind[mvi] == MB_INTRA) {
      prev_q = mb_q[mvi];
      impl->intra_cbp[mvi] = predict_intra_dc(impl, lv[mvi], mx, my, &impl->intra_dcd[mvi * 6]);
      impl->stat_intra++;
      continue;
    }
    store_dc_invalid(impl, mx, my);
    const int dx = mb_dx[mvi], dy = mb_dy[mvi];
    if (kind[mvi] == MB_SKIP || (!is_four(mvi) && impl->inter_cbp[inter_of[mvi]] == 0 && dx == 0 && dy == 0)) {
      impl->coloc_skip[mvi] = 1;
      impl->stat_skip++;
      continue;
    }
    prev_q = mb_q[mvi];
    impl->coloc_mv[mvi * 2] = dx;
    impl->coloc_mv[mvi * 2 + 1] = dy;
    impl->stat_inter++;
    impl->stat_absmv += std::abs(dx) + std::abs(dy);
  }
  if (impl->env_stats && vectors4)
    std::fprintf(stderr, "INTER4V=%d\n", (int)std::count(impl->p_which.begin(), impl->p_which.begin() + num_mb, 2));
  impl->fcode = mv_range.fcode();
  emit_vop_header(impl);
  if (gpu_rd) {
    const short *lev = impl->gpu->finish_gather_levels();
    impl->gpu_lev = lev;
    if (!lev)
      gpu_rd = false;
  }
  write_rows(impl, [&](BitstreamWriter &rbs, int my) {
    for (int mvi = my * (int)impl->mb_w; mvi < (my + 1) * (int)impl->mb_w; mvi++) {
      if (kind[mvi] == MB_INTRA) {
        write_intra_coded(rbs, lv[mvi], &impl->intra_dcd[mvi * 6], impl->intra_cbp[mvi], true, delta[mvi]);
      } else if (impl->coloc_skip[mvi]) {
        write_mb_skip(rbs);
      } else {
        const int k = inter_of[mvi];
        const int cbp = impl->inter_cbp[k];
        const bool four = is_four(mvi);
        write_mb_inter_header(rbs, cbp & 3, cbp >> 2, delta[mvi], four);
        if (four) {
          const int *d = mvd4.data() + mvi * 8;
          for (int n = 0; n < 8; n += 2)
            write_motion_vector(rbs, d[n], d[n + 1], impl->fcode);
        } else {
          write_motion_vector(rbs, mb_dx[mvi] - mb_px[mvi], mb_dy[mvi] - mb_py[mvi], impl->fcode);
        }
        if (impl->gpu_lev) {
          const short *base = impl->gpu_lev + (size_t)mvi * 384;
          for (int b = 0; b < 6; b++) {
            if ((cbp >> (5 - b)) & 1)
              write_inter_block_coeffs(rbs, base + b * 64);
          }
        } else {
          const int (*coeffs)[64] =
              (const int (*)[64])(impl->inter_coeffs.data() + (size_t)k * 384);
          for (int b = 0; b < 6; b++) {
            if ((cbp >> (5 - b)) & 1)
              write_inter_block_coeffs(rbs, coeffs[b]);
          }
        }
      }
    }
  });
  ps.lap(kProfPRec);

  impl->b_refs_on_gpu = recon_gpu;
  if (recon_gpu) {
    impl->gpu_ref_ready = true;
    impl->dual_ref = true;
    impl->ref_gen++;
    impl->host_recon_pending = true;
    impl->arm_preload(false);
  } else {
  impl->dual_ref = false;
  if (defer_mc) {
    parallel_range(impl->nthreads, num_mb, [&](int a, int b) {
      for (int mvi = a; mvi < b; mvi++) {
        predict_mb(mvi);
      }
    });
  }
  parallel_range(impl->nthreads, num_mb, [&](int a, int b) {
    for (int mvi = a; mvi < b; mvi++) {
      const int mx = mvi % (int)impl->mb_w;
      const int my = mvi / (int)impl->mb_w;
      if (kind[mvi] == MB_INTRA) {
        reconstruct_intra(iblk + (size_t)mvi * 384, impl->qscale, pred_y, pred_u, pred_v, w,
                          (int)impl->mb_w, mx, my);
        continue;
      }
      if (kind[mvi] != MB_INTER)
        continue;
      const int k = inter_of[mvi];
      const int cbp = impl->inter_cbp[k];
      if (cbp == 0)
        continue;
      if (impl->gpu_lev)
        recon_inter_mb(impl, mb_q[mvi], impl->gpu_lev + (size_t)mvi * 384,
                       mx, my, cbp, pred_y, pred_u, pred_v);
      else
        recon_inter_mb(impl, mb_q[mvi], impl->inter_coeffs.data() + (size_t)k * 384,
                       mx, my, cbp, pred_y, pred_u, pred_v);
    }
  });

  impl->rec_y.swap(impl->pred_y);
  impl->rec_u.swap(impl->pred_u);
  impl->rec_v.swap(impl->pred_v);
  impl->have_ref = true;
  impl->ref_gen++;
  if (impl->gpu && impl->gpu->supports_me())
    impl->gpu_ref_ready = impl->gpu->upload_reference(
        impl->rec_y.data(), impl->env_gpu_rd ? impl->rec_u.data() : nullptr,
        impl->env_gpu_rd ? impl->rec_v.data() : nullptr, (int)impl->width, (int)impl->height,
        (int)impl->width);
  }
  impl->have_ref = true;
  (void)enc;
}

static void finish_frame(xvidgpu_encoder *enc, EncoderImpl *impl, xvidgpu_output *out, int keyframe) {
  impl->bs.mpeg4_stuffing();
  impl->extra.assign(impl->bs.data(), impl->bs.data() + impl->bs.size_bytes());
  out->data = impl->extra.data();
  out->size = (unsigned int)impl->extra.size();
  out->keyframe = keyframe;
  enc->frame_count++;

  const int used_q = impl->qscale;
  impl->rc.update(out->size * 8u, keyframe ? RateControl::kI : RateControl::kP, used_q);
  impl->qscale = impl->rc.q;
  impl->settle_preload();
  if (impl->env_stats) {
    const int coded = impl->stat_skip + impl->stat_intra + impl->stat_inter;
    const int avg_sad = coded ? (int)(impl->stat_sad / coded) : 0;
    const int avg_mv = impl->stat_inter ? (int)(impl->stat_absmv / impl->stat_inter) : 0;
    std::fprintf(stderr, "f%u %s q=%d bits=%u skip=%d intra=%d inter=%d sad=%d |mv|=%d\n",
                 enc->frame_count ? enc->frame_count - 1 : 0,
                 keyframe ? "I" : "P", used_q, out->size * 8u,
                 impl->stat_skip, impl->stat_intra, impl->stat_inter, avg_sad, avg_mv);
  }
}

static void copy_i420(std::vector<unsigned char> &y, std::vector<unsigned char> &u,
                      std::vector<unsigned char> &v,
                      const unsigned char *sy, const unsigned char *su, const unsigned char *sv,
                      int w, int h) {
  const size_t ysz = (size_t)w * (size_t)h;
  const size_t uvsz = ysz / 4;
  y.resize(ysz);
  u.resize(uvsz);
  v.resize(uvsz);
  std::memcpy(y.data(), sy, ysz);
  std::memcpy(u.data(), su, uvsz);
  std::memcpy(v.data(), sv, uvsz);
}

static void avg_mb(unsigned char *dst, int dstride, const unsigned char *a, int astride,
                   const unsigned char *b, int bstride, int bw, int bh) {
  for (int y = 0; y < bh; y++) {
    for (int x = 0; x < bw; x++) {
      const int p = ((int)a[y * astride + x] + (int)b[y * bstride + x] + 1) >> 1;
      dst[y * dstride + x] = (unsigned char)p;
    }
  }
}

static const int kDia4[4][2] = {{0, -1}, {0, 1}, {-1, 0}, {1, 0}};

/* Luma SAD of the rounded average of two half-pel predictions (direct / interpolate). */
static __m128i hp_row16(const unsigned char *src, int stride, int x, int y, int hx, int hy) {
  const unsigned char *s0 = src + y * stride + x;
  if (!hx && !hy)
    return _mm_loadu_si128((const __m128i *)s0);
  if (hx && !hy)
    return _mm_avg_epu8(_mm_loadu_si128((const __m128i *)s0), _mm_loadu_si128((const __m128i *)(s0 + 1)));
  if (!hx && hy)
    return _mm_avg_epu8(_mm_loadu_si128((const __m128i *)s0),
                        _mm_loadu_si128((const __m128i *)(s0 + stride)));
  return avg4_epu8(_mm_loadu_si128((const __m128i *)s0), _mm_loadu_si128((const __m128i *)(s0 + 1)),
                   _mm_loadu_si128((const __m128i *)(s0 + stride)),
                   _mm_loadu_si128((const __m128i *)(s0 + stride + 1)));
}

int have_avx2() {
  static int cached = -1;
  if (cached >= 0)
    return cached;
  int info[4] = {};
  __cpuid(info, 0);
  if (info[0] < 7) {
    cached = 0;
    return 0;
  }
  int ext[4] = {};
  __cpuidex(ext, 1, 0);
  const bool osxsave = (ext[2] & (1 << 27)) != 0;
  const bool avx = (ext[2] & (1 << 28)) != 0;
  if (!osxsave || !avx) {
    cached = 0;
    return 0;
  }
  const unsigned long long xcr = _xgetbv(0);
  if ((xcr & 6) != 6) {
    cached = 0;
    return 0;
  }
  __cpuidex(ext, 7, 0);
  cached = (ext[1] & (1 << 5)) != 0 ? 1 : 0;
  return cached;
}

int sad_avg16_avx2(const unsigned char *cur, int cstride, const unsigned char *fy,
                   const unsigned char *by, int stride, int fx, int fy0, int fhx, int fhy, int bx,
                   int by0, int bhx, int bhy);

static int sad_avg16(const EncoderImpl *impl, const unsigned char *fy, const unsigned char *by,
                     int mx, int my, int fdx, int fdy, int bdx, int bdy) {
  const int w = (int)impl->width, h = (int)impl->height;
  const int fx = mx * 16 + (fdx >> 1), fy0 = my * 16 + (fdy >> 1);
  const int bx = mx * 16 + (bdx >> 1), by0 = my * 16 + (bdy >> 1);
  const int fhx = fdx & 1, fhy = fdy & 1, bhx = bdx & 1, bhy = bdy & 1;
  const bool inside = fx >= 0 && fy0 >= 0 && fx + 16 + fhx <= w && fy0 + 16 + fhy <= h &&
                      bx >= 0 && by0 >= 0 && bx + 16 + bhx <= w && by0 + 16 + bhy <= h;
  if (inside && have_avx2()) {
    const unsigned char *cur = impl->pic_y + ((size_t)my * 16 * impl->width + (size_t)mx * 16);
    return sad_avg16_avx2(cur, (int)impl->width, fy, by, (int)impl->width, fx, fy0, fhx, fhy, bx,
                          by0, bhx, bhy);
  }
  if (inside) {
    __m128i acc = _mm_setzero_si128();
    const unsigned char *cur = impl->pic_y + my * 16 * w + mx * 16;
    for (int y = 0; y < 16; y++) {
      const __m128i avg = _mm_avg_epu8(hp_row16(fy, w, fx, fy0 + y, fhx, fhy),
                                      hp_row16(by, w, bx, by0 + y, bhx, bhy));
      const __m128i px = _mm_loadu_si128((const __m128i *)(cur + y * w));
      acc = _mm_add_epi64(acc, _mm_sad_epu8(px, avg));
    }
    return _mm_cvtsi128_si32(acc) + _mm_cvtsi128_si32(_mm_srli_si128(acc, 8));
  }
  alignas(16) unsigned char a[256], b[256];
  copy_block_hp(a, 16, fy, w, w, h, fx, fy0, 16, 16, fhx, fhy);
  copy_block_hp(b, 16, by, w, w, h, bx, by0, 16, 16, bhx, bhy);
  for (int i = 0; i < 256; i += 16) {
    const __m128i va = _mm_load_si128((const __m128i *)(a + i));
    const __m128i vb = _mm_load_si128((const __m128i *)(b + i));
    _mm_store_si128((__m128i *)(a + i), _mm_avg_epu8(va, vb));
  }
  return sad16_buf(impl->pic_y, w, mx * 16, my * 16, a);
}

/* One side of an interpolate candidate, reused across the 3x3. -1 when the varying vector clips. */
static bool store_hp16(unsigned char *dst, const unsigned char *ref, int w, int h, int mx, int my,
                       int dx, int dy) {
  const int x0 = mx * 16 + (dx >> 1), y0 = my * 16 + (dy >> 1);
  const int hx = dx & 1, hy = dy & 1;
  if (!(x0 >= 0 && y0 >= 0 && x0 + 16 + hx <= w && y0 + 16 + hy <= h))
    return false;
  for (int y = 0; y < 16; y++)
    _mm_store_si128((__m128i *)(dst + y * 16), hp_row16(ref, w, x0, y0 + y, hx, hy));
  return true;
}

static int sad_avg_fixed(const EncoderImpl *impl, const unsigned char *fixed, const unsigned char *var,
                         int w, int h, int mx, int my, int dx, int dy) {
  const int x0 = mx * 16 + (dx >> 1), y0 = my * 16 + (dy >> 1);
  const int hx = dx & 1, hy = dy & 1;
  if (!(x0 >= 0 && y0 >= 0 && x0 + 16 + hx <= w && y0 + 16 + hy <= h))
    return -1;
  __m128i acc = _mm_setzero_si128();
  const unsigned char *cur = impl->pic_y + my * 16 * w + mx * 16;
  for (int y = 0; y < 16; y++) {
    const __m128i avg = _mm_avg_epu8(_mm_load_si128((const __m128i *)(fixed + y * 16)),
                                     hp_row16(var, w, x0, y0 + y, hx, hy));
    acc = _mm_add_epi64(acc, _mm_sad_epu8(_mm_loadu_si128((const __m128i *)(cur + y * w)), avg));
  }
  return _mm_cvtsi128_si32(acc) + _mm_cvtsi128_si32(_mm_srli_si128(acc, 8));
}

/* ISO 14496-2 7.6.9.5.2. With a zero delta the backward vector is its own truncated division,
 * not fwd - col: the two differ whenever col*trb % trd != 0 and the decoder uses this one. */
static void direct_mv(int colx, int coly, int trb, int trd, int ddx, int ddy,
                      int *fx, int *fy, int *bx, int *by) {
  if (trd < 1) trd = 1;
  *fx = (colx * trb) / trd + ddx;
  *fy = (coly * trb) / trd + ddy;
  *bx = ddx ? *fx - colx : (colx * (trb - trd)) / trd;
  *by = ddy ? *fy - coly : (coly * (trb - trd)) / trd;
}

static void write_vop_time(xvidgpu_encoder *enc, EncoderImpl *impl, unsigned display,
                           int coding_type) {
  const unsigned tir = enc->params.fps_num ? enc->params.fps_num : 25;
  const unsigned tinc = enc->params.fps_den ? enc->params.fps_den : 1;
  const int tbits = mpeg4_time_increment_bits(tir);
  const unsigned ticks = display * tinc;
  const unsigned time_div = tir ? (ticks / tir) : 0;
  const unsigned time_mod = tir ? (ticks % tir) : 0;
  /* ISO 14496-2 / ffmpeg: I/P count seconds from the previous I/P in decode order,
   * B counts from the past reference (the I/P before the latest one). */
  int base;
  if (coding_type == 2) {
    base = impl->past_ref_time_base;
  } else {
    base = impl->last_time_base;
    impl->past_ref_time_base = impl->last_time_base;
    impl->last_time_base = (int)time_div;
  }
  impl->hdr.coding_type = coding_type;
  impl->hdr.modulo = (unsigned)std::max(0, (int)time_div - base);
  impl->hdr.time_mod = time_mod;
  impl->hdr.tbits = tbits;
}

static void finish_to_ready(xvidgpu_encoder *enc, EncoderImpl *impl, int keyframe, const char *tag) {
  impl->bs.mpeg4_stuffing();
  ReadyVop v;
  v.bytes.assign(impl->bs.data(), impl->bs.data() + impl->bs.size_bytes());
  v.keyframe = keyframe;
  impl->ready.push_back(std::move(v));
  enc->frame_count++;
  const int used_q = impl->qscale;
  const int type = keyframe ? RateControl::kI : (tag[0] == 'B' ? RateControl::kB : RateControl::kP);
  impl->rc.update((unsigned)impl->ready.back().bytes.size() * 8u, type, used_q);
  impl->qscale = impl->rc.q;
  impl->settle_preload();
  if (impl->env_stats) {
    const int coded = impl->stat_skip + impl->stat_intra + impl->stat_inter;
    const int avg_sad = coded ? (int)(impl->stat_sad / coded) : 0;
    std::fprintf(stderr, "f%u %s q=%d bits=%u skip=%d intra=%d inter=%d sad=%d\n",
                 enc->frame_count ? enc->frame_count - 1 : 0, tag,
                 used_q, (unsigned)impl->ready.back().bytes.size() * 8u,
                 impl->stat_skip, impl->stat_intra, impl->stat_inter, avg_sad);
  }
}

static bool pop_ready(EncoderImpl *impl, xvidgpu_output *out) {
  if (impl->ready_r >= impl->ready.size()) {
    impl->ready.clear();
    impl->ready_r = 0;
    out->data = nullptr;
    out->size = 0;
    out->keyframe = 0;
    return false;
  }
  ReadyVop &v = impl->ready[impl->ready_r++];
  impl->extra = std::move(v.bytes);
  out->data = impl->extra.data();
  out->size = (unsigned)impl->extra.size();
  out->keyframe = v.keyframe;
  if (impl->ready_r >= impl->ready.size()) {
    impl->ready.clear();
    impl->ready_r = 0;
  }
  return true;
}

static void bind_pending_pic(EncoderImpl *impl, const PendingPic &pic) {
  impl->use_preload = pic.use_preload;
  impl->pic_y = pic.y();
  impl->pic_u = pic.u();
  impl->pic_v = pic.v();
}

static void ensure_planes(EncoderImpl *impl, unsigned w, unsigned h) {
  impl->width = w;
  impl->height = h;
  impl->mb_w = w / 16;
  impl->mb_h = h / 16;
  if (impl->rec_y.size() != w * h) {
    impl->rec_y.assign(w * h, 128);
    impl->rec_u.assign((w / 2) * (h / 2), 128);
    impl->rec_v.assign((w / 2) * (h / 2), 128);
    impl->dc_lum_stride = (int)impl->mb_w * 2 + 1;
    impl->dc_lum.assign((size_t)(impl->mb_h * 2 + 1) * impl->dc_lum_stride, 1024);
    impl->dc_cb.assign((size_t)(impl->mb_h + 1) * (impl->mb_w + 1), 1024);
    impl->dc_cr = impl->dc_cb;
    impl->have_ref = false;
    impl->gpu_ref_ready = false;
  }
}

static void flush_host_recon(EncoderImpl *impl) {
  if (!impl->host_recon_pending || !impl->gpu)
    return;
  impl->gpu->finish_recon(impl->rec_y.data(), impl->rec_u.data(), impl->rec_v.data());
  impl->host_recon_pending = false;
}

static bool want_i_display(const EncoderImpl *impl, unsigned display) {
  const int keyint = impl->keyint > 0 ? impl->keyint : 100;
  return display == 0 || (display % (unsigned)keyint) == 0;
}

/* Against the last reference, not the previous source: on fast motion an I-VOP there
 * beats P/B (measured: comparing neighbours lost ~1.5% BD-rate). */
static bool is_scene_cut(EncoderImpl *impl, int i) {
  if (!impl->have_ref)
    return false;
  PendingPic &p = impl->pending[(size_t)i];
  if (p.cut_gen == impl->ref_gen)
    return p.cut_val;
  flush_host_recon(impl);
  p.cut_val = avg_colocated_sad(p.y(), impl->rec_y.data(), (int)impl->width, (int)impl->height,
                                impl->nthreads) > 8000;
  p.cut_gen = impl->ref_gen;
  return p.cut_val;
}

static void clear_coloc(EncoderImpl *impl) {
  const int n = (int)(impl->mb_w * impl->mb_h);
  impl->coloc_mv.assign((size_t)n * 2, 0);
  impl->coloc_skip.assign((size_t)n, 0);
}

static void encode_b_vop(xvidgpu_encoder *enc, EncoderImpl *impl, unsigned b_display) {
  BitstreamWriter &bs = impl->bs;
  (void)bs;
  const int w = (int)impl->width, h = (int)impl->height;
  const int num_mb = (int)(impl->mb_w * impl->mb_h);
  if (impl->last_y.size() != (size_t)w * h) {
    emit_vop_header(impl);
    return;
  }

  const unsigned tinc = enc->params.fps_den ? enc->params.fps_den : 1;
  const int trd_t = std::max(1, (int)((impl->future_ref_display - impl->last_ref_display) * (int)tinc));
  const int trb_t = (int)((b_display - impl->last_ref_display) * (int)tinc);
  const int skip_sad = std::min(16 * impl->qscale, 224);
  const int lambda = impl->mv_lambda * impl->qscale;

  ProfScope ps(kProfBMe);
  const int slot = impl->b_slot;
  const GpuBackend::BChoice *choices = nullptr;
  const short *b_gpu_lev = nullptr;
  const int *b_gpu_cbp = nullptr;
  if (!impl->env_cpu_bvop && impl->b_refs_on_gpu && impl->gpu && slot >= 0 &&
      ((impl->b_gpu_both >> slot) & 1)) {
    if (impl->coloc_mv.size() < (size_t)num_mb * 2)
      impl->coloc_mv.resize((size_t)num_mb * 2, 0);
    if (impl->coloc_skip.size() < (size_t)num_mb)
      impl->coloc_skip.resize((size_t)num_mb, 0);
    ps.lap(kProfBGpu);
    if (impl->gpu->b_encode_slot(slot, impl->coloc_mv.data(), impl->coloc_skip.data(),
                                 num_mb, w, h, trb_t, trd_t, skip_sad, lambda, impl->qscale,
                                 &choices, &b_gpu_lev, &b_gpu_cbp)) {
      g_bq_ok++;
      if (slot + 1 < impl->b_group_n)
        start_b_backward_one(impl, slot + 1);
    }
  }

  int *mvf = nullptr;
  int *sadf = nullptr;
  int *mvb = nullptr;
  int *sadb = nullptr;
  if (!choices) {
    ps.lap(kProfBMe);
    flush_host_recon(impl);
    const unsigned char *fwd_y = impl->last_y.data();
    const unsigned char *fwd_u = impl->last_u.data();
    const unsigned char *fwd_v = impl->last_v.data();
    const unsigned char *bwd_y = impl->rec_y.data();
    const unsigned char *bwd_u = impl->rec_u.data();
    const unsigned char *bwd_v = impl->rec_v.data();

    if (impl->mv_scratch.size() < (size_t)num_mb * 2)
      impl->mv_scratch.resize((size_t)num_mb * 2);
    if (impl->sad_scratch.size() < (size_t)num_mb)
      impl->sad_scratch.resize((size_t)num_mb);
    if (impl->mv_bwd.size() < (size_t)num_mb * 2)
      impl->mv_bwd.resize((size_t)num_mb * 2);
    if (impl->sad_bwd.size() < (size_t)num_mb)
      impl->sad_bwd.resize((size_t)num_mb);

    mvf = impl->mv_scratch.data();
    sadf = impl->sad_scratch.data();
    mvb = impl->mv_bwd.data();
    sadb = impl->sad_bwd.data();
    std::fill(mvf, mvf + num_mb * 2, 0);
    std::fill(mvb, mvb + num_mb * 2, 0);
    const bool gpu_me = slot >= 0 && ((impl->b_gpu_fwd >> slot) & 1) &&
                        impl->gpu->finish_b_me(slot, mvf, sadf, mvb, sadb);
    if (!gpu_me) {
      me_cpu(impl->pic_y, fwd_y, w, h, w, mvf, sadf, 32, impl->qscale, impl->nthreads);
      me_hpel_refine(impl->pic_y, fwd_y, w, h, w, mvf, sadf, impl->qscale, impl->nthreads);
      me_cpu(impl->pic_y, bwd_y, w, h, w, mvb, sadb, 32, impl->qscale, impl->nthreads);
      me_hpel_refine(impl->pic_y, bwd_y, w, h, w, mvb, sadb, impl->qscale, impl->nthreads);
    }
    if (impl->b_cand.size() < (size_t)num_mb)
      impl->b_cand.resize((size_t)num_mb);
    ps.lap(kProfBChroma);
    bool gpu_ch = false;
    if (impl->env_gpu_bchroma && gpu_me && impl->gpu)
      gpu_ch = impl->gpu->b_chroma(slot, impl->pic_u, impl->pic_v, w, h,
                                   impl->mv_lambda * impl->qscale, mvf, sadf, mvb, sadb);
    if (!gpu_ch) {
      impl->b_chroma_skip.assign((size_t)num_mb, 0);
      unsigned char *cskip = impl->b_chroma_skip.data();
      const int skip_sad_early = std::min(16 * impl->qscale, 224);
      parallel_range(impl->nthreads, num_mb, [&](int a, int b) {
        for (int mvi = a; mvi < b; mvi++) {
          BCand &c = impl->b_cand[(size_t)mvi];
          c.pre = 0;
          if (impl->coloc_skip.size() > (size_t)mvi && impl->coloc_skip[mvi]) {
            cskip[(size_t)mvi] = 1;
            continue;
          }
          const int mx = mvi % (int)impl->mb_w, my = mvi / (int)impl->mb_w;
          int colx = 0, coly = 0;
          if (impl->coloc_mv.size() >= (size_t)(mvi * 2 + 2)) {
            colx = impl->coloc_mv[mvi * 2];
            coly = impl->coloc_mv[mvi * 2 + 1];
          }
          int f0, f1, b0, b1;
          direct_mv(colx, coly, trb_t, trd_t, 0, 0, &f0, &f1, &b0, &b1);
          c.dir0 = sad_avg16(impl, fwd_y, bwd_y, mx, my, f0, f1, b0, b1);
          c.ink = 0;
          c.pre = 1;
          if (c.dir0 < skip_sad_early &&
              !letter_block(impl->pic_y, w, mx * 16, my * 16)) {
            cskip[(size_t)mvi] = 1;
          } else if (c.dir0 < skip_sad_early) {
            c.ink = 1;
          }
        }
      });
      me_refine_chroma(impl, fwd_y, fwd_u, fwd_v, mvf, sadf, cskip);
      me_refine_chroma(impl, bwd_y, bwd_u, bwd_v, mvb, sadb, cskip);
    } else {
      for (int mvi = 0; mvi < num_mb; mvi++)
        impl->b_cand[(size_t)mvi].pre = 0;
    }
    ps.lap(kProfBCand);

    /* Direct (with delta) and interpolate candidates do not depend on MV predictors: score
     * them in parallel, leave only the predictor-dependent choice to the serial pass. */
    std::vector<BCand> &cand_cpu = impl->b_cand;
    parallel_range(impl->nthreads, num_mb, [&](int a, int b) {
      for (int mvi = a; mvi < b; mvi++) {
        if (impl->coloc_skip.size() > (size_t)mvi && impl->coloc_skip[mvi])
          continue;
        const int mx = mvi % (int)impl->mb_w, my = mvi / (int)impl->mb_w;
        int colx = 0, coly = 0;
        if (impl->coloc_mv.size() >= (size_t)(mvi * 2 + 2)) {
          colx = impl->coloc_mv[mvi * 2];
          coly = impl->coloc_mv[mvi * 2 + 1];
        }
        BCand &c = cand_cpu[(size_t)mvi];
        auto dir_sad = [&](int ddx, int ddy) {
          int f0, f1, b0, b1;
          direct_mv(colx, coly, trb_t, trd_t, ddx, ddy, &f0, &f1, &b0, &b1);
          return sad_avg16(impl, fwd_y, bwd_y, mx, my, f0, f1, b0, b1);
        };
        if (!c.pre)
          c.dir0 = dir_sad(0, 0);
        c.ddx = c.ddy = 0;
        c.bfx = mvf[mvi * 2]; c.bfy = mvf[mvi * 2 + 1];
        c.bbx = mvb[mvi * 2]; c.bby = mvb[mvi * 2 + 1];
        if (!c.pre)
          c.ink = 0;
        /* A flat match under the skip threshold is not coded. A letter on a flat plate is. */
        if (c.dir0 < skip_sad) {
          if (!c.pre)
            c.ink = letter_block(impl->pic_y, w, mx * 16, my * 16) ? 1 : 0;
          if (!c.ink) {
            c.dir = c.dir0;
            c.bi = c.dir0;
            continue;
          }
        }
        c.dir = c.dir0 + ((lambda * 2) >> 3);
        for (int step = 0; step < 4; step++) {
          const int cx = c.ddx, cy = c.ddy;
          for (int k = 0; k < 4; k++) {
            const int nx = cx + kDia4[k][0], ny = cy + kDia4[k][1];
            if (nx < -32 || nx > 31 || ny < -32 || ny > 31)
              continue;
            const int s = dir_sad(nx, ny) + ((lambda * (mvd_bits_f1(nx) + mvd_bits_f1(ny))) >> 3);
            if (s < c.dir) { c.dir = s; c.ddx = nx; c.ddy = ny; }
          }
          if (c.ddx == cx && c.ddy == cy)
            break;
        }

        c.bi = sad_avg16(impl, fwd_y, bwd_y, mx, my, c.bfx, c.bfy, c.bbx, c.bby);
        alignas(16) unsigned char fixed[256];
        for (int side = 0; side < 2; side++) {
          const int cx = side ? c.bbx : c.bfx, cy = side ? c.bby : c.bfy;
          const int fdx_s = side ? c.bfx : c.bbx, fdy_s = side ? c.bfy : c.bby;
          const unsigned char *fixed_ref = side ? fwd_y : bwd_y;
          const unsigned char *var_ref = side ? bwd_y : fwd_y;
          const bool have_fixed = store_hp16(fixed, fixed_ref, w, h, mx, my, fdx_s, fdy_s);
          int bx_ = cx, by_ = cy;
          for (int k = 0; k < 9; k++) {
            if (k == 4)
              continue;
            const int nx = cx + (k % 3) - 1, ny = cy + (k / 3) - 1;
            int s = have_fixed ? sad_avg_fixed(impl, fixed, var_ref, w, h, mx, my, nx, ny) : -1;
            if (s < 0)
              s = side ? sad_avg16(impl, fwd_y, bwd_y, mx, my, c.bfx, c.bfy, nx, ny)
                       : sad_avg16(impl, fwd_y, bwd_y, mx, my, nx, ny, c.bbx, c.bby);
            if (s < c.bi) { c.bi = s; bx_ = nx; by_ = ny; }
          }
          if (side) { c.bbx = bx_; c.bby = by_; } else { c.bfx = bx_; c.bfy = by_; }
        }
      }
    });
  }

  if (impl->mb_kind.size() < (size_t)num_mb) {
    impl->mb_kind.resize((size_t)num_mb);
    impl->mb_dx.resize((size_t)num_mb);
    impl->mb_dy.resize((size_t)num_mb);
    impl->mb_px.resize((size_t)num_mb);
    impl->mb_py.resize((size_t)num_mb);
    impl->inter_of.resize((size_t)num_mb);
  }
  if (impl->b_bdx2.size() < (size_t)num_mb) {
    impl->b_bdx2.resize((size_t)num_mb);
    impl->b_bdy2.resize((size_t)num_mb);
    impl->b_ddx.resize((size_t)num_mb);
    impl->b_ddy.resize((size_t)num_mb);
  }
  std::vector<int> &bdx2 = impl->b_bdx2, &bdy2 = impl->b_bdy2;
  std::vector<int> &ddx_of = impl->b_ddx, &ddy_of = impl->b_ddy;
  int n_inter = 0;
  impl->stat_skip = impl->stat_intra = impl->stat_inter = 0;
  impl->stat_sad = impl->stat_absmv = 0;
  ps.lap(kProfBSel);

  auto bits_cost = [&](int bits) { return (lambda * bits) >> 3; };
  int pred_fx = 0, pred_fy = 0, pred_bx = 0, pred_by = 0;
  McodeRange fwd_range, bwd_range;
  for (unsigned my = 0; my < impl->mb_h; my++) {
    pred_fx = pred_fy = pred_bx = pred_by = 0;
    for (unsigned mx = 0; mx < impl->mb_w; mx++) {
      const int mvi = (int)(my * impl->mb_w + mx);
      if (choices) {
        const auto &v = choices[mvi];
        impl->mb_kind[mvi] = (unsigned char)v.mode;
        impl->inter_of[mvi] = v.mode == B_SKIP ? -1 : mvi;
        impl->mb_dx[mvi] = v.dx;
        impl->mb_dy[mvi] = v.dy;
        bdx2[mvi] = v.dx2;
        bdy2[mvi] = v.dy2;
        ddx_of[mvi] = v.ddx;
        ddy_of[mvi] = v.ddy;
        impl->stat_sad += v.cost;
        if (v.mode == B_FWD || v.mode == B_BI) fwd_range.add(v.dx, v.dy);
        if (v.mode == B_BWD) bwd_range.add(v.dx, v.dy);
        if (v.mode == B_BI) bwd_range.add(v.dx2, v.dy2);
        if (v.mode == B_SKIP) impl->stat_skip++;
        else impl->stat_inter++;
        continue;
      }
      int colx = 0, coly = 0;
      if (impl->coloc_skip.size() > (size_t)mvi && impl->coloc_skip[mvi]) {
        /* MPEG-4: skipped colocated P MB → B writes nothing. Decoder copies past at 0,0. */
        impl->mb_kind[mvi] = (unsigned char)B_SKIP;
        impl->inter_of[mvi] = -1;
        impl->mb_dx[mvi] = 0;
        impl->mb_dy[mvi] = 0;
        bdx2[mvi] = 0;
        bdy2[mvi] = 0;
        ddx_of[mvi] = 0;
        ddy_of[mvi] = 0;
        impl->stat_skip++;
        continue;
      }
      if (impl->coloc_mv.size() >= (size_t)(mvi * 2 + 2)) {
        colx = impl->coloc_mv[mvi * 2];
        coly = impl->coloc_mv[mvi * 2 + 1];
      }
      int fdx, fdy, sf, bdx, bdy, sb, dir0, dir_c, c_ddx, c_ddy, bi_c, c_bfx, c_bfy, c_bbx, c_bby, c_ink;
      {
        const BCand &c = impl->b_cand[(size_t)mvi];
        fdx = mvf[mvi * 2]; fdy = mvf[mvi * 2 + 1]; sf = sadf[mvi];
        bdx = mvb[mvi * 2]; bdy = mvb[mvi * 2 + 1]; sb = sadb[mvi];
        dir0 = c.dir0; dir_c = c.dir; c_ddx = c.ddx; c_ddy = c.ddy;
        bi_c = c.bi; c_bfx = c.bfx; c_bfy = c.bfy; c_bbx = c.bbx; c_bby = c.bby;
        c_ink = c.ink;
      }

      /* Header bits: modb 2 + mb_type 1/2/3/4 (direct/bi/bwd/fwd); MVDs at their predictors. */
      int mode = B_DIRECT;
      int best = dir_c + bits_cost(3);
      const int cost_f = sf + bits_cost(6 + mvd_bits(fdx - pred_fx) + mvd_bits(fdy - pred_fy));
      const int cost_b = sb + bits_cost(5 + mvd_bits(bdx - pred_bx) + mvd_bits(bdy - pred_by));
      const int cost_bi = bi_c + bits_cost(4 + mvd_bits(c_bfx - pred_fx) + mvd_bits(c_bfy - pred_fy) +
                                           mvd_bits(c_bbx - pred_bx) + mvd_bits(c_bby - pred_by));
      if (cost_f < best) { best = cost_f; mode = B_FWD; }
      if (cost_b < best) { best = cost_b; mode = B_BWD; }
      if (cost_bi < best) { best = cost_bi; mode = B_BI; }
      if (dir0 < skip_sad && !c_ink)
        mode = B_SKIP;

      impl->stat_sad += best;
      impl->mb_kind[mvi] = (unsigned char)mode;
      ddx_of[mvi] = 0;
      ddy_of[mvi] = 0;
      bdx2[mvi] = 0;
      bdy2[mvi] = 0;
      if (mode == B_SKIP || mode == B_DIRECT) {
        const int ddx = mode == B_SKIP ? 0 : c_ddx, ddy = mode == B_SKIP ? 0 : c_ddy;
        int dfx, dfy, dbx, dby;
        direct_mv(colx, coly, trb_t, trd_t, ddx, ddy, &dfx, &dfy, &dbx, &dby);
        ddx_of[mvi] = ddx;
        ddy_of[mvi] = ddy;
        impl->mb_dx[mvi] = dfx;
        impl->mb_dy[mvi] = dfy;
        bdx2[mvi] = dbx;
        bdy2[mvi] = dby;
        impl->inter_of[mvi] = (mode == B_SKIP) ? -1 : n_inter++;
      } else if (mode == B_FWD) {
        impl->mb_dx[mvi] = fdx;
        impl->mb_dy[mvi] = fdy;
        impl->mb_px[mvi] = pred_fx;
        impl->mb_py[mvi] = pred_fy;
        pred_fx = fdx;
        pred_fy = fdy;
        impl->inter_of[mvi] = n_inter++;
      } else if (mode == B_BWD) {
        impl->mb_dx[mvi] = bdx;
        impl->mb_dy[mvi] = bdy;
        impl->mb_px[mvi] = pred_bx;
        impl->mb_py[mvi] = pred_by;
        pred_bx = bdx;
        pred_by = bdy;
        impl->inter_of[mvi] = n_inter++;
      } else {
        impl->mb_dx[mvi] = c_bfx;
        impl->mb_dy[mvi] = c_bfy;
        bdx2[mvi] = c_bbx;
        bdy2[mvi] = c_bby;
        impl->mb_px[mvi] = pred_fx;
        impl->mb_py[mvi] = pred_fy;
        pred_fx = c_bfx;
        pred_fy = c_bfy;
        pred_bx = c_bbx;
        pred_by = c_bby;
        impl->inter_of[mvi] = n_inter++;
      }
      if (mode == B_FWD || mode == B_BI)
        fwd_range.add(impl->mb_dx[mvi], impl->mb_dy[mvi]);
      if (mode == B_BWD)
        bwd_range.add(impl->mb_dx[mvi], impl->mb_dy[mvi]);
      if (mode == B_BI)
        bwd_range.add(bdx2[mvi], bdy2[mvi]);
      if (mode == B_SKIP)
        impl->stat_skip++;
      else
        impl->stat_inter++;
    }
  }

  ps.lap(kProfBDct);
  /* B is not a reference, so a coarser quantizer cannot poison the next anchor.
   * Reuses the slot's device planes and leaves levels in pinned memory for VLC. */
  bool gpu_bq = choices != nullptr;
  if (!choices && !impl->env_cpu_bvop && impl->b_refs_on_gpu && impl->gpu && n_inter > 0) {
    gpu_bq = impl->gpu->b_quantize_slot(slot, impl->pic_y, impl->pic_u, impl->pic_v,
                                        impl->mb_kind.data(), impl->inter_of.data(),
                                        impl->mb_dx.data(), impl->mb_dy.data(), bdx2.data(),
                                        bdy2.data(), num_mb, n_inter, w, h, impl->qscale,
                                        &b_gpu_lev, &b_gpu_cbp);
    if (gpu_bq)
      g_bq_ok++;
    else
      g_bq_skip++;
  } else if (!impl->env_cpu_bvop && n_inter > 0) {
    g_bq_skip++;
  }
  if (!gpu_bq && n_inter > 0) {
  flush_host_recon(impl);
  const unsigned char *fwd_y = impl->last_y.data();
  const unsigned char *fwd_u = impl->last_u.data();
  const unsigned char *fwd_v = impl->last_v.data();
  const unsigned char *bwd_y = impl->rec_y.data();
  const unsigned char *bwd_u = impl->rec_u.data();
  const unsigned char *bwd_v = impl->rec_v.data();
  if (impl->inter_cbp.size() < (size_t)n_inter)
    impl->inter_cbp.resize((size_t)n_inter);
  if (impl->inter_coeffs.size() < (size_t)n_inter * 384)
    impl->inter_coeffs.resize((size_t)n_inter * 384);
  /* B is not a reference, so the prediction lives on the stack next to its DCT. */
  parallel_range(impl->nthreads, num_mb, [&](int a, int b) {
    alignas(16) unsigned char py[256], pu[64], pv[64];
    alignas(16) unsigned char ay[256], au[64], av[64];
    for (int mvi = a; mvi < b; mvi++) {
      const int k = impl->inter_of[mvi];
      if (k < 0)
        continue;
      const int mx = mvi % (int)impl->mb_w, my = mvi / (int)impl->mb_w;
      const int mode = impl->mb_kind[mvi];
      auto mc = [&](unsigned char *y, unsigned char *u, unsigned char *v, const unsigned char *ry,
                    const unsigned char *ru, const unsigned char *rv, int dx, int dy) {
        copy_block_hp(y, 16, ry, w, w, h, mx * 16 + (dx >> 1), my * 16 + (dy >> 1), 16, 16, dx & 1,
                      dy & 1);
        const int uv = h263_chroma_dxy(dx, dy);
        const int uvx = (mx * 16 + (dx >> 1)) >> 1;
        const int uvy = (my * 16 + (dy >> 1)) >> 1;
        copy_block_hp(u, 8, ru, w / 2, w / 2, h / 2, uvx, uvy, 8, 8, uv & 1, (uv >> 1) & 1);
        copy_block_hp(v, 8, rv, w / 2, w / 2, h / 2, uvx, uvy, 8, 8, uv & 1, (uv >> 1) & 1);
      };
      auto avg16 = [](unsigned char *dst, const unsigned char *src) {
        for (int y = 0; y < 16; y++)
          _mm_store_si128((__m128i *)(dst + y * 16),
                          _mm_avg_epu8(_mm_load_si128((const __m128i *)(dst + y * 16)),
                                       _mm_load_si128((const __m128i *)(src + y * 16))));
      };
      auto avg8 = [](unsigned char *dst, const unsigned char *src) {
        for (int y = 0; y < 8; y++)
          _mm_storel_epi64((__m128i *)(dst + y * 8),
                           _mm_avg_epu8(_mm_loadl_epi64((const __m128i *)(dst + y * 8)),
                                        _mm_loadl_epi64((const __m128i *)(src + y * 8))));
      };
      if (mode == B_FWD) {
        mc(py, pu, pv, fwd_y, fwd_u, fwd_v, impl->mb_dx[mvi], impl->mb_dy[mvi]);
      } else if (mode == B_BWD) {
        mc(py, pu, pv, bwd_y, bwd_u, bwd_v, impl->mb_dx[mvi], impl->mb_dy[mvi]);
      } else {
        mc(py, pu, pv, fwd_y, fwd_u, fwd_v, impl->mb_dx[mvi], impl->mb_dy[mvi]);
        mc(ay, au, av, bwd_y, bwd_u, bwd_v, bdx2[mvi], bdy2[mvi]);
        avg16(py, ay);
        avg8(pu, au);
        avg8(pv, av);
      }
      float local[6 * 64];
      for (int i = 0; i < 4; i++)
        load_residual_pred(&local[i * 64], impl->pic_y, w, mx * 16 + (i & 1) * 8,
                           my * 16 + (i >> 1) * 8, py + (i >> 1) * 128 + (i & 1) * 8, 16);
      load_residual_pred(&local[4 * 64], impl->pic_u, w / 2, mx * 8, my * 8, pu, 8);
      load_residual_pred(&local[5 * 64], impl->pic_v, w / 2, mx * 8, my * 8, pv, 8);
      for (int blk = 0; blk < 6; blk++)
        dct_8x8_fwd(local + blk * 64);
      int coeffs[6][64];
      impl->inter_cbp[k] = quantize_inter_dcted(impl, local, coeffs);
      std::memcpy(impl->inter_coeffs.data() + (size_t)k * 384, coeffs, 384 * sizeof(int));
    }
  });
  }

  ps.lap(kProfBMe);
  if (!choices && slot >= 0 && slot + 1 < impl->b_group_n)
    start_b_backward_one(impl, slot + 1);
  ps.lap(kProfBVlc);
  impl->fcode = fwd_range.fcode();
  impl->bcode = bwd_range.fcode();
  emit_vop_header(impl);

  const int *cbp_src = b_gpu_cbp ? b_gpu_cbp : impl->inter_cbp.data();
  write_rows(impl, [&](BitstreamWriter &rbs, int my) {
    int row_fx = 0, row_fy = 0, row_bx = 0, row_by = 0;
    for (int mx = 0; mx < (int)impl->mb_w; mx++) {
      const int mvi = my * (int)impl->mb_w + mx;
      if (impl->coloc_skip.size() > (size_t)mvi && impl->coloc_skip[mvi])
        continue;
      const int mode = impl->mb_kind[mvi];
      if (mode == B_SKIP) {
        write_mb_b_not_coded(rbs);
        continue;
      }
      const int k = impl->inter_of[mvi];
      const int cbp = cbp_src[k];
      int mb_type = 0;
      if (mode == B_DIRECT) mb_type = 0;
      else if (mode == B_BI) mb_type = 1;
      else if (mode == B_BWD) mb_type = 2;
      else mb_type = 3;
      if (mode == B_DIRECT && cbp == 0 && ddx_of[mvi] == 0 && ddy_of[mvi] == 0) {
        write_mb_b_not_coded(rbs);
        continue;
      }
      write_mb_b_coded(rbs, mb_type, cbp);
      if (mode == B_DIRECT) {
        write_motion_vector(rbs, ddx_of[mvi], ddy_of[mvi], 1);
      } else if (mode == B_FWD) {
        write_motion_vector(rbs, impl->mb_dx[mvi] - row_fx, impl->mb_dy[mvi] - row_fy, impl->fcode);
        row_fx = impl->mb_dx[mvi];
        row_fy = impl->mb_dy[mvi];
      } else if (mode == B_BWD) {
        write_motion_vector(rbs, impl->mb_dx[mvi] - row_bx, impl->mb_dy[mvi] - row_by, impl->bcode);
        row_bx = impl->mb_dx[mvi];
        row_by = impl->mb_dy[mvi];
      } else {
        write_motion_vector(rbs, impl->mb_dx[mvi] - row_fx, impl->mb_dy[mvi] - row_fy, impl->fcode);
        write_motion_vector(rbs, bdx2[mvi] - row_bx, bdy2[mvi] - row_by, impl->bcode);
        row_fx = impl->mb_dx[mvi];
        row_fy = impl->mb_dy[mvi];
        row_bx = bdx2[mvi];
        row_by = bdy2[mvi];
      }
      if (cbp) {
        if (b_gpu_lev) {
          const short *base = b_gpu_lev + (size_t)k * 384;
          for (int b = 0; b < 6; b++) {
            if ((cbp >> (5 - b)) & 1)
              write_inter_block_coeffs(rbs, base + b * 64);
          }
        } else {
          const int (*coeffs)[64] = (const int (*)[64])(impl->inter_coeffs.data() + (size_t)k * 384);
          for (int b = 0; b < 6; b++) {
            if ((cbp >> (5 - b)) & 1)
              write_inter_block_coeffs(rbs, coeffs[b]);
          }
        }
      }
    }
  });
}

static void apply_plate_q(EncoderImpl *impl, bool b_vop) {
  if (impl->card_q2 && !b_vop) {
    impl->plate = true;
    impl->qscale = 2;
    return;
  }
  impl->plate = impl->pic_y && graphics_plate(impl->pic_y, (int)impl->width, (int)impl->height);
  if (!impl->plate)
    return;
  if (!b_vop) {
    impl->qscale = std::clamp(impl->qscale, 2, 4);
    return;
  }
  const int cap = std::min(31, std::clamp(impl->rc.q, 2, 4) + 1);
  impl->qscale = std::min(std::max(impl->qscale, 2), cap);
}

// motion is the half-resolution prediction error, in sixteenths per pixel.
// Use the current frame to react to a sudden movement before the ABR model
// catches up. The optional forecast adjusts the scale by -13.5 to +8.1
// percentage points. RC accounts for the actual quantizer and coded bits.
static int motion_quant(const RateControl &rc, int motion, int future = -1) {
  const float weight = std::clamp((motion - 40.f) / 26.f, -0.65f, 1.f);
  float scale = 1.f - weight * .18f;
  if (future >= 0) {
    const float trend = std::clamp((future - 40.f) / 32.f, -.6f, 1.f);
    // Bank bits on the approach to motion, spend on sustained motion.
    scale += trend * (.045f - .18f * std::max(0.f, weight));
  }
  return std::clamp((int)std::lround(rc.qf * scale), rc.min_q, rc.max_q);
}

static void encode_anchor_now(xvidgpu_encoder *enc, EncoderImpl *impl, const PendingPic &pic,
                              bool intra) {
  bind_pending_pic(impl, pic);
  impl->bs.reset();
  if (!enc->vol_written) {
    const unsigned w = impl->width, h = impl->height;
    const unsigned tir = enc->params.fps_num ? enc->params.fps_num : 25;
    const unsigned tinc = enc->params.fps_den ? enc->params.fps_den : 1;
    Mpeg4VolConfig vol = {};
    vol.width = w;
    vol.height = h;
    vol.time_increment_resolution = tir;
    vol.fixed_vop_time_increment = tinc;
    vol.profile_level = mpeg4_profile_level_indication(
        enc->params.profile, enc->params.level, w, h, enc->params.bitrate_kbps);
    vol.low_delay = impl->max_bframes > 0 ? 0 : 1;
    write_vol(impl->bs, vol);
    write_encoder_user_data(impl->bs, xvidgpu_version());
    enc->vol_written = true;
  }
  impl->qscale = intra ? impl->rc.q_for_intra() : impl->rc.q;
  if (!intra && impl->rc.enabled && impl->gpu->motion_quality)
    impl->qscale = motion_quant(impl->rc, pic.motion, pic.future);
  apply_plate_q(impl, false);
  impl->stat_skip = impl->stat_intra = impl->stat_inter = 0;
  impl->stat_sad = impl->stat_absmv = 0;
  if (intra)
    impl->stat_intra = (int)(impl->mb_w * impl->mb_h);
  if (intra) {
    impl->b_refs_on_gpu = false;
    impl->drop_preload();
  }
  write_vop_time(enc, impl, pic.display, intra ? 0 : 1);
  if (intra) {
    encode_i_vop_rc(enc, impl);
  } else {
    encode_p_vop(enc, impl);
  }
  impl->card_q2 = false;
  if (intra)
    clear_coloc(impl);
  finish_to_ready(enc, impl, intra ? 1 : 0, intra ? "I" : "P");
  impl->last_ref_display = pic.display;
}

static void encode_b_now(xvidgpu_encoder *enc, EncoderImpl *impl, const PendingPic &pic) {
  bind_pending_pic(impl, pic);
  impl->bs.reset();
  impl->qscale = impl->rc.q_for_b();
  apply_plate_q(impl, true);
  impl->stat_skip = impl->stat_intra = impl->stat_inter = 0;
  impl->stat_sad = impl->stat_absmv = 0;
  write_vop_time(enc, impl, pic.display, 2);
  encode_b_vop(enc, impl, pic.display);
  finish_to_ready(enc, impl, 0, "B");
}

static void start_anchor_me(EncoderImpl *impl, const PendingPic &pic);

static void produce_group(xvidgpu_encoder *enc, EncoderImpl *impl, bool flushing) {
  flush_host_recon(impl);
  if (impl->pending.empty())
    return;
  ensure_planes(impl, enc->params.width, enc->params.height);

  /* Also drain any pending speculative ME before encoding an I-VOP at pending[0]. */
  if (!impl->have_ref || want_i_display(impl, impl->pending[0].display) ||
      is_scene_cut(impl, 0)) {
    if (impl->me_launched && impl->gpu) {
      const int nmb = (int)(impl->mb_w * impl->mb_h);
      if (impl->mv_scratch.size() < (size_t)nmb * 2)
        impl->mv_scratch.resize((size_t)nmb * 2);
      if (impl->sad_scratch.size() < (size_t)nmb)
        impl->sad_scratch.resize((size_t)nmb);
      impl->gpu->finish_estimate_motion(impl->mv_scratch.data(), impl->sad_scratch.data());
      impl->me_launched = false;
      impl->chroma_gpu = false;
    }
    flush_host_recon(impl);
    if (impl->have_ref && !impl->rec_y.empty() &&
        card_changed(impl->pending[0].y(), impl->rec_y.data(),
                     (int)impl->width, (int)impl->height))
      impl->card_q2 = true;
    encode_anchor_now(enc, impl, impl->pending[0], true);
    impl->pic_free.push_back(std::move(impl->pending[0]));
    impl->pending.erase(impl->pending.begin());
    return;
  }

  const int maxb = impl->max_bframes;
  if (!flushing && (int)impl->pending.size() < maxb + 1)
    return;

  int n_b = (int)impl->pending.size() - 1;
  if (n_b > maxb) n_b = maxb;
  bool anchor_cut = false;
  for (int i = 1; i <= n_b; i++) {
    if (want_i_display(impl, impl->pending[(size_t)i].display)) {
      n_b = i;
      break;
    }
    if (is_scene_cut(impl, i)) {
      n_b = i;
      anchor_cut = true;
      break;
    }
  }

  for (int i = 0; i < n_b; i++) {
    if (impl->pending[(size_t)i].motion >= impl->b_motion_thresh) {
      n_b = i;
      anchor_cut = false;
      break;
    }
  }

  impl->card_q2 = false;
  if (impl->have_ref && !impl->rec_y.empty()) {
    const int pw = (int)impl->width, ph = (int)impl->height;
    const unsigned char *pref = impl->rec_y.data();
    for (int i = 0; i <= n_b; i++) {
      if (!card_changed(impl->pending[(size_t)i].y(), pref, pw, ph))
        continue;
      if (i == 0) {
        n_b = 0;
        anchor_cut = true;
        impl->card_q2 = true;
      } else {
        n_b = i - 1;
        anchor_cut = false;
      }
      break;
    }
  }

  const int anchor = n_b;
  const bool forced_i = want_i_display(impl, impl->pending[(size_t)anchor].display);
  const bool intra = forced_i || anchor_cut;
  const unsigned anchor_disp = impl->pending[(size_t)anchor].display;
  if (impl->me_launched) {
    if (intra || impl->me_launched_disp != anchor_disp || impl->me_launched_q != impl->rc.q) {
      const int nmb = (int)(impl->mb_w * impl->mb_h);
      if (impl->mv_scratch.size() < (size_t)nmb * 2)
        impl->mv_scratch.resize((size_t)nmb * 2);
      if (impl->sad_scratch.size() < (size_t)nmb)
        impl->sad_scratch.resize((size_t)nmb);
      impl->gpu->finish_estimate_motion(impl->mv_scratch.data(), impl->sad_scratch.data());
      impl->me_launched = false;
      impl->chroma_gpu = false;
    }
  }
  if (!intra && !impl->me_launched)
    start_anchor_me(impl, impl->pending[(size_t)anchor]);
  else if (intra)
    impl->me_launched = false;

  /* Keep past recon for B by swapping buffers; the anchor overwrites rec completely. */
  if (impl->last_y.size() == impl->rec_y.size() && !impl->last_y.empty() &&
      impl->last_u.size() == impl->rec_u.size() && impl->last_v.size() == impl->rec_v.size()) {
    impl->last_y.swap(impl->rec_y);
    impl->last_u.swap(impl->rec_u);
    impl->last_v.swap(impl->rec_v);
  } else {
    copy_i420(impl->last_y, impl->last_u, impl->last_v,
              impl->rec_y.data(), impl->rec_u.data(), impl->rec_v.data(),
              (int)impl->width, (int)impl->height);
  }
  impl->b_group_n = std::min(n_b, (int)GpuBackend::kBSlots);
  for (int i = 0; i < impl->b_group_n; i++)
    impl->b_group[i] = &impl->pending[(size_t)i];
  impl->b_fwd_tried = false;
  impl->b_gpu_fwd = impl->b_gpu_both = 0;
  /* A P anchor starts it right after its own ME (encode_p_vop). */
  if (intra)
    start_b_forward(impl);
  const unsigned past_disp = impl->last_ref_display;
  encode_anchor_now(enc, impl, impl->pending[(size_t)anchor], intra);
  impl->future_ref_display = impl->last_ref_display;
  impl->last_ref_display = past_disp;
  start_b_backward_one(impl, 0);

  for (int i = 0; i < n_b; i++) {
    if (i < impl->b_group_n)
      start_b_backward_one(impl, i);
    impl->b_slot = i < impl->b_group_n ? i : -1;
    encode_b_now(enc, impl, impl->pending[(size_t)i]);
  }
  impl->b_slot = -1;
  impl->b_group_n = 0;

  impl->last_ref_display = impl->future_ref_display;
  for (int i = 0; i < n_b + 1; i++)
    impl->pic_free.push_back(std::move(impl->pending[(size_t)i]));
  impl->pending.erase(impl->pending.begin(), impl->pending.begin() + n_b + 1);
}

static int emit_delayed(xvidgpu_encoder *enc, EncoderImpl *impl, xvidgpu_output *out, bool flushing) {
  if (pop_ready(impl, out))
    return 0;
  produce_group(enc, impl, flushing);
  if (flushing) {
    while (!impl->pending.empty() && impl->ready_r >= impl->ready.size())
      produce_group(enc, impl, true);
  }
  pop_ready(impl, out);
  return 0;
}

/* XviD MEanalysis in spirit: a cheap ME on a 2x downscale tells how predictable the frame
 * is from its neighbour; produce_group shortens B runs on poorly predictable motion. */
static void down2x2(const unsigned char *y, int w, int hw, int hh, unsigned char *dst, int nthreads) {
  parallel_static(nthreads, hh, [&](int a, int b) {
    const __m128i two = _mm_set1_epi32(2);
    const __m128i ones = _mm_set1_epi16(1);
    const __m128i zero = _mm_setzero_si128();
    for (int j = a; j < b; j++) {
      const unsigned char *r0 = y + (size_t)(2 * j) * w;
      const unsigned char *r1 = r0 + w;
      unsigned char *d = dst + (size_t)j * hw;
      int i = 0;
      for (; i + 8 <= hw; i += 8) {
        const __m128i a8 = _mm_loadu_si128((const __m128i *)(r0 + 2 * i));
        const __m128i b8 = _mm_loadu_si128((const __m128i *)(r1 + 2 * i));
        const __m128i sl = _mm_add_epi16(_mm_unpacklo_epi8(a8, zero), _mm_unpacklo_epi8(b8, zero));
        const __m128i sh = _mm_add_epi16(_mm_unpackhi_epi8(a8, zero), _mm_unpackhi_epi8(b8, zero));
        const __m128i suml = _mm_srli_epi32(_mm_add_epi32(_mm_madd_epi16(sl, ones), two), 2);
        const __m128i sumh = _mm_srli_epi32(_mm_add_epi32(_mm_madd_epi16(sh, ones), two), 2);
        const __m128i packed = _mm_packus_epi16(_mm_packs_epi32(suml, sumh), zero);
        _mm_storel_epi64((__m128i *)(d + i), packed);
      }
      for (; i < hw; i++)
        d[i] = (unsigned char)((r0[2 * i] + r0[2 * i + 1] + r1[2 * i] + r1[2 * i + 1] + 2) >> 2);
    }
  });
}

static int motion_score(EncoderImpl *impl, const unsigned char *y, int w, int h, int nthreads) {
  const int hw = w / 2, hh = h / 2;
  impl->half_plane.resize((size_t)hw * hh);
  down2x2(y, w, hw, hh, impl->half_plane.data(), nthreads);
  int score = 0;
  const int bw = hw / 16, bh = hh / 16;
  if (impl->prev_half.size() == impl->half_plane.size() && bw > 0 && bh > 0) {
    impl->half_mv.resize((size_t)bw * bh * 2);
    impl->half_sad.resize((size_t)bw * bh);
    me_cpu(impl->half_plane.data(), impl->prev_half.data(), bw * 16, bh * 16, hw,
           impl->half_mv.data(), impl->half_sad.data(), 16, 2, nthreads, impl->nthreads > 1);
    long long sum = 0;
    for (int s : impl->half_sad)
      sum += s;
    score = (int)(sum * 16 / ((long long)bw * bh * 256));
  }
  impl->prev_half.swap(impl->half_plane);
  return score;
}

static void start_anchor_me(EncoderImpl *impl, const PendingPic &pic) {
  impl->me_launched = false;
  impl->chroma_gpu = false;
  if (impl->env_cpu_me || !impl->gpu || !impl->gpu->supports_me() || !impl->gpu_ref_ready)
    return;
  const int w = (int)impl->width, h = (int)impl->height;
  const int nmb = (int)(impl->mb_w * impl->mb_h);
  if (impl->mv_scratch.size() < (size_t)nmb * 2)
    impl->mv_scratch.resize((size_t)nmb * 2);
  if (impl->sad_scratch.size() < (size_t)nmb)
    impl->sad_scratch.resize((size_t)nmb);
  const int ch = impl->env_gpu_rd && !impl->env_mv0 ? impl->mv_lambda * impl->rc.q : -1;
  impl->me_launched = impl->gpu->start_estimate_motion(
      pic.y(), nullptr, w, h, w, 48, std::min(16 * impl->rc.q, 240),
      impl->env_gpu_rd ? pic.u() : nullptr, impl->env_gpu_rd ? pic.v() : nullptr, ch,
      pic.device.get());
  impl->chroma_gpu = impl->me_launched && ch >= 0;
  impl->me_launched_disp = pic.display;
  impl->me_launched_q = impl->rc.q;
}

static void maybe_speculate_anchor_me(EncoderImpl *impl, const PendingPic &pic) {
  const int maxb = impl->max_bframes;
  if (maxb <= 0 || !impl->have_ref || impl->me_launched || (int)impl->pending.size() != maxb)
    return;
  if (want_i_display(impl, pic.display))
    return;
  for (int i = 0; i < maxb; i++) {
    const PendingPic &b = impl->pending[(size_t)i];
    if (want_i_display(impl, b.display) || b.motion >= impl->b_motion_thresh)
      return;
    if (b.cut_gen == impl->ref_gen && b.cut_val)
      return;
  }
  start_anchor_me(impl, pic);
}

static PendingPic take_pic(EncoderImpl *impl) {
  if (impl->pic_free.empty())
    return {};
  PendingPic pic = std::move(impl->pic_free.back());
  impl->pic_free.pop_back();
  return pic;
}

static int ingest_frame(xvidgpu_encoder *enc, EncoderImpl *impl, const xvidgpu_frame *frame) {
  const unsigned w = enc->params.width, h = enc->params.height;
  ensure_planes(impl, w, h);
  PendingPic pic = take_pic(impl);
  pic.future = -1;
  pic.display = impl->next_display++;
  pic.cut_gen = -1;
  const int sy = frame->stride_y ? frame->stride_y : (int)w;
  const int su = frame->stride_u ? frame->stride_u : (int)(w / 2);
  const int sv = frame->stride_v ? frame->stride_v : (int)(w / 2);
  ProfScope ps(kProfIngest);
  pic.allocate(w, h);
  const bool packed = frame->y && frame->u && frame->v && sy == (int)w && su == (int)(w / 2) &&
                      sv == (int)(w / 2);
  if (packed) {
    std::memcpy(pic.y(), frame->y, pic.ysz);
    std::memcpy(pic.u(), frame->u, pic.uvsz);
    std::memcpy(pic.v(), frame->v, pic.uvsz);
  } else {
    auto copy_rows = [](unsigned char *dst, int dw, int dh, const unsigned char *src, int stride,
                        int fill) {
      if (!src) {
        std::memset(dst, fill, (size_t)dw * (size_t)dh);
        return;
      }
      for (int y = 0; y < dh; y++)
        std::memcpy(dst + (size_t)y * dw, src + (size_t)y * stride, (size_t)dw);
    };
    copy_rows(pic.y(), (int)w, (int)h, frame->y, sy, 128);
    copy_rows(pic.u(), (int)(w / 2), (int)(h / 2), frame->u, su, 128);
    copy_rows(pic.v(), (int)(w / 2), (int)(h / 2), frame->v, sv, 128);
  }
  ps.lap(kProfMotion);
  maybe_speculate_anchor_me(impl, pic);
  pic.use_preload = impl->pre_armed && frame->y == impl->pre_y;
  pic.motion = motion_score(impl, pic.y(), (int)w, (int)h, impl->nthreads);
  if (impl->env_stats)
    std::fprintf(stderr, "motion f%u %d\n", pic.display, pic.motion);
  impl->pending.push_back(std::move(pic));
  return 0;
}

static int encode_frame(xvidgpu_encoder *enc, const xvidgpu_frame *frame, xvidgpu_output *out,
                        unsigned char *device = nullptr);

unsigned char *reserve_scaled_frames(xvidgpu_encoder *enc, size_t bytes) {
  EncoderImpl *impl = enc->impl;
  if (!bytes || impl->env_cpu_me || !impl->gpu || !impl->gpu->supports_me())
    return nullptr;
  impl->scaled_frames = impl->gpu->alloc(bytes);
  return impl->scaled_frames ? static_cast<unsigned char *>(impl->scaled_frames->ptr()) : nullptr;
}

bool pin_frame(xvidgpu_encoder *enc, void *p, size_t n) {
  return enc && enc->impl && enc->impl->gpu && enc->impl->gpu->pin_host(p, n);
}

bool warm_pic_pool(xvidgpu_encoder *enc, bool pin) {
  if (!enc || !enc->impl)
    return false;
  EncoderImpl *impl = enc->impl;
  const unsigned w = enc->params.width, h = enc->params.height;
  if (w < 16 || h < 16 || impl->max_bframes <= 0)
    return pin;
  bool pinned = pin;
  const int need = impl->max_bframes + 2;
  while ((int)impl->pic_free.size() < need) {
    PendingPic pic;
    pic.allocate(w, h);
    if (pin && !pin_frame(enc, pic.buf.data(), pic.buf.size()))
      pinned = false;
    impl->pic_free.push_back(std::move(pic));
  }
  return pinned;
}

/* SD file jobs have one ordered reader. Only it uses the half-resolution
 * scratch. Keep the same row predictors as the synchronous frame API. */
int prefetch_motion(xvidgpu_encoder *enc, const unsigned char *y) {
  EncoderImpl *impl = enc->impl;
  const unsigned w = enc->params.width, h = enc->params.height;
  if (impl->max_bframes <= 0 || (size_t)w * h > 720u * 576u)
    return -1;
  return motion_score(impl, y, (int)w, (int)h, 1);
}

/* Job path: the contiguous I420 buffer becomes the pending frame. The vector handed back
 * is storage the caller fills with the next frame. */
int encode_exchange(xvidgpu_encoder *enc, std::vector<unsigned char> &yuv, int motion, int future,
                    std::shared_ptr<unsigned char> device, xvidgpu_output *out) {
  if (!enc || !out || !enc->impl)
    return -1;
  EncoderImpl *impl = enc->impl;
  ProfScope prof(kProfTotal);
  const unsigned w = enc->params.width, h = enc->params.height;
  const size_t ysz = (size_t)w * (size_t)h;
  const size_t framesz = ysz + ysz / 2;
  if (w < 16 || h < 16 || (w % 16) || (h % 16) || yuv.size() != framesz)
    return -2;
  if (impl->max_bframes <= 0) {
    xvidgpu_frame fr = {};
    fr.y = yuv.data();
    fr.u = yuv.data() + ysz;
    fr.v = fr.u + ysz / 4;
    fr.stride_y = (int)w;
    fr.stride_u = (int)(w / 2);
    fr.stride_v = fr.stride_u;
    return encode_frame(enc, &fr, out, device.get());
  }
  ensure_planes(impl, w, h);
  PendingPic pic = take_pic(impl);
  pic.display = impl->next_display++;
  pic.cut_gen = -1;
  pic.ysz = ysz;
  pic.uvsz = ysz / 4;
  pic.buf.swap(yuv);
  pic.future = future;
  pic.device = std::move(device);
  if (yuv.size() != framesz)
    yuv.resize(framesz);
  {
    ProfScope ps(kProfIngest);
    ps.lap(kProfMotion);
    maybe_speculate_anchor_me(impl, pic);
    pic.use_preload = false;
    pic.motion = motion >= 0 ? motion : motion_score(impl, pic.y(), (int)w, (int)h, impl->nthreads);
  }
  if (impl->env_stats)
    std::fprintf(stderr, "motion f%u %d\n", pic.display, pic.motion);
  impl->pending.push_back(std::move(pic));
  return emit_delayed(enc, impl, out, false);
}

static int encode_frame(xvidgpu_encoder *enc, const xvidgpu_frame *frame, xvidgpu_output *out,
                        unsigned char *device) {
  EncoderImpl *impl = enc->impl;
  const unsigned w = enc->params.width;
  const unsigned h = enc->params.height;
  if (w < 16 || h < 16 || (w % 16) != 0 || (h % 16) != 0)
    return -2;
  if (impl->max_bframes > 0) {
    if (ingest_frame(enc, impl, frame) != 0)
      return -2;
    return emit_delayed(enc, impl, out, false);
  }

  impl->width = w;
  impl->height = h;
  impl->mb_w = w / 16;
  impl->mb_h = h / 16;
  if (impl->rec_y.size() != w * h) {
    impl->rec_y.assign(w * h, 128);
    impl->rec_u.assign((w / 2) * (h / 2), 128);
    impl->rec_v.assign((w / 2) * (h / 2), 128);
    impl->dc_lum_stride = (int)impl->mb_w * 2 + 1;
    impl->dc_lum.assign((size_t)(impl->mb_h * 2 + 1) * impl->dc_lum_stride, 1024);
    impl->dc_cb.assign((size_t)(impl->mb_h + 1) * (impl->mb_w + 1), 1024);
    impl->dc_cr = impl->dc_cb;
    impl->have_ref = false;
    impl->gpu_ref_ready = false;
  }

  const int sy = frame->stride_y ? frame->stride_y : (int)w;
  const int su = frame->stride_u ? frame->stride_u : (int)(w / 2);
  const int sv = frame->stride_v ? frame->stride_v : (int)(w / 2);
  const bool packed = frame->y && frame->u && frame->v &&
                      sy == (int)w && su == (int)(w / 2) && sv == (int)(w / 2);
  if (packed) {
    impl->pic_y = frame->y;
    impl->pic_u = frame->u;
    impl->pic_v = frame->v;
  } else {
    fill_plane(impl->cur_y, (int)w, (int)h, frame->y, sy, 128);
    fill_plane(impl->cur_u, (int)(w / 2), (int)(h / 2), frame->u, su, 128);
    fill_plane(impl->cur_v, (int)(w / 2), (int)(h / 2), frame->v, sv, 128);
    impl->pic_y = impl->cur_y.data();
    impl->pic_u = impl->cur_u.data();
    impl->pic_v = impl->cur_v.data();
  }

  impl->bs.reset();

  const unsigned tir = enc->params.fps_num ? enc->params.fps_num : 25;
  const unsigned tinc = enc->params.fps_den ? enc->params.fps_den : 1;
  const int tbits = mpeg4_time_increment_bits(tir);

  if (!enc->vol_written) {
    Mpeg4VolConfig vol = {};
    vol.width = w;
    vol.height = h;
    vol.time_increment_resolution = tir;
    vol.fixed_vop_time_increment = tinc;
    vol.profile_level = mpeg4_profile_level_indication(
        enc->params.profile, enc->params.level, w, h, enc->params.bitrate_kbps);
    vol.low_delay = impl->max_bframes > 0 ? 0 : 1;
    write_vol(impl->bs, vol);
    write_encoder_user_data(impl->bs, xvidgpu_version());
    enc->vol_written = true;
  }

  const unsigned ticks = enc->frame_count * tinc;
  const unsigned time_div = tir ? (ticks / tir) : 0;
  const unsigned time_mod = tir ? (ticks % tir) : 0;
  const unsigned modulo = (unsigned)std::max(0, (int)time_div - impl->last_time_base);
  impl->last_time_base = (int)time_div;

  bool intra = !impl->have_ref || want_i_display(impl, enc->frame_count);
  impl->use_preload = impl->pre_armed && frame->y == impl->pre_y;
  impl->me_launched = false;
  if (!intra && !impl->use_preload && !impl->env_cpu_me && impl->gpu && impl->gpu->supports_me()) {
    const int nmb = (int)(impl->mb_w * impl->mb_h);
    if (impl->mv_scratch.size() < (size_t)nmb * 2)
      impl->mv_scratch.resize((size_t)nmb * 2);
    if (impl->sad_scratch.size() < (size_t)nmb)
      impl->sad_scratch.resize((size_t)nmb);
    if (!impl->gpu_ref_ready) {
      impl->gpu_ref_ready = impl->gpu->upload_reference(
          impl->rec_y.data(), impl->env_gpu_rd ? impl->rec_u.data() : nullptr,
          impl->env_gpu_rd ? impl->rec_v.data() : nullptr, (int)w, (int)h, (int)w);
      if (impl->gpu_ref_ready)
        impl->ref_gen++;
    }
    const int ch_lambda =
        impl->env_gpu_rd && !impl->env_mv0 ? impl->mv_lambda * impl->rc.q : -1;
    impl->me_launched = impl->gpu->start_estimate_motion(
        impl->pic_y, nullptr, (int)w, (int)h, (int)w, 48, std::min(16 * impl->rc.q, 240),
        impl->env_gpu_rd ? impl->pic_u : nullptr, impl->env_gpu_rd ? impl->pic_v : nullptr,
        ch_lambda, device);
    impl->chroma_gpu = impl->me_launched && ch_lambda >= 0;
  }
  /* IPPP bypasses produce_group(). Consume the previous P's asynchronous
   * recon before comparing it with this picture, or every comparison uses
   * the last I-VOP and triggers spurious cuts on gradual motion. */
  flush_host_recon(impl);
  if (!intra && impl->have_ref) {
    /* Smash cut / ad card. Overlaps GPU ME. Ride ~2500; 4000 fired every ride frame. */
    const int cut_sad = avg_colocated_sad(impl->pic_y, impl->rec_y.data(),
                                          (int)w, (int)h, impl->nthreads);
    if (cut_sad > 8000)
      intra = true;
  }
  if (!intra && impl->have_ref &&
      card_changed(impl->pic_y, impl->rec_y.data(), (int)w, (int)h)) {
    intra = true;
    impl->card_q2 = true;
  }
  if (intra && impl->me_launched) {
    impl->gpu->finish_estimate_motion(impl->mv_scratch.data(), impl->sad_scratch.data());
    impl->me_launched = false;
    impl->chroma_gpu = false;
  }
  if (intra)
    impl->drop_preload();
  impl->qscale = intra ? impl->rc.q_for_intra() : impl->rc.q;
  if (impl->rc.enabled && impl->gpu->motion_quality) {
    const int motion = motion_score(impl, impl->pic_y, (int)w, (int)h, impl->nthreads);
    if (!intra)
      impl->qscale = motion_quant(impl->rc, motion);
  }
  apply_plate_q(impl, false);
  impl->stat_skip = impl->stat_intra = impl->stat_inter = 0;
  impl->stat_sad = impl->stat_absmv = 0;
  if (intra)
    impl->stat_intra = (int)(impl->mb_w * impl->mb_h);

  impl->hdr.coding_type = intra ? 0 : 1;
  impl->hdr.modulo = modulo;
  impl->hdr.time_mod = time_mod;
  impl->hdr.tbits = tbits;
  if (intra) {
    encode_i_vop_rc(enc, impl);
  } else {
    encode_p_vop(enc, impl);
  }
  impl->card_q2 = false;

  finish_frame(enc, impl, out, intra ? 1 : 0);
  if (const char *dump = std::getenv("XVIDGPU_DUMP_RECON")) {
    flush_host_recon(impl);
    char path[1024];
    std::snprintf(path, sizeof(path), "%s.%u.yuv", dump, enc->frame_count ? enc->frame_count - 1 : 0);
    if (FILE *df = std::fopen(path, "wb")) {
      std::fwrite(impl->rec_y.data(), 1, impl->rec_y.size(), df);
      std::fwrite(impl->rec_u.data(), 1, impl->rec_u.size(), df);
      std::fwrite(impl->rec_v.data(), 1, impl->rec_v.size(), df);
      std::fclose(df);
    }
  }
  return 0;
}

}  // namespace xvidgpu

extern "C" {

xvidgpu_encoder *xvidgpu_encoder_create(const xvidgpu_params *params) {
  return xvidgpu_encoder_create_ex(params, 0);
}

xvidgpu_encoder *xvidgpu_encoder_create_ex(const xvidgpu_params *params, unsigned flags) {
  if (flags & ~XVIDGPU_MOTION_QUALITY)
    return nullptr;
  if (!params || params->width == 0 || params->height == 0)
    return nullptr;
  if ((params->width % 16) != 0 || (params->height % 16) != 0)
    return nullptr;
  xvidgpu_encoder *enc = (xvidgpu_encoder *)malloc(sizeof(xvidgpu_encoder));
  if (!enc) return nullptr;
  enc->params = *params;
  xvidgpu::mpeg4_snap_ntsc_rate(&enc->params.fps_num, &enc->params.fps_den);
  enc->vol_written = false;
  enc->frame_count = 0;
  enc->impl = new (std::nothrow) xvidgpu::EncoderImpl();
  if (!enc->impl) {
    free(enc);
    return nullptr;
  }
  enc->impl->keyint = params->keyint > 0 ? params->keyint : 100;
  enc->impl->max_bframes = params->max_bframes;
  if (enc->impl->max_bframes < 0)
    enc->impl->max_bframes = 0;
  if (enc->impl->max_bframes > 4)
    enc->impl->max_bframes = 4;
  if (enc->impl->keyint > 1 && enc->impl->max_bframes >= enc->impl->keyint)
    enc->impl->max_bframes = enc->impl->keyint - 1;
  if (const char *v = std::getenv("XVIDGPU_RCWIN"))
    enc->impl->rc.long_window_sec = std::atof(v);
  enc->impl->rc.init(enc->params.bitrate_kbps,
                     enc->params.fps_num ? enc->params.fps_num : 25,
                     enc->params.fps_den ? enc->params.fps_den : 1,
                     params->width, params->height, enc->impl->keyint,
                     enc->impl->max_bframes);
  if (const char *v = std::getenv("XVIDGPU_QMIN"))
    enc->impl->rc.min_q = std::atoi(v);
  if (const char *v = std::getenv("XVIDGPU_IQMIN"))
    enc->impl->rc.i_min_q = std::atoi(v);
  if (const char *v = std::getenv("XVIDGPU_QC"))
    enc->impl->rc.qcomp = std::atof(v);
  if (const char *v = std::getenv("XVIDGPU_STEP"))
    enc->impl->rc.step_frac = std::atof(v);
  if (const char *v = std::getenv("XVIDGPU_BANK"))
    enc->impl->rc.bank_frac = std::atof(v);
  if (const char *v = std::getenv("XVIDGPU_CUTEXP"))
    enc->impl->rc.cut_exp = std::atof(v);
  if (const char *bq = std::getenv("XVIDGPU_BQ"))
    enc->impl->rc.b_mode = std::atoi(bq);
  if (const char *fq = std::getenv("XVIDGPU_FIXQ")) {
    enc->impl->rc.enabled = false;
    enc->impl->rc.q = std::atoi(fq);
  }
  enc->impl->qscale = enc->impl->rc.q;
  enc->impl->env_dc_only = std::getenv("XVIDGPU_DC_ONLY") != nullptr;
  enc->impl->env_cpu_me = std::getenv("XVIDGPU_CPU_ME") != nullptr;
  /* GPU scores inter candidates and keeps their H.263 levels. CPU trellis of every
   * candidate was the slow part; XVIDGPU_CPU_RD=1 restores that path. */
  enc->impl->env_gpu_rd = std::getenv("XVIDGPU_CPU_RD") == nullptr;
  enc->impl->env_cpu_recon = std::getenv("XVIDGPU_CPU_RECON") != nullptr;
  enc->impl->env_mv0 = std::getenv("XVIDGPU_MV0") != nullptr;
  enc->impl->env_p_skip = std::getenv("XVIDGPU_P_SKIP") != nullptr;
  enc->impl->env_no_intra_p = std::getenv("XVIDGPU_NO_INTRA_P") != nullptr;
  enc->impl->env_stats = std::getenv("XVIDGPU_STATS") != nullptr;
  enc->impl->env_gpu_bchroma = std::getenv("XVIDGPU_GPU_BCHROMA") != nullptr;
  enc->impl->env_cpu_bvop = std::getenv("XVIDGPU_CPU_BVOP") != nullptr;
  if (const char *dz = std::getenv("XVIDGPU_DZ"))
    enc->impl->inter_deadzone = (float)std::atof(dz);
  if (const char *tk = std::getenv("XVIDGPU_TK"))
    enc->impl->trellis_k = (float)std::atof(tk);
  if (const char *rk = std::getenv("XVIDGPU_RDK"))
    enc->impl->rd_k = (float)std::atof(rk);
  if (const char *bt = std::getenv("XVIDGPU_BT"))
    enc->impl->b_motion_thresh = std::atoi(bt);
  if (const char *ml = std::getenv("XVIDGPU_MVL"))
    enc->impl->mv_lambda = std::atoi(ml);
  if (const char *dbg = std::getenv("XVIDGPU_DEBUG_MB"))
    enc->impl->env_debug_mb = std::atoi(dbg);
  enc->impl->gpu = xvidgpu::create_cuda_backend();
  const bool cuda_sd = enc->impl->gpu && enc->impl->gpu->supports_me() &&
      !enc->impl->env_cpu_me && enc->impl->env_gpu_rd && !enc->impl->env_cpu_bvop &&
      (size_t)params->width * params->height <= 720u * 576u;
  enc->impl->nthreads = xvidgpu::choose_thread_count(cuda_sd);
  if (enc->impl->gpu && enc->impl->gpu->supports_dct())
    xvidgpu::g_backend_name = "cuda";
  if (!enc->impl->gpu)
    enc->impl->gpu = xvidgpu::create_null_backend();
  enc->impl->gpu->motion_quality = (flags & XVIDGPU_MOTION_QUALITY) != 0;
  return enc;
}

void xvidgpu_encoder_destroy(xvidgpu_encoder *enc) {
  xvidgpu::prof_report();
  if (enc) {
    if (enc->impl) delete enc->impl;
    free(enc);
  }
}

void xvidgpu_hint_next_frame(xvidgpu_encoder *enc, const xvidgpu_frame *frame) {
  if (!enc || !enc->impl || !frame || !frame->y || !frame->u || !frame->v)
    return;
  xvidgpu::EncoderImpl *impl = enc->impl;
  impl->hint_u = frame->u;
  impl->hint_v = frame->v;
  impl->hint_y.store(frame->y, std::memory_order_release);
}

int xvidgpu_encode(xvidgpu_encoder *enc, const xvidgpu_frame *frame, xvidgpu_output *out) {
  if (!enc || !out || !enc->impl) return -1;
  if (!frame) {
    out->data = nullptr;
    out->size = 0;
    out->keyframe = 0;
    return 0;
  }
  xvidgpu::ProfScope prof(xvidgpu::kProfTotal);
  return xvidgpu::encode_frame(enc, frame, out);
}

int xvidgpu_flush(xvidgpu_encoder *enc, xvidgpu_output *out) {
  if (!enc || !out || !enc->impl) return -1;
  xvidgpu::ProfScope prof(xvidgpu::kProfTotal);
  if (enc->impl->max_bframes > 0)
    return xvidgpu::emit_delayed(enc, enc->impl, out, true);
  out->data = nullptr;
  out->size = 0;
  out->keyframe = 0;
  return 0;
}

const char *xvidgpu_version(void) {
  return XVIDGPU_VERSION;
}

const char *xvidgpu_backend_name(void) {
  return xvidgpu::g_backend_name;
}

int xvidgpu_encoder_threads(const xvidgpu_encoder *enc) {
  return (enc && enc->impl) ? enc->impl->nthreads : 0;
}

}






























