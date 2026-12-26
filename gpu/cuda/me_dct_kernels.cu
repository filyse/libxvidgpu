#include "me_dct_kernels.cuh"
#include "gpu_backend.hpp"
#include <cuda_runtime.h>
#include <climits>
#include <cstdio>

namespace xvidgpu {
namespace cuda {

#define CHECK_CUDA(call) do { \
  cudaError_t _e = (call); \
  if (_e != cudaSuccess) \
    std::fprintf(stderr, "xvidgpu CUDA: %s\n", cudaGetErrorString(_e)); \
} while (0)

__device__ int sad16_shared(const unsigned char cur[256],
                            const unsigned char *__restrict__ ref,
                            int stride, int rx, int ry) {
  int s = 0;
#pragma unroll
  for (int y = 0; y < 16; y++) {
    const unsigned char *r = ref + (ry + y) * stride + rx;
    const unsigned char *c = cur + y * 16;
#pragma unroll
    for (int x = 0; x < 16; x += 4) {
      const unsigned int cv = (unsigned int)c[x] |
                              ((unsigned int)c[x + 1] << 8) |
                              ((unsigned int)c[x + 2] << 16) |
                              ((unsigned int)c[x + 3] << 24);
      const unsigned int rv = (unsigned int)r[x] |
                              ((unsigned int)r[x + 1] << 8) |
                              ((unsigned int)r[x + 2] << 16) |
                              ((unsigned int)r[x + 3] << 24);
      const unsigned int d = __vabsdiffu4(cv, rv);
      s += (int)(d & 255u) + (int)((d >> 8) & 255u) +
           (int)((d >> 16) & 255u) + (int)((d >> 24) & 255u);
    }
  }
  return s;
}

__device__ int clip_xy(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

__device__ unsigned load4(const unsigned char *p) {
  return (unsigned)p[0] | ((unsigned)p[1] << 8) | ((unsigned)p[2] << 16) | ((unsigned)p[3] << 24);
}

/* (a+b+1)>>1 per byte, no cross-byte carry. */
__device__ unsigned uavg2(unsigned a, unsigned b) {
  return (a | b) - (((a ^ b) >> 1) & 0x7f7f7f7fu);
}

/* (a+b+c+d+2)>>2 per byte. Sums stay in 16-bit lanes so bytes do not spill. */
__device__ unsigned qavg4(unsigned a, unsigned b, unsigned c, unsigned d) {
  const unsigned m = 0x00ff00ffu;
  const unsigned e = (a & m) + (b & m) + (c & m) + (d & m);
  const unsigned o = ((a >> 8) & m) + ((b >> 8) & m) + ((c >> 8) & m) + ((d >> 8) & m);
  const unsigned el = ((e & 0xffffu) + 2u) >> 2;
  const unsigned eh = ((e >> 16) + 2u) >> 2;
  const unsigned ol = ((o & 0xffffu) + 2u) >> 2;
  const unsigned oh = ((o >> 16) + 2u) >> 2;
  return (el & 255u) | ((ol & 255u) << 8) | ((eh & 255u) << 16) | ((oh & 255u) << 24);
}

/* rounding_type=0: (a+b+1)>>1 ; both-odd: (a+b+c+d+2)>>2.
 * 8 of the 256 pixels of a 16x16 candidate (row lane/2, half lane&1), same rounding and edge
 * clamping as sad16_hp. A warp sums one candidate. */
__device__ int sad8_hp_part(const unsigned char cur[256], const unsigned char *__restrict__ ref,
                            int stride, int w, int h, int x0, int y0, int hx, int hy, int lane) {
  const int y = lane >> 1, xs = (lane & 1) * 8;
  const bool inside = x0 >= 0 && y0 >= 0 && x0 + 16 + hx <= w && y0 + 16 + hy <= h;
  int s = 0;
  if (inside) {
    const unsigned char *crow = cur + y * 16 + xs;
    const unsigned char *p = ref + (y0 + y) * stride + (x0 + xs);
    const unsigned char *p1 = p + stride;
    unsigned r0, r1;
    if (!hx && !hy) {
      r0 = load4(p);
      r1 = load4(p + 4);
    } else if (hx && !hy) {
      r0 = uavg2(load4(p), load4(p + 1));
      r1 = uavg2(load4(p + 4), load4(p + 5));
    } else if (!hx && hy) {
      r0 = uavg2(load4(p), load4(p1));
      r1 = uavg2(load4(p + 4), load4(p1 + 4));
    } else {
      r0 = qavg4(load4(p), load4(p + 1), load4(p1), load4(p1 + 1));
      r1 = qavg4(load4(p + 4), load4(p + 5), load4(p1 + 4), load4(p1 + 5));
    }
    s = __vsadu4(load4(crow), r0) + __vsadu4(load4(crow + 4), r1);
  } else {
    for (int x = xs; x < xs + 8; x++) {
      const int xa = clip_xy(x0 + x, 0, w - 1), ya = clip_xy(y0 + y, 0, h - 1);
      const int xb = clip_xy(x0 + x + 1, 0, w - 1), yb = clip_xy(y0 + y + 1, 0, h - 1);
      const int a = ref[ya * stride + xa];
      const int b = ref[ya * stride + xb];
      const int c = ref[yb * stride + xa];
      const int d = ref[yb * stride + xb];
      int v;
      if (hx && hy) v = (a + b + c + d + 2) >> 2;
      else if (hx) v = (a + b + 1) >> 1;
      else if (hy) v = (a + c + 1) >> 1;
      else v = a;
      const int cv = cur[y * 16 + x];
      s += cv > v ? cv - v : v - cv;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    s += __shfl_down_sync(0xffffffffu, s, o);
  return s;
}

/* The 8 neighbours of a centre, in the raster order the serial refinement used. */
__constant__ int kNb[8][2] = {{-1, -1}, {0, -1}, {1, -1}, {-1, 0}, {1, 0}, {-1, 1}, {0, 1}, {1, 1}};

/* Search window for range 48: 16 + 2*48 rows; the pitch leaves room for the 5th word read. */
constexpr int kWin = 112;
constexpr int kWinPitch = kWin + 4;

/* One block per MB, 256 threads. Each thread owns a slice of the search window. */
__global__ void me_mb_kernel(const unsigned char *__restrict__ cur,
                             const unsigned char *__restrict__ ref,
                             int width, int height, int stride, int range,
                             int skip_sad,
                             int *__restrict__ mv_out, int *__restrict__ sad_out) {
  const int mx = (int)blockIdx.x;
  const int my = (int)blockIdx.y;
  const int mb_w = width >> 4;
  const int tid = (int)threadIdx.x;
  const int bx = mx * 16;
  const int by = my * 16;

  __shared__ unsigned char sh_cur[256];
  __shared__ int sh_sad[256], sh_dx[256], sh_dy[256];
  __shared__ int sh_sad0;

  const int pix0 = cur[(by + (tid >> 4)) * stride + bx + (tid & 15)];
  sh_cur[tid] = (unsigned char)pix0;
  {
    const int r0 = ref[(by + (tid >> 4)) * stride + bx + (tid & 15)];
    int d0 = pix0 > r0 ? pix0 - r0 : r0 - pix0;
    for (int off = 16; off > 0; off >>= 1)
      d0 += __shfl_xor_sync(0xffffffffu, d0, off);
    if ((tid & 31) == 0)
      sh_sad[tid >> 5] = d0;
  }
  __syncthreads();
  if (tid == 0) {
    sh_sad0 = sh_sad[0] + sh_sad[1] + sh_sad[2] + sh_sad[3] +
              sh_sad[4] + sh_sad[5] + sh_sad[6] + sh_sad[7];
  }
  __syncthreads();
  /* The pole test runs only when the block would have been forced to MV 0. A moving
   * block never enters, so the extra syncs stay off the common path. */
  if (sh_sad0 <= skip_sad) {
    int pix = sh_cur[tid];
    int lo = pix, hi = pix;
    for (int off = 16; off > 0; off >>= 1) {
      lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, off));
      hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, off));
    }
    __shared__ int wlo[8];
    __shared__ int whi[8];
    __shared__ int sh_span, sh_poles;
    if ((tid & 31) == 0) {
      wlo[tid >> 5] = lo;
      whi[tid >> 5] = hi;
    }
    __syncthreads();
    if (tid == 0) {
      int a = wlo[0], b = whi[0];
      for (int k = 1; k < 8; k++) {
        a = min(a, wlo[k]);
        b = max(b, whi[k]);
      }
      sh_span = b - a;
      sh_poles = a;
      wlo[0] = b;
    }
    __syncthreads();
    const int span = sh_span;
    const int plo = sh_poles, phi = wlo[0];
    const bool pole = span >= 32 && ((pix - plo) <= 24 || (phi - pix) <= 24);
    int pc = __popc(__ballot_sync(0xffffffffu, pole));
    if ((tid & 31) == 0)
      whi[tid >> 5] = pc;
    __syncthreads();
    if (tid == 0) {
      int s = 0;
      for (int k = 0; k < 8; k++)
        s += whi[k];
      sh_poles = s;
    }
    __syncthreads();
    if (!(span >= 32 && sh_poles >= 192)) {
      if (tid == 0) {
        const int idx = my * mb_w + mx;
        mv_out[idx * 2] = 0;
        mv_out[idx * 2 + 1] = 0;
        if (sad_out)
          sad_out[idx] = sh_sad0;
      }
      return;
    }
  }

  const int min_dx = (-bx > -range) ? -bx : -range;
  const int max_dx = (width - 16 - bx < range) ? (width - 16 - bx) : range;
  const int min_dy = (-by > -range) ? -by : -range;
  const int max_dy = (height - 16 - by < range) ? (height - 16 - by) : range;

  const int nxc = ((max_dx - min_dx) >> 1) + 1;
  const int nyc = ((max_dy - min_dy) >> 1) + 1;
  const int npos = nxc * nyc;

  int best = sh_sad0;
  int bdx = 0, bdy = 0;
  const int win_w = max_dx - min_dx + 16, win_h = max_dy - min_dy + 16;
  if (win_w <= kWin && win_h <= kWin) {
    __shared__ __align__(16) unsigned char sh_win[kWinPitch * kWin];
    __shared__ unsigned int sh_curw[64];
    const unsigned char *wsrc = ref + (by + min_dy) * stride + bx + min_dx;
    for (int idx = tid; idx < win_h * 32; idx += 256) {
      const int r = idx >> 5;
      const int c = (idx & 31) * 4;
      unsigned char *dst = sh_win + r * kWinPitch;
      if (c + 4 <= win_w) {
        const unsigned v = load4(wsrc + r * stride + c);
        dst[c] = (unsigned char)v;
        dst[c + 1] = (unsigned char)(v >> 8);
        dst[c + 2] = (unsigned char)(v >> 16);
        dst[c + 3] = (unsigned char)(v >> 24);
      } else if (c < kWinPitch) {
        const unsigned char *src = wsrc + r * stride;
        for (int k = c; k < c + 4 && k < kWinPitch; k++)
          dst[k] = (k < win_w) ? src[k] : 0;
      }
    }
    if (tid < 64) {
      const unsigned char *c = sh_cur + (tid >> 2) * 16 + (tid & 3) * 4;
      sh_curw[tid] = (unsigned)c[0] | ((unsigned)c[1] << 8) | ((unsigned)c[2] << 16) |
                     ((unsigned)c[3] << 24);
    }
    __syncthreads();
    for (int p = tid; p < npos; p += 256) {
      const int ox = 2 * (p % nxc), oy = 2 * (p / nxc);
      const unsigned shift = (unsigned)(ox & 3) * 8u;
      const unsigned int *rw = (const unsigned int *)(sh_win + oy * kWinPitch + (ox & ~3));
      const int dx = min_dx + ox, dy = min_dy + oy;
      int s = 0;
#pragma unroll
      for (int y = 0; y < 4; y++) {
        const unsigned int *q = rw + y * (kWinPitch / 4);
        const unsigned a0 = q[0], a1 = q[1], a2 = q[2], a3 = q[3], a4 = q[4];
        s += __vsadu4(__funnelshift_r(a0, a1, shift), sh_curw[y * 4]);
        s += __vsadu4(__funnelshift_r(a1, a2, shift), sh_curw[y * 4 + 1]);
        s += __vsadu4(__funnelshift_r(a2, a3, shift), sh_curw[y * 4 + 2]);
        s += __vsadu4(__funnelshift_r(a3, a4, shift), sh_curw[y * 4 + 3]);
      }
      if (s > best)
        continue;
#pragma unroll
      for (int y = 4; y < 8; y++) {
        const unsigned int *q = rw + y * (kWinPitch / 4);
        const unsigned a0 = q[0], a1 = q[1], a2 = q[2], a3 = q[3], a4 = q[4];
        s += __vsadu4(__funnelshift_r(a0, a1, shift), sh_curw[y * 4]);
        s += __vsadu4(__funnelshift_r(a1, a2, shift), sh_curw[y * 4 + 1]);
        s += __vsadu4(__funnelshift_r(a2, a3, shift), sh_curw[y * 4 + 2]);
        s += __vsadu4(__funnelshift_r(a3, a4, shift), sh_curw[y * 4 + 3]);
      }
      if (s > best)
        continue;
#pragma unroll
      for (int y = 8; y < 12; y++) {
        const unsigned int *q = rw + y * (kWinPitch / 4);
        const unsigned a0 = q[0], a1 = q[1], a2 = q[2], a3 = q[3], a4 = q[4];
        s += __vsadu4(__funnelshift_r(a0, a1, shift), sh_curw[y * 4]);
        s += __vsadu4(__funnelshift_r(a1, a2, shift), sh_curw[y * 4 + 1]);
        s += __vsadu4(__funnelshift_r(a2, a3, shift), sh_curw[y * 4 + 2]);
        s += __vsadu4(__funnelshift_r(a3, a4, shift), sh_curw[y * 4 + 3]);
      }
      if (s > best)
        continue;
#pragma unroll
      for (int y = 12; y < 16; y++) {
        const unsigned int *q = rw + y * (kWinPitch / 4);
        const unsigned a0 = q[0], a1 = q[1], a2 = q[2], a3 = q[3], a4 = q[4];
        s += __vsadu4(__funnelshift_r(a0, a1, shift), sh_curw[y * 4]);
        s += __vsadu4(__funnelshift_r(a1, a2, shift), sh_curw[y * 4 + 1]);
        s += __vsadu4(__funnelshift_r(a2, a3, shift), sh_curw[y * 4 + 2]);
        s += __vsadu4(__funnelshift_r(a3, a4, shift), sh_curw[y * 4 + 3]);
      }
      if (s < best || (s == best && (abs(dx) + abs(dy) < abs(bdx) + abs(bdy)))) {
        best = s;
        bdx = dx;
        bdy = dy;
      }
    }
  } else {
    for (int p = tid; p < npos; p += 256) {
      const int dx = min_dx + 2 * (p % nxc);
      const int dy = min_dy + 2 * (p / nxc);
      const int s = sad16_shared(sh_cur, ref, stride, bx + dx, by + dy);
      if (s < best || (s == best && (abs(dx) + abs(dy) < abs(bdx) + abs(bdy)))) {
        best = s;
        bdx = dx;
        bdy = dy;
      }
    }
  }
  sh_sad[tid] = best;
  sh_dx[tid] = bdx;
  sh_dy[tid] = bdy;
  __syncthreads();
  for (int n = 128; n > 0; n >>= 1) {
    if (tid < n) {
      const int o = tid + n;
      const int sa = sh_sad[tid], sb = sh_sad[o];
      const int costa = abs(sh_dx[tid]) + abs(sh_dy[tid]);
      const int costb = abs(sh_dx[o]) + abs(sh_dy[o]);
      if (sb < sa || (sb == sa && costb < costa)) {
        sh_sad[tid] = sb;
        sh_dx[tid] = sh_dx[o];
        sh_dy[tid] = sh_dy[o];
      }
    }
    __syncthreads();
  }

  /* Integer ±1, then half-pel ±1: warp k scores neighbour k, thread 0 picks in raster order
   * with strict < so ties resolve exactly as a serial scan would. */
  __shared__ int nb_sad[8];
  __shared__ int sh_best[3];
  const int warp = tid >> 5, lane = tid & 31;
  {
    const int dx = sh_dx[0] + kNb[warp][0], dy = sh_dy[0] + kNb[warp][1];
    const bool ok = dx >= min_dx && dx <= max_dx && dy >= min_dy && dy <= max_dy;
    const int s = ok ? sad8_hp_part(sh_cur, ref, stride, width, height, bx + dx, by + dy, 0, 0,
                                    lane)
                     : 0;
    if (lane == 0)
      nb_sad[warp] = ok ? s : INT_MAX;
  }
  __syncthreads();
  if (tid == 0) {
    int fdx = sh_dx[0], fdy = sh_dy[0], fsad = sh_sad[0];
    const int cx = fdx, cy = fdy;
    for (int k = 0; k < 8; k++) {
      if (nb_sad[k] < fsad) {
        fsad = nb_sad[k];
        fdx = cx + kNb[k][0];
        fdy = cy + kNb[k][1];
      }
    }
    sh_best[0] = fdx * 2;
    sh_best[1] = fdy * 2;
    sh_best[2] = fsad;
  }
  __syncthreads();
  {
    const int ndx = sh_best[0] + kNb[warp][0], ndy = sh_best[1] + kNb[warp][1];
    const int s = sad8_hp_part(sh_cur, ref, stride, width, height, bx + (ndx >> 1),
                               by + (ndy >> 1), ndx & 1, ndy & 1, lane);
    if (lane == 0)
      nb_sad[warp] = s;
  }
  __syncthreads();
  if (tid == 0) {
    const int cx = sh_best[0], cy = sh_best[1];
    int bhx = cx, bhy = cy, fsad = sh_best[2];
    for (int k = 0; k < 8; k++) {
      if (nb_sad[k] < fsad) {
        fsad = nb_sad[k];
        bhx = cx + kNb[k][0];
        bhy = cy + kNb[k][1];
      }
    }
    const int idx = my * mb_w + mx;
    mv_out[idx * 2] = bhx;
    mv_out[idx * 2 + 1] = bhy;
    if (sad_out)
      sad_out[idx] = fsad;
  }
}

__constant__ unsigned char kMvdLen[33] = {
    1, 2, 3, 4, 6, 7, 7, 7, 9, 9, 9, 10, 10, 10, 10, 10, 10,
    10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 12, 12};

__device__ int mvd_bits_dev(int v) {
  if (v == 0)
    return 1;
  int a = v < 0 ? -v - 1 : v - 1;
  int code = (a >> 1) + 1;
  if (code > 32)
    code = 32;
  return (int)kMvdLen[code] + 2;
}

__device__ int median3_dev(int a, int b, int c) {
  if (a > b) {
    const int t = a;
    a = b;
    b = t;
  }
  if (b > c) {
    const int t = b;
    b = c;
    c = t;
  }
  if (a > b) {
    const int t = a;
    a = b;
    b = t;
  }
  return b;
}

__device__ int sad_bytes(const unsigned char *c, const unsigned char *r, int rstride, int n, int hx,
                         int hy) {
  int s = 0;
  if (!hx && !hy) {
    for (int i = 0; i < n; i += 4)
      s += __vsadu4(load4(c + i), load4(r + i));
    return s;
  }
  if (hx && !hy) {
    for (int i = 0; i < n; i += 4)
      s += __vsadu4(load4(c + i), uavg2(load4(r + i), load4(r + i + 1)));
    return s;
  }
  if (!hx && hy) {
    const unsigned char *r1 = r + rstride;
    for (int i = 0; i < n; i += 4)
      s += __vsadu4(load4(c + i), uavg2(load4(r + i), load4(r1 + i)));
    return s;
  }
  for (int i = 0; i < n; i += 4) {
    const unsigned char *rp = r + i;
    const unsigned char *r1 = rp + rstride;
    s += __vsadu4(load4(c + i), qavg4(load4(rp), load4(rp + 1), load4(r1), load4(r1 + 1)));
  }
  return s;
}

__device__ int hp_sample(const unsigned char *__restrict__ ref, int stride, int w, int h, int x, int y,
                         int hx, int hy);

__device__ int sad_rows(const unsigned char *cur, int cstride, const unsigned char *ref, int rstride,
                        int w, int h, int x0, int y0, int hx, int hy, int rows, int tid, int nthreads) {
  int s = 0;
  if (tid < nthreads) {
    for (int y = tid; y < rows; y += nthreads) {
      for (int x = 0; x < rows; x++) {
        const int p = hp_sample(ref, rstride, w, h, x0 + x, y0 + y, hx, hy);
        const int d = (int)cur[y * cstride + x] - p;
        s += d < 0 ? -d : d;
      }
    }
  }
  return s;
}

__global__ void chroma_refine_kernel(const unsigned char *__restrict__ cur_y,
                                     const unsigned char *__restrict__ ref_y,
                                     const unsigned char *__restrict__ cur_u,
                                     const unsigned char *__restrict__ ref_u,
                                     const unsigned char *__restrict__ cur_v,
                                     const unsigned char *__restrict__ ref_v, int w, int h,
                                     int stride, const int *__restrict__ mv_in,
                                     const int *__restrict__ sad_in, int *__restrict__ mv_out,
                                     int *__restrict__ sad_out, int lambda,
                                     const unsigned char *__restrict__ skip) {
  const int mvi = (int)blockIdx.x;
  const int nmb = (w >> 4) * (h >> 4);
  if (mvi >= nmb)
    return;
  if (skip && skip[mvi]) {
    if (threadIdx.x == 0) {
      mv_out[mvi * 2] = mv_in[mvi * 2];
      mv_out[mvi * 2 + 1] = mv_in[mvi * 2 + 1];
      sad_out[mvi] = sad_in[mvi];
    }
    return;
  }
  const int lane = (int)threadIdx.x & 31;
  const int warp = (int)threadIdx.x >> 5;
  const int nwarps = (int)blockDim.x >> 5;
  const int mb_w = w >> 4;
  const int mx = mvi % mb_w, my = mvi / mb_w;
  const int cw = w >> 1, ch = h >> 1;
  __shared__ int mvx, mvy, predx, predy;
  __shared__ int cost_k[10], sy_k[10], dx_k[10], dy_k[10];
  __shared__ __align__(16) unsigned char shY[256];
  __shared__ __align__(16) unsigned char shU[64];
  __shared__ __align__(16) unsigned char shV[64];
  if (threadIdx.x == 0) {
    mvx = mv_in[mvi * 2];
    mvy = mv_in[mvi * 2 + 1];
    int px = 0, py = 0;
    if (my == 0) {
      if (mx) {
        px = mv_in[(mvi - 1) * 2];
        py = mv_in[(mvi - 1) * 2 + 1];
      }
    } else {
      const int lx = mx ? mv_in[(mvi - 1) * 2] : 0;
      const int ly = mx ? mv_in[(mvi - 1) * 2 + 1] : 0;
      const int tx = mv_in[(mvi - mb_w) * 2];
      const int ty = mv_in[(mvi - mb_w) * 2 + 1];
      const int trx = mx + 1 < mb_w ? mv_in[(mvi - mb_w + 1) * 2] : 0;
      const int try_ = mx + 1 < mb_w ? mv_in[(mvi - mb_w + 1) * 2 + 1] : 0;
      px = median3_dev(lx, tx, trx);
      py = median3_dev(ly, ty, try_);
    }
    predx = px;
    predy = py;
    for (int k = 0; k < 10; k++)
      cost_k[k] = 0x7fffffff;
  }
  __syncthreads();
  const int bx = mx * 16, by = my * 16;
  for (int i = (int)threadIdx.x; i < 256; i += (int)blockDim.x)
    shY[i] = cur_y[(by + (i >> 4)) * stride + bx + (i & 15)];
  for (int i = (int)threadIdx.x; i < 64; i += (int)blockDim.x) {
    const int cy = my * 8 + (i >> 3), cx = mx * 8 + (i & 7);
    shU[i] = cur_u[cy * cw + cx];
    shV[i] = cur_v[cy * cw + cx];
  }
  __syncthreads();
  /* Five warps score the 3x3 and the zero vector together. Chroma SAD is nonnegative, so
   * the first strict minimum matches the old serial gate. Candidate 9 stays off when the
   * vector is already within one pel. */
  for (int base = 0; base < 10; base += nwarps) {
    const int k = base + warp;
    int sy = 0x7fffffff, cost = 0x7fffffff, ndx = 0, ndy = 0;
    if (k < 10 && !(k == 9 && abs(mvx) <= 1 && abs(mvy) <= 1)) {
      ndx = k < 9 ? mvx + (k % 3) - 1 : 0;
      ndy = k < 9 ? mvy + (k / 3) - 1 : 0;
      const int x0 = bx + (ndx >> 1), y0 = by + (ndy >> 1);
      const int hx = ndx & 1, hy = ndy & 1;
      const bool inside = x0 >= -1 && y0 >= -1 && x0 + 16 <= w && y0 + 16 <= h;
      const bool fast = x0 >= 0 && y0 >= 0 && x0 + 16 + hx <= w && y0 + 16 + hy <= h;
      int row = 0;
      if (fast) {
        const int r = lane >> 1;
        const int c8 = (lane & 1) * 8;
        row = sad_bytes(shY + r * 16 + c8, ref_y + (y0 + r) * stride + x0 + c8, stride, 8, hx, hy);
      } else if (inside && lane < 16) {
        row = sad_rows(cur_y + by * stride + bx, stride, ref_y, stride, w, h, x0, y0, hx, hy, 16,
                       lane, 16);
      }
      row += __shfl_xor_sync(0xffffffff, row, 16);
      row += __shfl_xor_sync(0xffffffff, row, 8);
      row += __shfl_xor_sync(0xffffffff, row, 4);
      row += __shfl_xor_sync(0xffffffff, row, 2);
      row += __shfl_xor_sync(0xffffffff, row, 1);
      const int mvc = (!inside || (ndx == 0 && ndy == 0))
                          ? 0
                          : (lambda * (mvd_bits_dev(ndx - predx) + mvd_bits_dev(ndy - predy))) >> 3;
      int crow = 0;
      if (inside) {
        const int uvdxy = (((ndy & 1) << 1) | (ndx & 1)) | (ndy & 2) | ((ndx & 2) >> 1);
        const int uhx = uvdxy & 1, uhy = (uvdxy >> 1) & 1;
        const int uvx = x0 >> 1, uvy = y0 >> 1;
        const bool cfast = uvx >= 0 && uvy >= 0 && uvx + 8 + uhx <= cw && uvy + 8 + uhy <= ch;
        if (cfast) {
          if (lane < 8)
            crow = sad_bytes(shU + lane * 8, ref_u + (uvy + lane) * cw + uvx, cw, 8, uhx, uhy);
          else if (lane < 16)
            crow = sad_bytes(shV + (lane - 8) * 8, ref_v + (uvy + lane - 8) * cw + uvx, cw, 8, uhx,
                             uhy);
        } else if (lane < 8) {
          crow = sad_rows(cur_u + (my * 8) * cw + mx * 8, cw, ref_u, cw, cw, ch, uvx, uvy, uhx,
                          uhy, 8, lane, 8);
        } else if (lane < 16) {
          crow = sad_rows(cur_v + (my * 8) * cw + mx * 8, cw, ref_v, cw, cw, ch, uvx, uvy, uhx,
                          uhy, 8, lane - 8, 8);
        }
      }
      crow += __shfl_xor_sync(0xffffffff, crow, 4);
      crow += __shfl_xor_sync(0xffffffff, crow, 2);
      crow += __shfl_xor_sync(0xffffffff, crow, 1);
      const int chv = __shfl_sync(0xffffffff, crow, 8);
      if (lane == 0 && inside) {
        sy = row;
        cost = sy + mvc + crow + chv;
      }
    }
    if (lane == 0 && k < 10) {
      cost_k[k] = cost;
      sy_k[k] = sy;
      dx_k[k] = ndx;
      dy_k[k] = ndy;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int best = 0x7fffffff, best_y = sad_in[mvi], bdx = mvx, bdy = mvy;
    for (int k = 0; k < 10; k++) {
      if (cost_k[k] < best) {
        best = cost_k[k];
        best_y = sy_k[k];
        bdx = dx_k[k];
        bdy = dy_k[k];
      }
    }
    mv_out[mvi * 2] = bdx;
    mv_out[mvi * 2 + 1] = bdy;
    sad_out[mvi] = best_y;
  }
}

void launch_chroma_refine(const unsigned char *cur_y, const unsigned char *ref_y,
                          const unsigned char *cur_u, const unsigned char *ref_u,
                          const unsigned char *cur_v, const unsigned char *ref_v, int w, int h,
                          int stride, const int *mv_in, const int *sad_in, int *mv_out,
                          int *sad_out, int lambda, cudaStream_t stream,
                          const unsigned char *skip) {
  const int nmb = (w >> 4) * (h >> 4);
  chroma_refine_kernel<<<nmb, 160, 0, stream>>>(cur_y, ref_y, cur_u, ref_u, cur_v, ref_v, w, h,
                                                stride, mv_in, sad_in, mv_out, sad_out, lambda, skip);
  CHECK_CUDA(cudaGetLastError());
}

void launch_me_16x16(const unsigned char *current, const unsigned char *ref,
                     int width, int height, int stride,
                     int *mv_out, int *sad_out, int search_range, int skip_sad,
                     cudaStream_t stream) {
  const int mb_w = width >> 4;
  const int mb_h = height >> 4;
  dim3 grid(mb_w, mb_h);
  me_mb_kernel<<<grid, 256, 0, stream>>>(current, ref, width, height, stride, search_range,
                                         skip_sad, mv_out, sad_out);
  CHECK_CUDA(cudaGetLastError());
}

/* Same orthonormal DCT-II matrix as src/dct_8x8.cpp. */
__device__ int rl_bits_dev(int run, int level, int last);

__constant__ float kC[8][8] = {
    {0.353553390593273762f,  0.353553390593273762f,  0.353553390593273762f,  0.353553390593273762f,
     0.353553390593273762f,  0.353553390593273762f,  0.353553390593273762f,  0.353553390593273762f},
    {0.490392640201615215f,  0.415734806151272618f,  0.277785116509801112f,  0.097545161008064166f,
    -0.097545161008064166f, -0.277785116509801112f, -0.415734806151272618f, -0.490392640201615215f},
    {0.461939766255643368f,  0.191341716182544886f, -0.191341716182544886f, -0.461939766255643368f,
    -0.461939766255643368f, -0.191341716182544886f,  0.191341716182544886f,  0.461939766255643368f},
    {0.415734806151272618f, -0.097545161008064166f, -0.490392640201615215f, -0.277785116509801112f,
     0.277785116509801112f,  0.490392640201615215f,  0.097545161008064166f, -0.415734806151272618f},
    {0.353553390593273762f, -0.353553390593273762f, -0.353553390593273762f,  0.353553390593273762f,
     0.353553390593273762f, -0.353553390593273762f, -0.353553390593273762f,  0.353553390593273762f},
    {0.277785116509801112f, -0.490392640201615215f,  0.097545161008064166f,  0.415734806151272618f,
    -0.415734806151272618f, -0.097545161008064166f,  0.490392640201615215f, -0.277785116509801112f},
    {0.191341716182544886f, -0.461939766255643368f,  0.461939766255643368f, -0.191341716182544886f,
    -0.191341716182544886f,  0.461939766255643368f, -0.461939766255643368f,  0.191341716182544886f},
    {0.097545161008064166f, -0.277785116509801112f,  0.415734806151272618f, -0.490392640201615215f,
     0.490392640201615215f, -0.415734806151272618f,  0.277785116509801112f, -0.097545161008064166f},
};

__device__ void dct1d_dev(const float *in, float *out) {
#pragma unroll
  for (int k = 0; k < 8; k++) {
    float s = 0.f;
#pragma unroll
    for (int n = 0; n < 8; n++)
      s += kC[k][n] * in[n];
    out[k] = s;
  }
}

__global__ void dct_8x8_kernel(float *__restrict__ blocks, int num_blocks) {
  const int bid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (bid >= num_blocks)
    return;
  float *b = blocks + bid * 64;
  float row[8], col[8], tmp[64];
#pragma unroll
  for (int y = 0; y < 8; y++) {
#pragma unroll
    for (int x = 0; x < 8; x++)
      row[x] = b[y * 8 + x];
    dct1d_dev(row, col);
#pragma unroll
    for (int x = 0; x < 8; x++)
      tmp[y * 8 + x] = col[x];
  }
#pragma unroll
  for (int x = 0; x < 8; x++) {
#pragma unroll
    for (int y = 0; y < 8; y++)
      col[y] = tmp[y * 8 + x];
    dct1d_dev(col, row);
#pragma unroll
    for (int y = 0; y < 8; y++)
      b[y * 8 + x] = row[y];
  }
}

void launch_dct_8x8(float *blocks, int num_blocks) {
  const int threads = 128;
  const int grids = (num_blocks + threads - 1) / threads;
  dct_8x8_kernel<<<grids, threads>>>(blocks, num_blocks);
  CHECK_CUDA(cudaGetLastError());
}

__device__ int hp_sample(const unsigned char *__restrict__ ref, int stride, int w, int h, int x,
                         int y, int hx, int hy) {
  const int xa = clip_xy(x, 0, w - 1), ya = clip_xy(y, 0, h - 1);
  const int xb = clip_xy(x + hx, 0, w - 1), yb = clip_xy(y + hy, 0, h - 1);
  const int a = ref[ya * stride + xa];
  if (!hx && !hy)
    return a;
  const int b = ref[ya * stride + xb];
  const int c = ref[yb * stride + xa];
  const int d = ref[yb * stride + xb];
  if (hx && hy)
    return (a + b + c + d + 2) >> 2;
  if (hx)
    return (a + b + 1) >> 1;
  return (a + c + 1) >> 1;
}

__device__ void dct8x8_dev(float b[64]) {
  float tmp[64], row[8], col[8];
#pragma unroll
  for (int y = 0; y < 8; y++) {
#pragma unroll
    for (int x = 0; x < 8; x++)
      row[x] = b[y * 8 + x];
    dct1d_dev(row, col);
#pragma unroll
    for (int x = 0; x < 8; x++)
      tmp[y * 8 + x] = col[x];
  }
#pragma unroll
  for (int x = 0; x < 8; x++) {
#pragma unroll
    for (int y = 0; y < 8; y++)
      col[y] = tmp[y * 8 + x];
    dct1d_dev(col, row);
#pragma unroll
    for (int y = 0; y < 8; y++)
      b[y * 8 + x] = row[y];
  }
}

__constant__ int kZz[64] = {
    0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};
__constant__ unsigned char kInterLen[2 * 64 * 64];

// Classify each source block once, independently of the prediction.
// Each group reads 64 samples using 8 lanes for P or 32 lanes for B.
enum DetailClass { NORMAL, SHADOW, SMOOTH, CONTRAST };

template<int lanes>
__device__ __forceinline__ int luma_class(const unsigned char *src, int stride, int lane) {
  const unsigned char *p = src + (lane >> 3) * stride + (lane & 7);
  int lo = *p, hi = lo;
#pragma unroll
  for (int y = lanes / 8; y < 8; y += lanes / 8) {
    const int sample = p[y * stride];
    lo = min(lo, sample);
    hi = max(hi, sample);
  }
#pragma unroll
  for (int step = lanes / 2; step; step >>= 1) {
    lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, step));
    hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, step));
  }
  if (hi < 80 && hi - lo <= 48)
    return SHADOW;
  if (hi - lo <= 18)
    return SMOOTH;
  return hi - lo >= 60 ? CONTRAST : NORMAL;
}

// Set the first nonzero threshold by frequency. Reserve more bits for
// dark gradients and strong contours. Keep chroma on the original curve.
__device__ __forceinline__ int inter_level(float c, int i, int q, bool quality, int cls) {
  const float mag = fabsf(c);
  float threshold = 1.8f * q;
  if (quality) {
    const int band = (i >> 3) + (i & 7);
    const bool flat = cls == SHADOW || cls == SMOOTH;
    if (!band)
      threshold = flat ? .5f * (2 * q + ((q - 1) | 1)) : 1.65f * q;
    else if (band <= 2)
      threshold = (flat ? 1.63f : 1.75f) * q;
    else {
      const float extra = cls == SHADOW ? .09f : (cls == SMOOTH ? .18f :
                          (cls == CONTRAST ? .25f : (cls == NORMAL ? .36f : 0.f)));
      threshold = (band <= 5 ? 1.95f + extra * .36f : 2.22f + extra) * q;
    }
  }
  const int l = mag >= threshold ? max(1, (int)(mag / (2 * q))) : 0;
  return c < 0.f ? -l : l;
}

// Weight errors at the four outer rows/columns of the 8x8 block. For
// orthonormal DCT, opposite edges cancel terms of unlike parity. Each
// coefficient therefore interacts with just three others per axis.
// Reuse the DCT scratch and keep reconstructed pictures decoder-exact.
// Right/bottom edge reconstruction errors in the 1D DCT basis. Four
// components per side suffice for all ten low-frequency coefficients.
// Subtracting errors across an edge preserves a real step in the source.
struct Seam {
  float right[4], bottom[4];
};

__device__ __forceinline__ void project_seam(Seam &out, const float *err, int lane) {
  if (lane < 8) {
    const int freq = lane & 3;
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k)
      sum += kC[k][7] * err[lane < 4 ? freq * 8 + k : k * 8 + freq];
    if (lane < 4) out.right[freq] = sum;
    else out.bottom[freq] = sum;
  }
}

__device__ __forceinline__ float edge_adjust(const float *err, int i, const Seam *neighbors,
                                             int block) {
  const int x = i & 7, y = i >> 3;
  const float ax = kC[x][0], ay = kC[y][0];
  float sum = 0.f;
#pragma unroll
  for (int k = 2; k < 8; k += 2)
    sum += ax * kC[x ^ k][0] * err[i ^ k] + ay * kC[y ^ k][0] * err[i ^ (k * 8)];
  constexpr float weight = .90f;
  float correction = 2.f * weight * sum;
  if (neighbors) {
    // One causal pass over the internal boundaries of a 16x16 MB.
    // Replacing each edge's e^2 with (e - neighbor_error)^2 adds
    // just this linear term. Outside the MB the independent cost stays.
    if (block & 1) correction -= weight * ax * neighbors[block - 1].right[y];
    if (block & 2) correction -= weight * ay * neighbors[block - 2].bottom[x];
  }
  return correction / (1.f + 2.f * weight * (ax * ax + ay * ay));
}

// Each lane owns two coefficients. Only the first can be among the ten
// low-frequency terms. Preserve the mean of smooth regions and shadows.
__device__ __forceinline__ void quant_pair(const float *dct, float *err, int lane, int q,
                                           bool quality, int cls, int &l0, int &l1,
                                           const Seam *neighbors = nullptr, int block = 0) {
  const float c0 = dct[lane], c1 = dct[lane + 32];
  l0 = inter_level(c0, lane, q, quality, cls);
  l1 = inter_level(c1, lane + 32, q, quality, cls);
  if (!quality || cls < 0)
    return;
  const int add = (q - 1) | 1;
  err[lane] = c0 - (2 * q * l0 + (l0 > 0 ? add : (l0 < 0 ? -add : 0)));
  err[lane + 32] = c1 - (2 * q * l1 + (l1 > 0 ? add : (l1 < 0 ? -add : 0)));
  __syncwarp();
  if ((lane >> 3) + (lane & 7) <= 3 && (lane || (cls != SHADOW && cls != SMOOTH)))
    l0 = inter_level(c0 + edge_adjust(err, lane, neighbors, block), lane, q, true, cls);
}

__device__ __forceinline__ void rd_predict(const int *mv, int mvi, int mx, int my, int mb_w,
                                          int &pfx, int &pfy) {
  pfx = pfy = 0;
  if (my == 0) {
    if (mx) {
      pfx = mv[(mvi - 1) * 2];
      pfy = mv[(mvi - 1) * 2 + 1];
    }
  } else {
    const int lx = mx ? mv[(mvi - 1) * 2] : 0;
    const int ly = mx ? mv[(mvi - 1) * 2 + 1] : 0;
    const int tx = mv[(mvi - mb_w) * 2];
    const int ty = mv[(mvi - mb_w) * 2 + 1];
    const int trx = mx + 1 < mb_w ? mv[(mvi - mb_w + 1) * 2] : 0;
    const int try_ = mx + 1 < mb_w ? mv[(mvi - mb_w + 1) * 2 + 1] : 0;
    pfx = median3_dev(lx, tx, trx);
    pfy = median3_dev(ly, ty, try_);
  }
}

// Five nonzero AC symbols, one keep/reduce path per warp lane.
// Walk backwards to price the merged runs
// and the LAST flag, including the unchanged prefix's final symbol.
__device__ __forceinline__ void tail_rd(const float *dct, int *lev, float *err, short *out,
                                         uint64_t mask, int q, float lambda, int cls) {
  const int lane = threadIdx.x;
  const int add = (q - 1) | 1;
  // Protect DC and the first five AC coefficients (zigzag indices 0..5).
  constexpr uint64_t high = ~63ull;
  if (!(mask & high))
    return;
  int next = -1, next_lev = 0, last = 1, bits = 0;
  float penalty = 0.f;
  uint64_t left = mask;
  int pos = -1;
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    if (!(left & high))
      break;
    const int z = 63 - __clzll(left);
    left ^= 1ull << z;
    const int i = kZz[z];
    const int old = lev[i];
    const bool reduce = (lane >> k) & 1;
    const int v = reduce ? old - (old > 0 ? 1 : -1) : old;
    if (k == lane)
      pos = i;
    if (reduce) {
      const float diff = dct[i] - (2 * q * v + (v > 0 ? add : (v < 0 ? -add : 0)));
      // Preserve structured low/mid frequencies and dark gradients.
      // Expensive, isolated symbols in textured high bands get less weight.
      const int band = (i >> 3) + (i & 7);
      const float tone = cls == SHADOW || cls == SMOOTH ? 1.18f : 1.f;
      const float visual = tone * (band <= 4 ? 1.20f : (band <= 7 ? 1.f : .84f));
      penalty += visual * (diff * diff - err[i]);
    }
    if (v) {
      if (next >= 0)
        bits += rl_bits_dev(next - z - 1, next_lev, last);
      last = next < 0;
      next = z;
      next_lev = v;
    }
  }
  const int pre = left ? 63 - __clzll(left) : -1;
  if (next >= 0)
    bits += rl_bits_dev(next - pre - 1, next_lev, last);
  if (pre >= 0) {
    left ^= 1ull << pre;
    const int before = left ? 63 - __clzll(left) : -1;
    bits += rl_bits_dev(pre - before - 1, lev[kZz[pre]], next < 0);
  }
  float cost = penalty + lambda * bits;
  const float own = cost;
#pragma unroll
  for (int step = 16; step; step >>= 1)
    cost = fminf(cost, __shfl_xor_sync(0xffffffffu, cost, step));
  // In a tie the lower mask wins, preferring the original quantization.
  const int path = __ffs(__ballot_sync(0xffffffffu, own == cost)) - 1;
  if (pos >= 0 && (path & (1 << lane))) {
    const int v = lev[pos] - (lev[pos] > 0 ? 1 : -1);
    lev[pos] = v;
    out[pos] = (short)v;
    const float e = dct[pos] - (2 * q * v + (v > 0 ? add : (v < 0 ? -add : 0)));
    err[pos] = e * e;
  }
  __syncwarp();
}

// INTER4V 8x8 P motion search. One lane per row in each block.
__device__ __forceinline__ int chroma4(int v) {
  const int t = v & 15;
  return (v >> 3) + ((t >= 3 && t <= 7) || t >= 14);
}

__device__ void predict_4mv(unsigned char *py, unsigned char *pu, unsigned char *pv,
                      const unsigned char *ref, const unsigned char *u, const unsigned char *v,
                      int w, int h, int bx, int by, const int *vectors) {
  const int lane = threadIdx.x;
  const int blk = lane / 8, row = lane & 7;
  const int dx = vectors[2 * blk], dy = vectors[2 * blk + 1];
  const int y = row + 8 * (blk / 2), x = 8 * (blk & 1);
  for (int i = 0; i < 8; i++)
    py[y * 16 + x + i] = hp_sample(ref,w,w,h,bx+x+i+(dx>>1),by+y+(dy>>1),dx&1,dy&1);
  const int cx = chroma4(vectors[0]+vectors[2]+vectors[4]+vectors[6]);
  const int cy = chroma4(vectors[1]+vectors[3]+vectors[5]+vectors[7]);
  for (int i = lane; i < 64; i += 32) {
    const int xx = bx/2 + (i&7) + (cx>>1), yy = by/2 + (i>>3) + (cy>>1);
    pu[i] = hp_sample(u,w/2,w/2,h/2,xx,yy,cx&1,cy&1);
    pv[i] = hp_sample(v,w/2,w/2,h/2,xx,yy,cx&1,cy&1);
  }
}

__device__ void search_4mv(const unsigned char *cur, const unsigned char *ref,
                          int w, int h, int bx, int by, int dx, int dy, int *vec, int q) {
  const int lane = threadIdx.x;
  const int blk = lane / 8, row = lane & 7;
  const int y = row + 8 * (blk / 2), x = 8 * (blk & 1);
  int best = 0x7fffffff, px = dx, py = dy;
  // Two independent 3x3 passes per block: full-pel and half-pel.
  // Keep the centre of each search fixed until all nine probes finish.
  for (int step = 2; step; step >>= 1) {
    const int sx = px, sy = py;
    for (int k = 0; k < 9; k++) {
      const int tx = sx + (k%3-1)*step, ty = sy + (k/3-1)*step;
      int cost = 0;
      const int x0 = bx + x + (tx >> 1), y0 = by + y + (ty >> 1);
      const int hx = tx & 1, hy = ty & 1;
      if (x0 >= 0 && x0 + 8 + hx <= w && y0 >= 0 && y0 + hy < h) {
#pragma unroll
        for (int i = 0; i < 8; i += 4) {
          const unsigned char *p = ref + y0 * w + x0 + i;
          unsigned word = load4(p);
          if (hx && hy)
            word = qavg4(word, load4(p + 1), load4(p + w), load4(p + w + 1));
          else if (hx || hy)
            word = uavg2(word, load4(p + (hx ? 1 : w)));
          cost += __vsadu4(load4(cur + y * 16 + x + i), word);
        }
      } else {
        for (int i = 0; i < 8; i++)
          cost += abs((int)cur[y * 16 + x + i] - hp_sample(ref, w, w, h, x0 + i, y0, hx, hy));
      }
      for (int j = 4; j; j >>= 1)
        cost += __shfl_xor_sync(0xffffffffu,cost,j);
      cost += (abs(tx - dx) + abs(ty - dy)) * q;
      if (cost < best) {
        best = cost;
        px = tx;
        py = ty;
      }
    }
  }
  if (!row) {
    vec[blk * 2] = px;
    vec[blk * 2 + 1] = py;
  }
  __syncwarp();
}

__global__ void rd_dct_kernel(const unsigned char *__restrict__ cur_y,
                              const unsigned char *__restrict__ ref_y,
                              const unsigned char *__restrict__ cur_u,
                              const unsigned char *__restrict__ ref_u,
                              const unsigned char *__restrict__ cur_v,
                              const unsigned char *__restrict__ ref_v, int w, int h, int stride,
                              const int *__restrict__ dx, const int *__restrict__ dy,
                              const int *__restrict__ mv, const int *__restrict__ sad, int nper,
                              int q, float *__restrict__ dct, short *__restrict__ levels,
                              float *__restrict__ dist, int *__restrict__ bits,
                              int *__restrict__ cbp_out, bool motion_quality, bool split) {
  const int mvi = (int)blockIdx.x;
  const int nmb = (w >> 4) * (h >> 4);
  if (mvi >= nmb)
    return;
  const int tid = (int)threadIdx.x;
  const int mb_w = w >> 4;
  const int mx = mvi % mb_w, my = mvi / mb_w;
  const int cw = w / 2, ch = h / 2;
  __shared__ unsigned char sCurY[256], sCurU[64], sCurV[64];
  __shared__ unsigned char sPredY[256], sPredU[64], sPredV[64];
  __shared__ float a[64], b[64];
  __shared__ float sDist;
  __shared__ int sBits, sCbp, sSkip;
  __shared__ int sCandX[3], sCandY[3];
  __shared__ int sLev[64];
  __shared__ float sErr[64];
  __shared__ Seam seams[3];

  const int bx = mx * 16, by = my * 16;
  for (int i = tid; i < 256; i += 32)
    sCurY[i] = cur_y[(by + (i >> 4)) * stride + bx + (i & 15)];
  for (int i = tid; i < 64; i += 32) {
    const int cy = my * 8 + (i >> 3), cx = mx * 8 + (i & 7);
    sCurU[i] = cur_u[cy * cw + cx];
    sCurV[i] = cur_v[cy * cw + cx];
  }
  if (tid == 0) {
    if (mv && nper == 3) {
      const int mvx = mv[mvi * 2], mvy = mv[mvi * 2 + 1];
      sCandX[0] = mvx;
      sCandY[0] = mvy;
      sCandX[1] = (mvx || mvy) ? 0 : 32767;
      sCandY[1] = (mvx || mvy) ? 0 : 32767;
      int pfx, pfy;
      rd_predict(mv, mvi, mx, my, mb_w, pfx, pfy);
      if ((pfx != mvx || pfy != mvy) && (pfx || pfy)) {
        sCandX[2] = pfx;
        sCandY[2] = pfy;
      } else {
        sCandX[2] = 32767;
        sCandY[2] = 32767;
      }
    } else {
      for (int k = 0; k < nper && k < 3; k++) {
        sCandX[k] = dx[mvi * nper + k];
        sCandY[k] = dy[mvi * nper + k];
      }
    }
  }
  __syncthreads();

  // A P macroblock has up to three candidate predictions. Share the
  // analysis of its four 8x8 luma blocks between them.
  unsigned classes = 0;
  if (motion_quality) {
    const int block = tid >> 3;
    const int ofs = (block >> 1) * 128 + (block & 1) * 8;
    const unsigned cls = luma_class<8>(sCurY + ofs, 16, tid & 7);
#pragma unroll
    for (int b = 0; b < 4; ++b)
      classes |= __shfl_sync(0xffffffffu, cls, b * 8) << (2 * b);
  }
  const int sad_limit = (mv && sad) ? sad[mvi] + 16 * q : 0x7fffffff;
  // Adaptive quantization is shared by all inter modes of this 16x16 MB.
  // Reserve one finer step for moving gradients. Dense detail can mask
  // a coarser step, but an isolated high-contrast contour cannot.
  const int frame_q = q;
  if (motion_quality && sad && q >= 5 && q < 31 && sad[mvi] > 64 * q) {
    const int i = tid * 8;
    const unsigned a = load4(sCurY + i), b = load4(sCurY + i + 4);
    // Sum horizontal and vertical differences of adjacent pixel pairs.
    int activity = __vsadu4(a, __byte_perm(a, a, 0x2301)) +
                   __vsadu4(b, __byte_perm(b, b, 0x2301)) +
                   __vsadu4(a, load4(sCurY + (i ^ 16))) +
                   __vsadu4(b, load4(sCurY + (i ^ 16) + 4));
    for (int step = 16; step; step >>= 1)
      activity += __shfl_xor_sync(0xffffffffu, activity, step);
    int flat = 0;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int cls = (classes >> (2 * b)) & 3;
      flat += cls == SMOOTH || cls == SHADOW;
    }
    if (flat >= 2 && activity < 512 * 5 && sad[mvi] > 100 * frame_q)
      --q;
    else if (!flat && activity > 512 * 23 && sad[mvi] > 240 * frame_q)
      ++q;
  }
  for (int k = 0; k < nper; k++) {
    const int mvx = (k < 3) ? sCandX[k] : dx[mvi * nper + k];
    const int mvy = (k < 3) ? sCandY[k] : dy[mvi * nper + k];
    // In a P without intervening B pictures, candidate 2 can be a
    // four-vector prediction. Keep ME and the zero candidate available.
    const bool four = split && k == 2;
    if (four && my && mx && mx + 1 < mb_w && sad[mvi] > q * 100) {
      int *vec = reinterpret_cast<int *>(dct) + mvi * 8;
      search_4mv(sCurY, ref_y, w, h, bx, by, sCandX[0], sCandY[0], vec, q);
      predict_4mv(sPredY, sPredU, sPredV, ref_y, ref_u, ref_v, w, h, bx, by, vec);
    } else {
      if (mvx == 32767 || four) {
        if (tid == 0) {
          const int idx = mvi * nper + k;
          dist[idx] = 0.f;
          bits[idx] = -1;
          cbp_out[idx] = 0;
        }
        continue;
      }
      const int hx = mvx & 1, hy = mvy & 1;
      const int x0 = bx + (mvx >> 1), y0 = by + (mvy >> 1);
      const int uvdxy = (((mvy & 1) << 1) | (mvx & 1)) | (mvy & 2) | ((mvx & 2) >> 1);
      const int uhx = uvdxy & 1, uhy = (uvdxy >> 1) & 1;
      const int uvx = x0 >> 1, uvy = y0 >> 1;
      const bool y_in = x0 >= 0 && y0 >= 0 && x0 + 16 + hx <= w && y0 + 16 + hy <= h;
      if (y_in) {
        for (int word = tid; word < 64; word += 32) {
          const int y = word >> 2;
          const int x = (word & 3) * 4;
          const unsigned char *p = ref_y + (y0 + y) * stride + x0 + x;
          unsigned v;
          if (!hx && !hy)
            v = load4(p);
          else if (hx && !hy)
            v = uavg2(load4(p), load4(p + 1));
          else if (!hx && hy)
            v = uavg2(load4(p), load4(p + stride));
          else
            v = qavg4(load4(p), load4(p + 1), load4(p + stride), load4(p + stride + 1));
          sPredY[y * 16 + x] = (unsigned char)v;
          sPredY[y * 16 + x + 1] = (unsigned char)(v >> 8);
          sPredY[y * 16 + x + 2] = (unsigned char)(v >> 16);
          sPredY[y * 16 + x + 3] = (unsigned char)(v >> 24);
        }
      } else if (tid < 16) {
        for (int y = 0; y < 16; y++)
          sPredY[y * 16 + tid] =
              (unsigned char)hp_sample(ref_y, stride, w, h, x0 + tid, y0 + y, hx, hy);
      }
      const bool c_in = uvx >= 0 && uvy >= 0 && uvx + 8 + uhx <= cw && uvy + 8 + uhy <= ch;
      if (c_in) {
        for (int word = tid; word < 16; word += 32) {
          const int y = word >> 1;
          const int x = (word & 1) * 4;
          const unsigned char *pu = ref_u + (uvy + y) * cw + uvx + x;
          const unsigned char *pv = ref_v + (uvy + y) * cw + uvx + x;
          auto samp4 = [&](const unsigned char *p) -> unsigned {
            if (!uhx && !uhy)
              return load4(p);
            if (uhx && !uhy)
              return uavg2(load4(p), load4(p + 1));
            if (!uhx && uhy)
              return uavg2(load4(p), load4(p + cw));
            return qavg4(load4(p), load4(p + 1), load4(p + cw), load4(p + cw + 1));
          };
          const unsigned vu = samp4(pu), vv = samp4(pv);
          const int i = y * 8 + x;
          sPredU[i] = (unsigned char)vu;
          sPredU[i + 1] = (unsigned char)(vu >> 8);
          sPredU[i + 2] = (unsigned char)(vu >> 16);
          sPredU[i + 3] = (unsigned char)(vu >> 24);
          sPredV[i] = (unsigned char)vv;
          sPredV[i + 1] = (unsigned char)(vv >> 8);
          sPredV[i + 2] = (unsigned char)(vv >> 16);
          sPredV[i + 3] = (unsigned char)(vv >> 24);
        }
      } else {
        for (int i = tid; i < 64; i += 32) {
          sPredU[i] = (unsigned char)hp_sample(ref_u, cw, cw, ch, uvx + (i & 7), uvy + (i >> 3), uhx, uhy);
          sPredV[i] = (unsigned char)hp_sample(ref_v, cw, cw, ch, uvx + (i & 7), uvy + (i >> 3), uhx, uhy);
        }
      }
    }
    __syncthreads();
    if (k > 0 && mv && sad) {
      const int i0 = tid * 8;
      int psad = __vsadu4(load4(sCurY + i0), load4(sPredY + i0)) +
                 __vsadu4(load4(sCurY + i0 + 4), load4(sPredY + i0 + 4));
      psad += __shfl_xor_sync(0xffffffff, psad, 16);
      psad += __shfl_xor_sync(0xffffffff, psad, 8);
      psad += __shfl_xor_sync(0xffffffff, psad, 4);
      psad += __shfl_xor_sync(0xffffffff, psad, 2);
      psad += __shfl_xor_sync(0xffffffff, psad, 1);
      if (tid == 0)
        sSkip = (psad >= sad_limit);
      __syncthreads();
      if (sSkip) {
        if (tid == 0) {
          const int idx = mvi * nper + k;
          dist[idx] = 0.f;
          bits[idx] = -1;
          cbp_out[idx] = 0;
        }
        continue;
      }
    }
    if (tid == 0) {
      sDist = 0.f;
      sBits = 0;
      sCbp = 0;
    }
    __syncthreads();
    const int qmul = q * 2;
    const int qadd = (q - 1) | 1;
    for (int blk = 0; blk < 6; blk++) {
      if (blk < 4) {
        const int ox = (blk & 1) * 8, oy = (blk >> 1) * 8;
        for (int i = tid; i < 64; i += 32)
          a[i] = (float)sCurY[(oy + (i >> 3)) * 16 + ox + (i & 7)] -
                 (float)sPredY[(oy + (i >> 3)) * 16 + ox + (i & 7)];
      } else {
        const unsigned char *c = blk == 4 ? sCurU : sCurV;
        const unsigned char *p = blk == 4 ? sPredU : sPredV;
        for (int i = tid; i < 64; i += 32)
          a[i] = (float)c[i] - (float)p[i];
      }
      __syncthreads();
      for (int pass = 0; pass < 2; pass++) {
        const int row = pass * 4 + tid / 8;
        const int col = tid % 8;
        float acc = 0.f;
#pragma unroll
        for (int n = 0; n < 8; n++)
          acc += kC[col][n] * a[row * 8 + n];
        b[row * 8 + col] = acc;
      }
      __syncthreads();
      for (int pass = 0; pass < 2; pass++) {
        const int x = pass * 4 + tid / 8;
        const int row = tid % 8;
        float acc = 0.f;
#pragma unroll
        for (int n = 0; n < 8; n++)
          acc += kC[row][n] * b[n * 8 + x];
        a[row * 8 + x] = acc;
      }
      __syncthreads();
      /* Quant and per-coeff error run in parallel. Thread 0 adds the error in coefficient
       * order, so the distortion matches the serial sum. */
      const int cls = blk < 4 ? (int)((classes >> (2 * blk)) & 3u) : -1;
      int first, second;
      quant_pair(a, b, tid, q, motion_quality, cls, first, second, seams, blk);
      const int lev_base = ((int)mvi * nper + k) * 384 + blk * 64;
      for (int i = tid; i < 64; i += 32) {
        const float c = a[i];
        const int l = i < 32 ? first : second;
        sLev[i] = l;
        levels[lev_base + i] = (short)l;
        const float rec = l == 0 ? 0.f : (float)(l > 0 ? l * qmul + qadd : l * qmul - qadd);
        const float e = c - rec;
        sErr[i] = e * e;
      }
      __syncthreads();
      const int z0 = kZz[tid];
      const int z1 = kZz[tid + 32];
      if (motion_quality && blk < 4 && (k == 0 || four) && q >= 2) {
        const unsigned lo = __ballot_sync(0xffffffffu, sLev[z0] != 0);
        const unsigned hi = __ballot_sync(0xffffffffu, sLev[z1] != 0);
        // Check both the primary prediction and a four-vector alternative.
        constexpr float lambda = .70f;
        tail_rd(a, sLev, sErr, levels + lev_base, lo | ((uint64_t)hi << 32), q, lambda * q * q, cls);
      }
      if (motion_quality && blk < 3) {
        // The final levels, including trellis changes, drive the next
        // block. Reuse the transform scratch only after all lanes read it.
        for (int i = tid; i < 64; i += 32) {
          const int l = sLev[i];
          b[i] = a[i] - (qmul * l + (l > 0 ? qadd : (l < 0 ? -qadd : 0)));
        }
        __syncwarp();
        project_seam(seams[blk], b, tid);
      }
      const int lv0 = sLev[z0];
      const int lv1 = sLev[z1];
      const unsigned mlo = __ballot_sync(0xffffffffu, lv0 != 0);
      const unsigned mhi = __ballot_sync(0xffffffffu, lv1 != 0);
      const uint64_t nz = (uint64_t)mlo | ((uint64_t)mhi << 32);
      int mybits = 0;
      if (nz) {
        const int msb = 63 - __clzll(nz);
        auto add_sym = [&](int pos, int level) {
          if (!level)
            return;
          const uint64_t below = nz & (((uint64_t)1 << pos) - 1);
          const int prev = below ? 63 - __clzll(below) : -1;
          mybits += rl_bits_dev(pos - prev - 1, level, pos == msb);
        };
        add_sym(tid, lv0);
        add_sym(tid + 32, lv1);
      }
      for (int off = 16; off > 0; off >>= 1)
        mybits += __shfl_xor_sync(0xffffffffu, mybits, off);
      if (tid == 0) {
        float distb = 0.f;
        for (int i = 0; i < 64; i++)
          distb += sErr[i];
        sDist += distb;
        if (mybits) {
          sBits += mybits;
          sCbp |= 1 << (5 - blk);
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      const int idx = mvi * nper + k;
      dist[idx] = sDist;
      bits[idx] = sBits;
      // Bits 0..5 are always the CBP. Upper bits carry an optional
      // absolute quantizer from RD through selection to reconstruction.
      cbp_out[idx] = sCbp | (q != frame_q ? q << 6 : 0);
    }
  }
}

__constant__ unsigned char kPHeader[64];

bool upload_p_headers(const unsigned char *headers) {
  return cudaMemcpyToSymbol(kPHeader, headers, 64) == cudaSuccess;
}

struct SelectData {
  float dist[3], intra;
  int rate[3]; // (coefficient + header bits) << 6 | cbp, negative if unavailable
  unsigned me, pred;
};

__device__ __forceinline__ unsigned pack_mv(int dx, int dy) {
  return (unsigned short)dx | ((unsigned)dy << 16);
}

// At step t=x+2*y, left and top-right were chosen at t-1, top at t-2.
// One warp can therefore reproduce the raster predictors without atomics.
__global__ void p_select_kernel(int cols, int rows, const int *mv, const float *dist,
                                const int *bits, const int *cbp, const float *intra,
                                float lambda, int *which, PChoice *out,
                                unsigned char *recon) {
  // Each entry is consumed exactly once before the choice is written over it.
  union Entry { SelectData in; PChoice result; };
  __shared__ Entry data[kMaxSelectMB];
  __shared__ int mvd[65];
  const int y = threadIdx.x;
  if (y <= 64)
    mvd[y] = mvd_bits_dev(y);
  for (int i = y; i < cols * rows; i += blockDim.x) {
    int vx, vy;
    rd_predict(mv, i, i % cols, i / cols, cols, vx, vy);
    SelectData &d = data[i].in;
    d.me = pack_mv(mv[2 * i], mv[2 * i + 1]);
    d.pred = pack_mv(vx, vy);
    d.intra = intra[i];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int j = 3 * i + k, c = cbp[j] & 63;
      d.dist[k] = dist[j];
      d.rate[k] = bits[j] < 0 ? -1 : ((bits[j] + kPHeader[c]) << 6) | c;
    }
  }
  __syncthreads();

  unsigned last = 0, before = 0;
  for (int t = 0; y < 32 && t < cols + 2 * (rows - 1); ++t) {
    const int x = t - 2 * y;
    const unsigned top = __shfl_up_sync(0xffffffffu, before, 1);
    const unsigned tr = __shfl_up_sync(0xffffffffu, last, 1);
    unsigned chosen = 0;
    if (y < rows && (unsigned)x < (unsigned)cols) {
      const int i = y * cols + x;
      const SelectData &d = data[i].in;
      const int px = y ? median3_dev((short)last, (short)top, (short)tr) : (short)last;
      const int py = y ? median3_dev((short)(last >> 16), (short)(top >> 16), (short)(tr >> 16))
                       : (short)(last >> 16);
      float score = 1e30f;
      int best = 0, pattern = 0;
      #pragma unroll
      for (int k = 0; k < 3; ++k) {
        const unsigned v = k == 0 ? d.me : (k == 1 ? 0 : d.pred);
        const int dx = (short)v, dy = (short)(v >> 16);
        const int r = d.rate[k], c = r & 63;
        const int rate = !v && !c ? 1 : (r >> 6) + mvd[min(abs(dx - px), 64)]
                                                + mvd[min(abs(dy - py), 64)];
        const float cost = __fadd_rn(d.dist[k], __fmul_rn(lambda, (float)rate));
        if (r >= 0 && cost < score) {
          score = cost;
          best = k;
          chosen = v;
          pattern = c;
        }
      }
      if (d.intra < score) {
        best = 3;
        pattern = 63;
        chosen = 0;
      }
      data[i].result = {(short)chosen, (short)(chosen >> 16), (short)px, (short)py, best, pattern};
    }
    before = last;
    last = chosen;
  }
  __syncthreads();

  // Coalesced writes to the host choices and the same layout used by launch_recon.
  const int count = cols * rows;
  int *vectors = reinterpret_cast<int *>(recon + ((count + 3) & ~3));
  int *patterns = vectors + 2 * count;
  for (int i = y; i < count; i += blockDim.x) {
    PChoice p = data[i].result;
    const bool inter = p.best != 3 && (p.dx || p.dy || p.cbp);
    which[i] = inter ? p.best : -1;
    recon[i] = p.best == 3 ? 1 : (inter ? 2 : 0);
    vectors[2 * i] = p.dx;
    vectors[2 * i + 1] = p.dy;
    if (inter)
      p.cbp = cbp[3 * i + p.best];
    patterns[i] = p.cbp;
    out[i] = p;
  }
}

bool launch_p_select(int cols, int rows, const int *mv, const float *dist, const int *bits,
                     const int *cbp, const float *intra, float lambda, int *which,
                     PChoice *out, unsigned char *recon, cudaStream_t stream) {
  p_select_kernel<<<1, 256, 0, stream>>>(cols, rows, mv, dist, bits, cbp, intra, lambda,
                                         which, out, recon);
  return cudaGetLastError() == cudaSuccess;
}

void upload_inter_rl_len(const void *bytes) {
  cudaMemcpyToSymbol(kInterLen, bytes, 2 * 64 * 64);
}

__device__ int rl_bits_dev(int run, int level, int last) {
  const int a = level < 0 ? -level : level;
  if (a < 64 && run < 64) {
    const int n = kInterLen[(((last ? 1 : 0) * 64 + run) * 64) + a];
    if (n)
      return n + 1;
  }
  return 30;
}

/* Same DP as quantize_inter_trellis. Working set is shared so it does not spill to local memory.
 * One block at a time; the caller is a single thread. */
__device__ int trellis_block(const float *dct, int qmul, int qadd, float lambda, int coef[64],
                             float *c, float *zp, float *dist, int *cand, int *ncand, int *neg,
                             int *pos, int *from, int *lev, float *score) {
  int last_pos = -1;
  zp[0] = 0.f;
  for (int i = 0; i < 64; i++) {
    const float v = dct[kZz[i]];
    const float a = v < 0.f ? -v : v;
    neg[i] = v < 0.f;
    c[i] = a;
    zp[i + 1] = zp[i] + a * a;
    int lv = (int)(a / (float)qmul);
    const float up = a - (float)((lv + 1) * qmul + qadd);
    const float dn = lv ? a - (float)(lv * qmul + qadd) : a;
    if (up * up < dn * dn)
      lv++;
    if (lv > 2047)
      lv = 2047;
    ncand[i] = 0;
    const int lo = lv > 1 ? lv - 1 : 1;
    for (int l = lv; l >= lo; l--) {
      const float e = a - (float)(l * qmul + qadd);
      cand[i * 2 + ncand[i]] = l;
      dist[i * 2 + ncand[i]] = e * e;
      ncand[i]++;
    }
    if (ncand[i])
      last_pos = i;
    coef[kZz[i]] = 0;
  }
  if (last_pos < 0)
    return 0;
  int n = 0;
  float best = zp[last_pos + 1];
  int best_node = -2, best_prev = -1, best_lev = 0;
  for (int i = 0; i <= last_pos; i++) {
    if (!ncand[i])
      continue;
    float s_nl = 1e30f, s_l = 1e30f;
    int f_nl = -1, l_nl = 0, f_l = -1, l_l = 0;
    const int k0 = n - 9;
    for (int k = (k0 > -1 ? k0 : -1); k < n; k++) {
      const int pp = k < 0 ? -1 : pos[k];
      const float zbefore = pp + 1 > i - 1 ? 0.f : zp[i] - zp[pp + 1];
      const float base = (k < 0 ? 0.f : score[k]) + zbefore;
      const int run = i - pp - 1;
      for (int t = 0; t < ncand[i]; t++) {
        const float d = base + dist[i * 2 + t];
        const float an = d + lambda * (float)rl_bits_dev(run, cand[i * 2 + t], 0);
        const float bl = d + lambda * (float)rl_bits_dev(run, cand[i * 2 + t], 1);
        if (an < s_nl) {
          s_nl = an;
          f_nl = k;
          l_nl = cand[i * 2 + t];
        }
        if (bl < s_l) {
          s_l = bl;
          f_l = k;
          l_l = cand[i * 2 + t];
        }
      }
    }
    const float zafter = i + 1 > last_pos ? 0.f : zp[last_pos + 1] - zp[i + 1];
    if (s_l + zafter < best) {
      best = s_l + zafter;
      best_node = n;
      best_prev = f_l;
      best_lev = l_l;
    }
    pos[n] = i;
    score[n] = s_nl;
    from[n] = f_nl;
    lev[n] = l_nl;
    n++;
  }
  if (best_node == -2)
    return 0;
  coef[kZz[pos[best_node]]] = neg[pos[best_node]] ? -best_lev : best_lev;
  for (int k = best_prev; k >= 0; k = from[k])
    coef[kZz[pos[k]]] = neg[pos[k]] ? -lev[k] : lev[k];
  return 1;
}

__global__ void rd_trellis_kernel(const float *__restrict__ dct, const int *__restrict__ which,
                                  int nper, int q, float lambda, int *__restrict__ coef_out,
                                  int *__restrict__ cbp_out) {
  const int mvi = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const int k = which[mvi];
  __shared__ float sc[64], szp[65], sdist[128], sscore[64];
  __shared__ int scand[128], sncand[64], sneg[64], spos[64], sfrom[64], slev[64];
  if (k < 0) {
    if (tid == 0)
      cbp_out[mvi] = 0;
    return;
  }
  if (tid == 0) {
    const int qmul = q * 2;
    const int qadd = (q - 1) | 1;
    int cbp = 0;
    for (int blk = 0; blk < 6; blk++) {
      const float *src = dct + ((size_t)mvi * nper + k) * 384 + blk * 64;
      int coef[64];
      const int any = trellis_block(src, qmul, qadd, lambda, coef, sc, szp, sdist, scand, sncand,
                                    sneg, spos, sfrom, slev, sscore);
      int *dst = coef_out + (size_t)mvi * 384 + blk * 64;
      for (int i = 0; i < 64; i++)
        dst[i] = coef[i];
      if (any)
        cbp |= 1 << (5 - blk);
    }
    cbp_out[mvi] = cbp;
  }
}

void launch_rd_inter(const unsigned char *cur_y, const unsigned char *ref_y,
                     const unsigned char *cur_u, const unsigned char *ref_u,
                     const unsigned char *cur_v, const unsigned char *ref_v, int w, int h,
                     int stride, const int *dx, const int *dy, const int *mv, const int *sad,
                     int nmb, int nper, int q, float *dct, short *levels, float *dist, int *bits,
                     int *cbp, cudaStream_t stream, bool motion_quality, bool split) {
  rd_dct_kernel<<<nmb, 32, 0, stream>>>(cur_y, ref_y, cur_u, ref_u, cur_v, ref_v, w, h, stride,
                                        dx, dy, mv, sad, nper, q, dct, levels, dist, bits, cbp,
                                        motion_quality, split);
  CHECK_CUDA(cudaGetLastError());
}

void launch_rd_trellis(const float *dct, const int *which, int nmb, int nper, int q, float lambda,
                       int *coef, int *cbp, cudaStream_t stream) {
  rd_trellis_kernel<<<nmb, 32, 0, stream>>>(dct, which, nper, q, lambda, coef, cbp);
  CHECK_CUDA(cudaGetLastError());
}

__global__ void rd_gather_kernel(const float *__restrict__ dct, const int *__restrict__ which,
                                 int nper, float *__restrict__ out) {
  const int mvi = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const int k = which[mvi];
  float *dst = out + (size_t)mvi * 384;
  if (k < 0) {
    for (int i = tid; i < 384; i += 32)
      dst[i] = 0.f;
    return;
  }
  const float *src = dct + ((size_t)mvi * nper + k) * 384;
  for (int i = tid; i < 384; i += 32)
    dst[i] = src[i];
}

void launch_rd_gather(const float *dct, const int *which, int nmb, int nper, float *out,
                      cudaStream_t stream) {
  rd_gather_kernel<<<nmb, 32, 0, stream>>>(dct, which, nper, out);
  CHECK_CUDA(cudaGetLastError());
}

__global__ void rd_gather_levels_kernel(const short *__restrict__ levels, const int *__restrict__ which,
                                        int nper, short *__restrict__ out, const int *__restrict__ cbp,
                                        short *__restrict__ mapped) {
  const int mvi = (int)blockIdx.x;
  const int k = which[mvi];
  const int lane = (int)threadIdx.x;
  short *dst = out + (size_t)mvi * 384;
  if (!mapped) {
    for (int i = lane; i < 384; i += 32)
      dst[i] = k < 0 ? 0 : levels[((size_t)mvi * nper + k) * 384 + i];
    return;
  }
  if (k < 0)
    return;
  const size_t idx = (size_t)mvi * nper + k;
  const int mask = cbp[idx];
  /* Recon and VLC both gate every block on CBP. Uncoded storage stays untouched. */
  for (int b = 0; b < 6; ++b) {
    if (!(mask & (32 >> b)))
      continue;
    const int i = b * 64 + lane * 2;
    const short2 pair = *reinterpret_cast<const short2 *>(levels + idx * 384 + i);
    *reinterpret_cast<short2 *>(dst + i) = pair;
    *reinterpret_cast<short2 *>(mapped + (size_t)mvi * 384 + i) = pair;
  }
}

bool launch_rd_gather_levels(const short *levels, const int *which, int nmb, int nper, short *out,
                             const int *cbp, short *mapped, cudaStream_t stream) {
  rd_gather_levels_kernel<<<nmb, 32, 0, stream>>>(levels, which, nper, out, cbp, mapped);
  return cudaGetLastError() == cudaSuccess;
}

#include "idct_dev.cuh"

__constant__ int kYdc[32] = {
    0, 8, 8, 8, 8, 10, 12, 14, 16, 17, 18, 19, 20, 21, 22, 23,
    24, 25, 26, 27, 28, 29, 30, 31, 32, 34, 36, 38, 40, 42, 44, 46};
__constant__ int kCdc[32] = {
    0, 8, 8, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14,
    14, 15, 15, 16, 16, 17, 17, 18, 18, 19, 20, 21, 22, 23, 24, 25};

__device__ void dequant_inter_dev(short *b, int qmul, int qadd) {
  for (int i = 0; i < 64; i++) {
    const int l = b[i];
    if (l > 0)
      b[i] = (short)(l * qmul + qadd);
    else if (l < 0)
      b[i] = (short)(l * qmul - qadd);
  }
}

__device__ void dequant_intra_dev(short *b, int qmul, int qadd, int dc_scale) {
  b[0] = (short)(b[0] * dc_scale);
  for (int i = 1; i < 64; i++) {
    const int l = b[i];
    if (l > 0)
      b[i] = (short)(l * qmul + qadd);
    else if (l < 0)
      b[i] = (short)(l * qmul - qadd);
  }
}

__device__ void store8(unsigned char *p, int stride, const short *idct, int add) {
  for (int y = 0; y < 8; y++) {
    for (int x = 0; x < 8; x++) {
      int v = idct[y * 8 + x];
      if (add)
        v += p[y * stride + x];
      if (v < 0)
        v = 0;
      if (v > 255)
        v = 255;
      p[y * stride + x] = (unsigned char)v;
    }
  }
}

__device__ void mc_plane(unsigned char *dst, int dw, int dh, const unsigned char *ref, int stride,
                         int rw, int rh, int x0, int y0, int hx, int hy, int tid) {
  const int n = dw * dh;
  for (int i = tid; i < n; i += 32) {
    const int y = i / dw, x = i - y * dw;
    dst[i] = (unsigned char)hp_sample(ref, stride, rw, rh, x0 + x, y0 + y, hx, hy);
  }
}

__global__ void recon_kernel(const unsigned char *__restrict__ ref_y,
                             const unsigned char *__restrict__ ref_u,
                             const unsigned char *__restrict__ ref_v,
                             unsigned char *__restrict__ dst_y, unsigned char *__restrict__ dst_u,
                             unsigned char *__restrict__ dst_v, const unsigned char *__restrict__ kind,
                             const int *__restrict__ mv, const int *__restrict__ cbp,
                             const short *__restrict__ inter_coef, const short *__restrict__ intra_coef,
                             const int *__restrict__ intra_slot, int q, int w, int h,
                             const int *split, const int *which) {
  const int mvi = (int)blockIdx.x;
  const int nmb = (w >> 4) * (h >> 4);
  if (mvi >= nmb)
    return;
  const int tid = (int)threadIdx.x;
  const int mb_w = w >> 4;
  const int mx = mvi % mb_w, my = mvi / mb_w;
  const int cw = w >> 1;
  const int knd = kind[mvi];
  const int dx = mv[mvi * 2], dy = mv[mvi * 2 + 1];
  const int x0 = mx * 16 + (dx >> 1), y0 = my * 16 + (dy >> 1);
  const int uvdxy = (((dy & 1) << 1) | (dx & 1)) | (dy & 2) | ((dx & 2) >> 1);
  __shared__ unsigned char py[256], pu[64], pv[64];
  __shared__ short shb[64];
  __shared__ int row_nz[8];
  __shared__ int col_mode;
  if (knd == 1) {
    /* intra: no prediction */
  } else if (split && which[mvi] == 2) {
    predict_4mv(py, pu, pv, ref_y, ref_u, ref_v, w, h, mx * 16, my * 16, split + 8 * mvi);
  } else {
    mc_plane(py, 16, 16, ref_y, w, w, h, x0, y0, dx & 1, dy & 1, tid);
    mc_plane(pu, 8, 8, ref_u, cw, cw, h >> 1, x0 >> 1, y0 >> 1, uvdxy & 1, (uvdxy >> 1) & 1, tid);
    mc_plane(pv, 8, 8, ref_v, cw, cw, h >> 1, x0 >> 1, y0 >> 1, uvdxy & 1, (uvdxy >> 1) & 1, tid);
  }
  __syncthreads();
  const int blocks = (knd == 0) ? 0 : cbp[mvi] & 63;
  if (knd == 2 && (cbp[mvi] >> 6))
    q = cbp[mvi] >> 6;
  const int islot = (knd == 1 && intra_slot) ? intra_slot[mvi] : -1;
  for (int b = 0; b < 6; b++) {
    const bool coded = knd == 1 || (knd != 0 && ((blocks >> (5 - b)) & 1));
    if (!coded)
      continue;
    const short *src = (knd == 1) ? intra_coef + ((size_t)islot * 6 + b) * 64
                                  : inter_coef + ((size_t)mvi * 6 + b) * 64;
    for (int i = tid; i < 64; i += 32) {
      int l = src[i];
      if (knd == 1) {
        if (i == 0)
          l *= (b < 4 ? kYdc[q] : kCdc[q]);
        else if (l > 0)
          l = l * (q * 2) + ((q - 1) | 1);
        else if (l < 0)
          l = l * (q * 2) - ((q - 1) | 1);
      } else if (l > 0) {
        l = l * (q * 2) + ((q - 1) | 1);
      } else if (l < 0) {
        l = l * (q * 2) - ((q - 1) | 1);
      }
      shb[i] = (short)l;
    }
    __syncthreads();
    if (tid < 8) {
      short *rowp = shb + tid * 8;
      int nz = 0;
      switch (tid) {
        case 0: nz = idct_row(rowp, TAB04, RND0); break;
        case 1: nz = idct_row(rowp, TAB17, RND1); break;
        case 2: nz = idct_row(rowp, TAB26, RND2); break;
        case 3: nz = idct_row(rowp, TAB35, RND3); break;
        case 4: nz = idct_row(rowp, TAB04, RND4); break;
        case 5: nz = idct_row(rowp, TAB35, RND5); break;
        case 6: nz = idct_row(rowp, TAB26, RND6); break;
        default: nz = idct_row(rowp, TAB17, RND7); break;
      }
      row_nz[tid] = nz;
    }
    __syncthreads();
    if (tid == 0) {
      int rows = 0x07;
      if (row_nz[3]) rows |= 0x08;
      if (row_nz[4]) rows |= 0x10;
      if (row_nz[5]) rows |= 0x20;
      if (row_nz[6]) rows |= 0x40;
      if (row_nz[7]) rows |= 0x80;
      col_mode = (rows & 0xF0) ? 2 : (rows & 0x08) ? 1 : 0;
    }
    __syncthreads();
    if (tid < 8) {
      if (col_mode == 2)
        idct_col_8(shb + tid);
      else if (col_mode == 1)
        idct_col_4(shb + tid);
      else
        idct_col_3(shb + tid);
    }
    __syncthreads();
    if (tid < 8) {
      unsigned char *p = (b < 4) ? py + (b >> 1) * 128 + (b & 1) * 8 + tid * 16
                                 : (b == 4 ? pu : pv) + tid * 8;
      for (int x = 0; x < 8; x++) {
        int v = shb[tid * 8 + x];
        if (knd != 1)
          v += p[x];
        if (v < 0) v = 0;
        if (v > 255) v = 255;
        p[x] = (unsigned char)v;
      }
    }
    __syncthreads();
  }
  unsigned char *oy = dst_y + my * 16 * w + mx * 16;
  unsigned char *du = dst_u + my * 8 * cw + mx * 8;
  unsigned char *dv = dst_v + my * 8 * cw + mx * 8;
  for (int i = tid; i < 256; i += 32)
    oy[(i >> 4) * w + (i & 15)] = py[i];
  for (int i = tid; i < 64; i += 32) {
    du[(i >> 3) * cw + (i & 7)] = pu[i];
    dv[(i >> 3) * cw + (i & 7)] = pv[i];
  }
}

__global__ void splat_intra_kernel(short *__restrict__ coef, const int *__restrict__ mb,
                                   const short *__restrict__ src, int n) {
  const int k = (int)blockIdx.x;
  if (k >= n)
    return;
  short *dst = coef + (size_t)mb[k] * 384;
  const short *s = src + (size_t)k * 384;
  for (int i = (int)threadIdx.x; i < 384; i += 32)
    dst[i] = s[i];
}

void launch_splat_intra(short *coef, const int *mb, const short *src, int n, cudaStream_t stream) {
  if (n <= 0)
    return;
  splat_intra_kernel<<<n, 32, 0, stream>>>(coef, mb, src, n);
  CHECK_CUDA(cudaGetLastError());
}

void launch_recon(const unsigned char *ref_y, const unsigned char *ref_u, const unsigned char *ref_v,
                  unsigned char *dst_y, unsigned char *dst_u, unsigned char *dst_v,
                  const unsigned char *kind, const int *mv, const int *cbp, const short *inter_coef,
                  const short *intra_coef, const int *intra_slot, int nmb, int q, int w, int h,
                  const int *split, const int *which, cudaStream_t stream) {
  recon_kernel<<<nmb, 32, 0, stream>>>(ref_y, ref_u, ref_v, dst_y, dst_u, dst_v, kind, mv, cbp,
                                      inter_coef, intra_coef, intra_slot, q, w, h, split, which);
  CHECK_CUDA(cudaGetLastError());
}

__device__ unsigned bq_samp4(const unsigned char *p, int stride, int hx, int hy) {
  if (!hx && !hy)
    return load4(p);
  if (hx && !hy)
    return uavg2(load4(p), load4(p + 1));
  if (!hx && hy)
    return uavg2(load4(p), load4(p + stride));
  return qavg4(load4(p), load4(p + 1), load4(p + stride), load4(p + stride + 1));
}

__device__ void bq_store4(unsigned char *dst, unsigned v) {
  dst[0] = (unsigned char)v;
  dst[1] = (unsigned char)(v >> 8);
  dst[2] = (unsigned char)(v >> 16);
  dst[3] = (unsigned char)(v >> 24);
}

/* Half-pel MC of one macroblock. Same rounding and chroma MV as copy_block_hp. */
__device__ void bq_fill(unsigned char *py, unsigned char *pu, unsigned char *pv,
                        const unsigned char *ry, const unsigned char *ru, const unsigned char *rv,
                        int w, int h, int mx, int my, int dx, int dy, int tid) {
  const int cw = w >> 1, ch = h >> 1;
  const int hx = dx & 1, hy = dy & 1;
  const int x0 = mx * 16 + (dx >> 1);
  const int y0 = my * 16 + (dy >> 1);
  const int uvdxy = (((dy & 1) << 1) | (dx & 1)) | (dy & 2) | ((dx & 2) >> 1);
  const int uhx = uvdxy & 1, uhy = (uvdxy >> 1) & 1;
  const int uvx = x0 >> 1, uvy = y0 >> 1;
  const bool y_in = x0 >= 0 && y0 >= 0 && x0 + 16 + hx <= w && y0 + 16 + hy <= h;
  if (y_in) {
    for (int word = tid; word < 64; word += 32) {
      const int y = word >> 2;
      const int x = (word & 3) * 4;
      const unsigned char *p = ry + (y0 + y) * w + x0 + x;
      unsigned v;
      if (!hx && !hy)
        v = load4(p);
      else if (hx && !hy)
        v = uavg2(load4(p), load4(p + 1));
      else if (!hx && hy)
        v = uavg2(load4(p), load4(p + w));
      else
        v = qavg4(load4(p), load4(p + 1), load4(p + w), load4(p + w + 1));
      bq_store4(py + y * 16 + x, v);
    }
  } else {
    for (int i = tid; i < 256; i += 32)
      py[i] = (unsigned char)hp_sample(ry, w, w, h, x0 + (i & 15), y0 + (i >> 4), hx, hy);
  }
  const bool c_in = uvx >= 0 && uvy >= 0 && uvx + 8 + uhx <= cw && uvy + 8 + uhy <= ch;
  if (c_in) {
    for (int word = tid; word < 16; word += 32) {
      const int y = word >> 1;
      const int x = (word & 1) * 4;
      const unsigned char *pu0 = ru + (uvy + y) * cw + uvx + x;
      const unsigned char *pv0 = rv + (uvy + y) * cw + uvx + x;
      const unsigned vu = bq_samp4(pu0, cw, uhx, uhy);
      const unsigned vv = bq_samp4(pv0, cw, uhx, uhy);
      const int i = y * 8 + x;
      bq_store4(pu + i, vu);
      bq_store4(pv + i, vv);
    }
  } else {
    for (int i = tid; i < 64; i += 32) {
      pu[i] = (unsigned char)hp_sample(ru, cw, cw, ch, uvx + (i & 7), uvy + (i >> 3), uhx, uhy);
      pv[i] = (unsigned char)hp_sample(rv, cw, cw, ch, uvx + (i & 7), uvy + (i >> 3), uhx, uhy);
    }
  }
  __syncthreads();
}

__device__ void bq_avg(unsigned char *dst, const unsigned char *src, int words, int tid) {
  for (int i = tid; i < words; i += 32) {
    const unsigned v = uavg2(load4(dst + i * 4), load4(src + i * 4));
    bq_store4(dst + i * 4, v);
  }
}

__constant__ int kDia4_dev[4][2] = {{0, -1}, {0, 1}, {-1, 0}, {1, 0}};
__constant__ unsigned char kMvdLenF1[33] = {1,  2,  3,  4,  6,  7,  7,  7,  9,  9,  9,
                                            10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
                                            10, 10, 10, 11, 11, 11, 11, 11, 11, 12, 12};

__device__ int mvd_bits_f1_dev(int v) {
  if (v == 0)
    return 1;
  int a = v < 0 ? -v : v;
  if (a > 32)
    a = 32;
  return (int)kMvdLenF1[a] + 1;
}

__device__ void direct_mv_dev(int colx, int coly, int trb, int trd, int ddx, int ddy,
                              int &fx, int &fy, int &bx, int &by) {
  if (trd < 1)
    trd = 1;
  fx = (colx * trb) / trd + ddx;
  fy = (coly * trb) / trd + ddy;
  bx = ddx ? fx - colx : (colx * (trb - trd)) / trd;
  by = ddy ? fy - coly : (coly * (trb - trd)) / trd;
}

__device__ int sad_avg16_warp(const unsigned char shY[256], const unsigned char *__restrict__ fwd_y,
                              const unsigned char *__restrict__ bwd_y, int w, int h, int mx, int my,
                              int fdx, int fdy, int bdx, int bdy, int lane) {
  const int fx = mx * 16 + (fdx >> 1), fy0 = my * 16 + (fdy >> 1);
  const int bx = mx * 16 + (bdx >> 1), by0 = my * 16 + (bdy >> 1);
  const int fhx = fdx & 1, fhy = fdy & 1, bhx = bdx & 1, bhy = bdy & 1;
  const bool inside = fx >= 0 && fy0 >= 0 && fx + 16 + fhx <= w && fy0 + 16 + fhy <= h &&
                      bx >= 0 && by0 >= 0 && bx + 16 + bhx <= w && by0 + 16 + bhy <= h;
  int s = 0;
  if (inside) {
#pragma unroll
    for (int pass = 0; pass < 2; pass++) {
      const int word = lane + pass * 32;
      const int y = word >> 2;
      const int x = (word & 3) * 4;
      const unsigned fw = bq_samp4(fwd_y + (fy0 + y) * w + fx + x, w, fhx, fhy);
      const unsigned bw = bq_samp4(bwd_y + (by0 + y) * w + bx + x, w, bhx, bhy);
      s += __vsadu4(load4(shY + word * 4), uavg2(fw, bw));
    }
  } else {
    for (int i = lane; i < 256; i += 32) {
      const int y = i >> 4, x = i & 15;
      const int a = hp_sample(fwd_y, w, w, h, fx + x, fy0 + y, fhx, fhy);
      const int b = hp_sample(bwd_y, w, w, h, bx + x, by0 + y, bhx, bhy);
      const int d = (int)shY[i] - ((a + b + 1) >> 1);
      s += d < 0 ? -d : d;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    s += __shfl_xor_sync(0xffffffffu, s, o);
  return s;
}

__device__ int letter_block_warp(const unsigned char shY[256], int lane) {
  int mn = 255, mx = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int v = (int)shY[lane * 8 + i];
    if (v < mn) mn = v;
    if (v > mx) mx = v;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const int omn = __shfl_xor_sync(0xffffffffu, mn, o);
    const int omx = __shfl_xor_sync(0xffffffffu, mx, o);
    if (omn < mn) mn = omn;
    if (omx > mx) mx = omx;
  }
  if (mx - mn < 32)
    return 0;
  int near = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int v = (int)shY[lane * 8 + i];
    if (v - mn <= 24 || mx - v <= 24)
      near++;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    near += __shfl_xor_sync(0xffffffffu, near, o);
  return near >= 192 ? 1 : 0;
}

__global__ void b_pre_skip_kernel(const unsigned char *__restrict__ cur_y,
                                  const unsigned char *__restrict__ fwd_y,
                                  const unsigned char *__restrict__ bwd_y, int w, int h,
                                  const int *__restrict__ coloc_mv,
                                  const unsigned char *__restrict__ coloc_skip, int trb, int trd,
                                  int skip_sad, int *__restrict__ dir0_out,
                                  unsigned char *__restrict__ ink_out,
                                  unsigned char *__restrict__ cskip_out) {
  const int mvi = (int)blockIdx.x;
  const int lane = (int)threadIdx.x;
  if (coloc_skip[mvi]) {
    if (lane == 0) {
      dir0_out[mvi] = 0;
      ink_out[mvi] = 0;
      cskip_out[mvi] = 1;
    }
    return;
  }
  __shared__ __align__(16) unsigned char shY[256];
  const int mb_w = w >> 4;
  const int mx = mvi % mb_w, my = mvi / mb_w;
  const int bx = mx * 16, by = my * 16;
  for (int i = lane; i < 256; i += 32)
    shY[i] = cur_y[(by + (i >> 4)) * w + bx + (i & 15)];
  __syncwarp();
  int f0, f1, b0, b1;
  direct_mv_dev(coloc_mv[mvi * 2], coloc_mv[mvi * 2 + 1], trb, trd, 0, 0, f0, f1, b0, b1);
  const int d0 = sad_avg16_warp(shY, fwd_y, bwd_y, w, h, mx, my, f0, f1, b0, b1, lane);
  int ink = 0, sk = 0;
  if (d0 < skip_sad) {
    ink = letter_block_warp(shY, lane);
    if (!ink)
      sk = 1;
  }
  if (lane == 0) {
    dir0_out[mvi] = d0;
    ink_out[mvi] = (unsigned char)ink;
    cskip_out[mvi] = (unsigned char)sk;
  }
}

__global__ void b_cand_kernel(const unsigned char *__restrict__ cur_y,
                              const unsigned char *__restrict__ fwd_y,
                              const unsigned char *__restrict__ bwd_y, int w, int h,
                              const int *__restrict__ coloc_mv,
                              const unsigned char *__restrict__ cskip,
                              const int *__restrict__ dir0_in,
                              const unsigned char *__restrict__ ink_in,
                              const int *__restrict__ mv_fwd, const int *__restrict__ sad_fwd,
                              const int *__restrict__ mv_bwd, const int *__restrict__ sad_bwd,
                              int trb, int trd, int lambda, int *__restrict__ out_cand) {
  const int mvi = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int fdx = mv_fwd[mvi * 2], fdy = mv_fwd[mvi * 2 + 1], sf = sad_fwd[mvi];
  const int bdx = mv_bwd[mvi * 2], bdy = mv_bwd[mvi * 2 + 1], sb = sad_bwd[mvi];
  const int d0 = dir0_in[mvi];
  const int ink = (int)ink_in[mvi];
  int *dst = out_cand + (size_t)mvi * 16;
  if (cskip[mvi]) {
    if (tid == 0) {
      dst[0] = fdx; dst[1] = fdy; dst[2] = sf;
      dst[3] = bdx; dst[4] = bdy; dst[5] = sb;
      dst[6] = d0;  dst[7] = d0;  dst[8] = 0;   dst[9] = 0;
      dst[10] = d0; dst[11] = fdx; dst[12] = fdy; dst[13] = bdx; dst[14] = bdy;
      dst[15] = ink;
    }
    return;
  }
  __shared__ __align__(16) unsigned char shY[256];
  __shared__ unsigned shFixed[64];
  __shared__ int sh_dir, sh_ddx, sh_ddy, sh_moved;
  __shared__ int sh_bi, sh_bfx, sh_bfy, sh_bbx, sh_bby;
  __shared__ int cand_s[8], cand_x[8], cand_y[8];

  const int mb_w = w >> 4;
  const int mx = mvi % mb_w, my = mvi / mb_w;
  const int bx = mx * 16, by = my * 16;
  for (int i = tid; i < 256; i += 128)
    shY[i] = cur_y[(by + (i >> 4)) * w + bx + (i & 15)];
  if (tid == 0) {
    sh_dir = d0 + ((lambda * 2) >> 3);
    sh_ddx = 0;
    sh_ddy = 0;
  }
  __syncthreads();

  const int colx = coloc_mv[mvi * 2], coly = coloc_mv[mvi * 2 + 1];
  for (int step = 0; step < 4; step++) {
    const int nx = sh_ddx + kDia4_dev[warp][0];
    const int ny = sh_ddy + kDia4_dev[warp][1];
    int s = 0x7fffffff;
    if (nx >= -32 && nx <= 31 && ny >= -32 && ny <= 31) {
      int f0, f1, b0, b1;
      direct_mv_dev(colx, coly, trb, trd, nx, ny, f0, f1, b0, b1);
      s = sad_avg16_warp(shY, fwd_y, bwd_y, w, h, mx, my, f0, f1, b0, b1, lane) +
          ((lambda * (mvd_bits_f1_dev(nx) + mvd_bits_f1_dev(ny))) >> 3);
    }
    if (lane == 0) {
      cand_s[warp] = s;
      cand_x[warp] = nx;
      cand_y[warp] = ny;
    }
    __syncthreads();
    if (tid == 0) {
      int moved = 0;
      for (int k = 0; k < 4; k++) {
        if (cand_s[k] < sh_dir) {
          sh_dir = cand_s[k];
          sh_ddx = cand_x[k];
          sh_ddy = cand_y[k];
          moved = 1;
        }
      }
      sh_moved = moved;
    }
    __syncthreads();
    if (!sh_moved)
      break;
  }

  if (warp == 0) {
    const int bi0 = sad_avg16_warp(shY, fwd_y, bwd_y, w, h, mx, my, fdx, fdy, bdx, bdy, lane);
    if (lane == 0) {
      sh_bi = bi0;
      sh_bfx = fdx;
      sh_bfy = fdy;
      sh_bbx = bdx;
      sh_bby = bdy;
    }
  }
  __syncthreads();

  for (int side = 0; side < 2; side++) {
    const int cx = side ? sh_bbx : sh_bfx;
    const int cy = side ? sh_bby : sh_bfy;
    const int fix_dx = side ? sh_bfx : sh_bbx;
    const int fix_dy = side ? sh_bfy : sh_bby;
    const unsigned char *fixed_ref = side ? fwd_y : bwd_y;
    const unsigned char *var_ref = side ? bwd_y : fwd_y;
    const int fx0 = bx + (fix_dx >> 1), fy0 = by + (fix_dy >> 1);
    const int fhx = fix_dx & 1, fhy = fix_dy & 1;
    const bool have_fixed = fx0 >= 0 && fy0 >= 0 && fx0 + 16 + fhx <= w && fy0 + 16 + fhy <= h;
    if (have_fixed && tid < 64) {
      const int y = tid >> 2, x = (tid & 3) * 4;
      shFixed[tid] = bq_samp4(fixed_ref + (fy0 + y) * w + fx0 + x, w, fhx, fhy);
    }
    __syncthreads();

    for (int pass = 0; pass < 2; pass++) {
      const int k8 = pass * 4 + warp;
      const int nx = cx + kNb[k8][0];
      const int ny = cy + kNb[k8][1];
      const int vx0 = bx + (nx >> 1), vy0 = by + (ny >> 1);
      const int vhx = nx & 1, vhy = ny & 1;
      const bool var_in = vx0 >= 0 && vy0 >= 0 && vx0 + 16 + vhx <= w && vy0 + 16 + vhy <= h;
      int s = 0;
      if (have_fixed && var_in) {
#pragma unroll
        for (int wp = 0; wp < 2; wp++) {
          const int word = lane + wp * 32;
          const int y = word >> 2, x = (word & 3) * 4;
          const unsigned vw = bq_samp4(var_ref + (vy0 + y) * w + vx0 + x, w, vhx, vhy);
          s += __vsadu4(load4(shY + word * 4), uavg2(shFixed[word], vw));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
          s += __shfl_xor_sync(0xffffffffu, s, o);
      } else {
        s = side ? sad_avg16_warp(shY, fwd_y, bwd_y, w, h, mx, my, sh_bfx, sh_bfy, nx, ny, lane)
                 : sad_avg16_warp(shY, fwd_y, bwd_y, w, h, mx, my, nx, ny, sh_bbx, sh_bby, lane);
      }
      if (lane == 0) {
        cand_s[k8] = s;
        cand_x[k8] = nx;
        cand_y[k8] = ny;
      }
    }
    __syncthreads();
    if (tid == 0) {
      int bx_ = cx, by_ = cy;
      for (int k8 = 0; k8 < 8; k8++) {
        if (cand_s[k8] < sh_bi) {
          sh_bi = cand_s[k8];
          bx_ = cand_x[k8];
          by_ = cand_y[k8];
        }
      }
      if (side) {
        sh_bbx = bx_;
        sh_bby = by_;
      } else {
        sh_bfx = bx_;
        sh_bfy = by_;
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    dst[0] = fdx;    dst[1] = fdy;    dst[2] = sf;
    dst[3] = bdx;    dst[4] = bdy;    dst[5] = sb;
    dst[6] = d0;     dst[7] = sh_dir; dst[8] = sh_ddx; dst[9] = sh_ddy;
    dst[10] = sh_bi; dst[11] = sh_bfx; dst[12] = sh_bfy; dst[13] = sh_bbx; dst[14] = sh_bby;
    dst[15] = ink;
  }
}

void launch_b_eval_cands(const unsigned char *cur_y, const unsigned char *cur_u,
                         const unsigned char *cur_v, const unsigned char *fwd_y,
                         const unsigned char *fwd_u, const unsigned char *fwd_v,
                         const unsigned char *bwd_y, const unsigned char *bwd_u,
                         const unsigned char *bwd_v, const int *mv_fwd_in, const int *sad_fwd_in,
                         const int *mv_bwd_in, const int *sad_bwd_in, int *mv_tmp, int *sad_tmp,
                         const int *coloc_mv, const unsigned char *coloc_skip, int *dir0_tmp,
                         unsigned char *ink_tmp, unsigned char *cskip_tmp, int *out_cand,
                         int nmb, int w, int h, int trb, int trd, int skip_sad, int lambda,
                         cudaStream_t stream) {
  if (nmb <= 0)
    return;
  b_pre_skip_kernel<<<nmb, 32, 0, stream>>>(cur_y, fwd_y, bwd_y, w, h, coloc_mv, coloc_skip, trb,
                                            trd, skip_sad, dir0_tmp, ink_tmp, cskip_tmp);
  launch_chroma_refine(cur_y, fwd_y, cur_u, fwd_u, cur_v, fwd_v, w, h, w, mv_fwd_in, sad_fwd_in,
                       mv_tmp, sad_tmp, lambda, stream, cskip_tmp);
  launch_chroma_refine(cur_y, bwd_y, cur_u, bwd_u, cur_v, bwd_v, w, h, w, mv_bwd_in, sad_bwd_in,
                       mv_tmp + nmb * 2, sad_tmp + nmb, lambda, stream, cskip_tmp);
  b_cand_kernel<<<nmb, 128, 0, stream>>>(cur_y, fwd_y, bwd_y, w, h, coloc_mv, cskip_tmp, dir0_tmp,
                                         ink_tmp, mv_tmp, sad_tmp, mv_tmp + nmb * 2, sad_tmp + nmb,
                                         trb, trd, lambda, out_cand);
  CHECK_CUDA(cudaGetLastError());
}

/* MVD predictors reset at every row. Stage one tile with the entire warp to
 * avoid a chain of global reads in the serial, predictor-dependent step. */
__global__ void b_select_kernel(const int *__restrict__ cand, const int *__restrict__ coloc_mv,
                                const unsigned char *__restrict__ coloc_skip,
                                GpuBackend::BChoice *__restrict__ out, int cols, int trb, int trd,
                                int skip_sad, int lambda) {
  const int row_start = (int)blockIdx.x * cols;
  const int lane = (int)threadIdx.x;
  __shared__ int data[32][16];
  __shared__ int2 col[32];
  __shared__ int skip[32];
  __shared__ GpuBackend::BChoice chosen[32];
  int fx = 0, fy = 0, bx = 0, by = 0;
  for (int base = 0; base < cols; base += 32) {
    const int n = min(32, cols - base);
    const int start = row_start + base;
    for (int j = lane; j < n * 16; j += 32)
      data[j >> 4][j & 15] = cand[start * 16 + j];
    if (lane < n) {
      col[lane] = make_int2(coloc_mv[(start + lane) * 2], coloc_mv[(start + lane) * 2 + 1]);
      skip[lane] = coloc_skip[start + lane];
    }
    __syncwarp();
    if (!lane) {
      for (int j = 0; j < n; ++j) {
        GpuBackend::BChoice v = {};
        if (!skip[j]) {
          const int *c = data[j];
          const int f = c[2] + ((lambda * (6 + mvd_bits_dev(c[0] - fx) + mvd_bits_dev(c[1] - fy))) >> 3);
          const int b = c[5] + ((lambda * (5 + mvd_bits_dev(c[3] - bx) + mvd_bits_dev(c[4] - by))) >> 3);
          const int bi = c[10] + ((lambda * (4 + mvd_bits_dev(c[11] - fx) + mvd_bits_dev(c[12] - fy)
                                              + mvd_bits_dev(c[13] - bx) + mvd_bits_dev(c[14] - by))) >> 3);
          /* Keep the CPU's strict tie order: direct, forward, backward, bi. */
          v.mode = B_DIRECT;
          v.cost = c[7] + ((lambda * 3) >> 3);
          if (f < v.cost) { v.mode = B_FWD; v.cost = f; }
          if (b < v.cost) { v.mode = B_BWD; v.cost = b; }
          if (bi < v.cost) { v.mode = B_BI; v.cost = bi; }
          if (c[6] < skip_sad && !c[15])
            v.mode = B_SKIP;
          if (v.mode == B_DIRECT) {
            v.ddx = c[8]; v.ddy = c[9];
          } else if (v.mode == B_FWD) {
            v.dx = fx = c[0]; v.dy = fy = c[1];
          } else if (v.mode == B_BWD) {
            v.dx = bx = c[3]; v.dy = by = c[4];
          } else if (v.mode == B_BI) {
            v.dx = fx = c[11]; v.dy = fy = c[12];
            v.dx2 = bx = c[13]; v.dy2 = by = c[14];
          }
        }
        chosen[j] = v;
      }
    }
    __syncwarp();
    if (lane < n) {
      GpuBackend::BChoice v = chosen[lane];
      if (v.mode == B_DIRECT)
        direct_mv_dev(col[lane].x, col[lane].y, trb, trd, v.ddx, v.ddy, v.dx, v.dy, v.dx2, v.dy2);
      out[start + lane] = v;
    }
    __syncwarp();
  }
}

bool launch_b_select(const int *cand, const int *coloc_mv, const unsigned char *coloc_skip,
                     int *choices, int w, int h, int trb, int trd, int skip_sad, int lambda,
                     cudaStream_t stream) {
  b_select_kernel<<<h >> 4, 32, 0, stream>>>(cand, coloc_mv, coloc_skip,
      reinterpret_cast<GpuBackend::BChoice *>(choices), w >> 4, trb, trd, skip_sad, lambda);
  return cudaGetLastError() == cudaSuccess;
}

__device__ void bq_fill_plane(unsigned char *py, unsigned char *pu, unsigned char *pv,
                              const unsigned char *ry, const unsigned char *ru,
                              const unsigned char *rv, int w, int h, int mx, int my, int dx, int dy,
                              int idx80) {
  const int cw = w >> 1, ch = h >> 1;
  const int hx = dx & 1, hy = dy & 1;
  const int x0 = mx * 16 + (dx >> 1);
  const int y0 = my * 16 + (dy >> 1);
  const int uvdxy = (((dy & 1) << 1) | (dx & 1)) | (dy & 2) | ((dx & 2) >> 1);
  const int uhx = uvdxy & 1, uhy = (uvdxy >> 1) & 1;
  const int uvx = x0 >> 1, uvy = y0 >> 1;
  if (idx80 < 64) {
    const int y = idx80 >> 2;
    const int x = (idx80 & 3) * 4;
    const bool y_in = x0 >= 0 && y0 >= 0 && x0 + 16 + hx <= w && y0 + 16 + hy <= h;
    if (y_in) {
      const unsigned v = bq_samp4(ry + (y0 + y) * w + x0 + x, w, hx, hy);
      bq_store4(py + y * 16 + x, v);
    } else {
      for (int k = 0; k < 4; k++)
        py[y * 16 + x + k] = (unsigned char)hp_sample(ry, w, w, h, x0 + x + k, y0 + y, hx, hy);
    }
  } else if (idx80 < 80) {
    const int word = idx80 - 64;
    const int y = word >> 1;
    const int x = (word & 1) * 4;
    const int i = y * 8 + x;
    const bool c_in = uvx >= 0 && uvy >= 0 && uvx + 8 + uhx <= cw && uvy + 8 + uhy <= ch;
    if (c_in) {
      bq_store4(pu + i, bq_samp4(ru + (uvy + y) * cw + uvx + x, cw, uhx, uhy));
      bq_store4(pv + i, bq_samp4(rv + (uvy + y) * cw + uvx + x, cw, uhx, uhy));
    } else {
      for (int k = 0; k < 4; k++) {
        pu[i + k] = (unsigned char)hp_sample(ru, cw, cw, ch, uvx + x + k, uvy + y, uhx, uhy);
        pv[i + k] = (unsigned char)hp_sample(rv, cw, cw, ch, uvx + x + k, uvy + y, uhx, uhy);
      }
    }
  }
}

__global__ void b_quantize_kernel(const unsigned char *__restrict__ cur_y,
                                  const unsigned char *__restrict__ cur_u,
                                  const unsigned char *__restrict__ cur_v,
                                  const unsigned char *__restrict__ fwd_y,
                                  const unsigned char *__restrict__ fwd_u,
                                  const unsigned char *__restrict__ fwd_v,
                                  const unsigned char *__restrict__ bwd_y,
                                  const unsigned char *__restrict__ bwd_u,
                                  const unsigned char *__restrict__ bwd_v,
                                  const int *__restrict__ cmd, short *__restrict__ levels,
                                  int *__restrict__ cbp_out, int q, int w, int h, bool gpu_choice,
                                  bool motion_quality) {
  const int mvi = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const int *mb = cmd + mvi * (gpu_choice ? sizeof(GpuBackend::BChoice) / sizeof(int) : 6);
  const int mode = mb[0];
  const int k = gpu_choice ? mvi : mb[1];
  if (mode == B_SKIP || k < 0)
    return;
  __shared__ unsigned char py[256], ay[256], pu[64], au[64], pv[64], av[64];
  __shared__ float sh_fa[6][64], sh_fb[6][64];
  __shared__ int sh_cbp_bits[6];
  __shared__ Seam seams[3];

  const int mb_w = w >> 4;
  const int mx = mvi % mb_w;
  const int my = mvi / mb_w;
  const int dx = mb[2];
  const int dy = mb[3];
  const int dx2 = mb[4];
  const int dy2 = mb[5];
  const bool bi = mode == B_DIRECT || mode == B_BI;
  if (tid < 80) {
    if (mode == B_BWD)
      bq_fill_plane(py, pu, pv, bwd_y, bwd_u, bwd_v, w, h, mx, my, dx, dy, tid);
    else
      bq_fill_plane(py, pu, pv, fwd_y, fwd_u, fwd_v, w, h, mx, my, dx, dy, tid);
  } else if (bi && tid < 160) {
    bq_fill_plane(ay, au, av, bwd_y, bwd_u, bwd_v, w, h, mx, my, dx2, dy2, tid - 80);
  }
  __syncthreads();
  if (bi) {
    if (tid < 64)
      bq_store4(py + tid * 4, uavg2(load4(py + tid * 4), load4(ay + tid * 4)));
    else if (tid < 80) {
      const int c = (tid - 64) * 4;
      bq_store4(pu + c, uavg2(load4(pu + c), load4(au + c)));
      bq_store4(pv + c, uavg2(load4(pv + c), load4(av + c)));
    }
    __syncthreads();
  }

  const int blk = tid >> 5;
  const int lane = tid & 31;
  float *fa = sh_fa[blk];
  float *fb = sh_fb[blk];
  const int cw = w >> 1;

  if (blk < 4) {
    const int ox = (blk & 1) * 8, oy = (blk >> 1) * 8;
#pragma unroll
    for (int pass = 0; pass < 2; pass++) {
      const int i = lane + pass * 32;
      const int ly = oy + (i >> 3);
      const int lx = ox + (i & 7);
      fa[i] = (float)cur_y[(my * 16 + ly) * w + mx * 16 + lx] - (float)py[ly * 16 + lx];
    }
  } else {
    const unsigned char *cplane = blk == 4 ? cur_u : cur_v;
    const unsigned char *pplane = blk == 4 ? pu : pv;
#pragma unroll
    for (int pass = 0; pass < 2; pass++) {
      const int i = lane + pass * 32;
      const int ly = i >> 3, lx = i & 7;
      fa[i] = (float)cplane[(my * 8 + ly) * cw + mx * 8 + lx] - (float)pplane[i];
    }
  }
  __syncwarp();
#pragma unroll
  for (int pass = 0; pass < 2; pass++) {
    const int row = pass * 4 + (lane >> 3);
    const int col = lane & 7;
    float acc = 0.f;
#pragma unroll
    for (int n = 0; n < 8; n++)
      acc += kC[col][n] * fa[row * 8 + n];
    fb[row * 8 + col] = acc;
  }
  __syncwarp();
#pragma unroll
  for (int pass = 0; pass < 2; pass++) {
    const int x = pass * 4 + (lane >> 3);
    const int row = lane & 7;
    float acc = 0.f;
#pragma unroll
    for (int n = 0; n < 8; n++)
      acc += kC[row][n] * fb[n * 8 + x];
    fa[row * 8 + x] = acc;
  }
  __syncwarp();

  int cls = -1;
  if (motion_quality && blk < 4) {
    const int ofs = (my * 16 + (blk >> 1) * 8) * w + mx * 16 + (blk & 1) * 8;
    cls = luma_class<32>(cur_y + ofs, w, lane);
  }
  int first, second;
  quant_pair(fa, fb, lane, q, motion_quality, cls, first, second);
  if (motion_quality) {
    // B uses one warp per 8x8 block. Snapshot the initial errors, then
    // read only the snapshot in all warps to avoid a scheduling dependency.
    if (blk < 3) {
      __syncwarp();
      const int add = (q - 1) | 1;
      fb[lane] = fa[lane] - (2 * q * first + (first > 0 ? add : (first < 0 ? -add : 0)));
      __syncwarp();
      project_seam(seams[blk], fb, lane);
    }
    __syncthreads();
    if (blk > 0 && blk < 4)
      quant_pair(fa, fb, lane, q, true, cls, first, second, seams, blk);
  }
  const short l0 = (short)max(-2048, min(first, 2047));
  const short l1 = (short)max(-2048, min(second, 2047));
  const int bit = __any_sync(0xffffffffu, ((int)l0 | (int)l1) != 0) ? (1 << (5 - blk)) : 0;
  if (bit) {
    short *out = levels + (size_t)k * 384 + blk * 64;
    out[lane] = l0;
    out[lane + 32] = l1;
  }
  if (lane == 0)
    sh_cbp_bits[blk] = bit;
  __syncthreads();
  if (tid == 0)
    cbp_out[k] = sh_cbp_bits[0] | sh_cbp_bits[1] | sh_cbp_bits[2] | sh_cbp_bits[3] |
                 sh_cbp_bits[4] | sh_cbp_bits[5];
}

bool launch_b_quantize(const unsigned char *cur_y, const unsigned char *cur_u,
                       const unsigned char *cur_v, const unsigned char *fwd_y,
                       const unsigned char *fwd_u, const unsigned char *fwd_v,
                       const unsigned char *bwd_y, const unsigned char *bwd_u,
                       const unsigned char *bwd_v, const int *cmd, short *levels, int *cbp_out,
                       int nmb, int q, int w, int h, cudaStream_t stream, bool gpu_choice,
                       bool motion_quality) {
  if (nmb <= 0 || q <= 0)
    return false;
  b_quantize_kernel<<<nmb, 192, 0, stream>>>(cur_y, cur_u, cur_v, fwd_y, fwd_u, fwd_v, bwd_y, bwd_u,
                                            bwd_v, cmd, levels, cbp_out, q, w, h, gpu_choice,
                                            motion_quality);
  return cudaGetLastError() == cudaSuccess;
}

template <typename SampleFn>
__device__ unsigned char tri_sample_1c(int sw, int sh, int dw, int dh, int x, int yy,
                                       float val_scale, SampleFn at) {
  if (sw == dw && sh == dh) {
    int iv = (int)((float)at(yy, x) * val_scale + 0.5f);
    if (iv < 0) iv = 0;
    if (iv > 255) iv = 255;
    return (unsigned char)iv;
  }
  const float rx = fmaxf(1.0f, (float)sw / (float)dw);
  const float ry = fmaxf(1.0f, (float)sh / (float)dh);
  const float inv_rx = 1.0f / rx;
  const float inv_ry = 1.0f / ry;
  const float cx = ((x + 0.5f) * (float)sw) / (float)dw - 0.5f;
  const float cy = ((yy + 0.5f) * (float)sh) / (float)dh - 0.5f;
  int ix0 = (int)floorf(cx - rx) + 1;
  int ix1 = (int)ceilf(cx + rx) - 1;
  int iy0 = (int)floorf(cy - ry) + 1;
  int iy1 = (int)ceilf(cy + ry) - 1;
  if (ix0 < 0) ix0 = 0;
  if (ix1 >= sw) ix1 = sw - 1;
  if (ix1 < ix0) ix1 = ix0;
  if (ix1 - ix0 > 15) ix1 = ix0 + 15;
  if (iy0 < 0) iy0 = 0;
  if (iy1 >= sh) iy1 = sh - 1;
  if (iy1 < iy0) iy1 = iy0;

  float wx[16];
  float wxs = 0.0f;
  const int nx = ix1 - ix0 + 1;
  for (int i = 0; i < nx; i++) {
    float w = 1.0f - fabsf((float)(ix0 + i) - cx) * inv_rx;
    if (w < 0.0f) w = 0.0f;
    wx[i] = w;
    wxs += w;
  }
  if (wxs <= 0.0f) {
    wx[0] = 1.0f;
    wxs = 1.0f;
  }

  float acc = 0.0f, wys = 0.0f;
  for (int iy = iy0; iy <= iy1; iy++) {
    float wy = 1.0f - fabsf((float)iy - cy) * inv_ry;
    if (wy <= 0.0f) continue;
    float row = 0.0f;
    for (int i = 0; i < nx; i++)
      row += wx[i] * (float)at(iy, ix0 + i);
    acc += wy * row;
    wys += wy;
  }
  const float denom = wxs * (wys > 0.0f ? wys : 1.0f);
  int iv = (int)(acc * (val_scale / denom) + 0.5f);
  if (iv < 0) iv = 0;
  if (iv > 255) iv = 255;
  return (unsigned char)iv;
}

template <typename PairFn>
__device__ void tri_sample_uv(int sw, int sh, int dw, int dh, int x, int yy, float val_scale,
                              PairFn at, unsigned char &ou, unsigned char &ov) {
  if (sw == dw && sh == dh) {
    int u0, v0;
    at(yy, x, u0, v0);
    int iu = (int)((float)u0 * val_scale + 0.5f);
    int iv = (int)((float)v0 * val_scale + 0.5f);
    ou = (unsigned char)(iu < 0 ? 0 : (iu > 255 ? 255 : iu));
    ov = (unsigned char)(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
    return;
  }
  const float rx = fmaxf(1.0f, (float)sw / (float)dw);
  const float ry = fmaxf(1.0f, (float)sh / (float)dh);
  const float inv_rx = 1.0f / rx;
  const float inv_ry = 1.0f / ry;
  const float cx = ((x + 0.5f) * (float)sw) / (float)dw - 0.5f;
  const float cy = ((yy + 0.5f) * (float)sh) / (float)dh - 0.5f;
  int ix0 = (int)floorf(cx - rx) + 1;
  int ix1 = (int)ceilf(cx + rx) - 1;
  int iy0 = (int)floorf(cy - ry) + 1;
  int iy1 = (int)ceilf(cy + ry) - 1;
  if (ix0 < 0) ix0 = 0;
  if (ix1 >= sw) ix1 = sw - 1;
  if (ix1 < ix0) ix1 = ix0;
  if (ix1 - ix0 > 15) ix1 = ix0 + 15;
  if (iy0 < 0) iy0 = 0;
  if (iy1 >= sh) iy1 = sh - 1;
  if (iy1 < iy0) iy1 = iy0;

  float wx[16];
  float wxs = 0.0f;
  const int nx = ix1 - ix0 + 1;
  for (int i = 0; i < nx; i++) {
    float w = 1.0f - fabsf((float)(ix0 + i) - cx) * inv_rx;
    if (w < 0.0f) w = 0.0f;
    wx[i] = w;
    wxs += w;
  }
  if (wxs <= 0.0f) {
    wx[0] = 1.0f;
    wxs = 1.0f;
  }

  float accu = 0.0f, accv = 0.0f, wys = 0.0f;
  for (int iy = iy0; iy <= iy1; iy++) {
    float wy = 1.0f - fabsf((float)iy - cy) * inv_ry;
    if (wy <= 0.0f) continue;
    float ru = 0.0f, rv = 0.0f;
    for (int i = 0; i < nx; i++) {
      int u0, v0;
      at(iy, ix0 + i, u0, v0);
      ru += wx[i] * (float)u0;
      rv += wx[i] * (float)v0;
    }
    accu += wy * ru;
    accv += wy * rv;
    wys += wy;
  }
  const float s = val_scale / (wxs * (wys > 0.0f ? wys : 1.0f));
  int iu = (int)(accu * s + 0.5f);
  int iv = (int)(accv * s + 0.5f);
  ou = (unsigned char)(iu < 0 ? 0 : (iu > 255 ? 255 : iu));
  ov = (unsigned char)(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
}

__global__ void nv12_down_kernel(const unsigned char *__restrict__ y, int ypitch,
                                 const unsigned char *__restrict__ uv, int uvpitch, int sw, int sh,
                                 unsigned char *__restrict__ dsty, unsigned char *__restrict__ dstu,
                                 unsigned char *__restrict__ dstv, int dw, int dh, bool p010) {
  const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  const int yy = (int)(blockIdx.y * blockDim.y + threadIdx.y);
  if (dsty && x < dw && yy < dh) {
    if (p010) {
      dsty[yy * dw + x] = tri_sample_1c(sw, sh, dw, dh, x, yy, 1.0f / 256.0f,
                                        [&](int r, int c) {
                                          return (int)__ldg((const unsigned short *)(y + (size_t)r * ypitch + c * 2));
                                        });
    } else {
      dsty[yy * dw + x] = tri_sample_1c(sw, sh, dw, dh, x, yy, 1.0f, [&](int r, int c) {
        return (int)__ldg(y + (size_t)r * ypitch + c);
      });
    }
  }
  const int cw = dw >> 1, ch = dh >> 1;
  const int scw = sw >> 1, sch = sh >> 1;
  if (x < cw && yy < ch) {
    unsigned char u, v;
    if (p010) {
      tri_sample_uv(scw, sch, cw, ch, x, yy, 1.0f / 256.0f,
                    [&](int r, int c, int &u0, int &v0) {
                      const uint32_t pk = __ldg((const uint32_t *)(uv + (size_t)r * uvpitch + c * 4));
                      u0 = (int)(pk & 0xFFFFu);
                      v0 = (int)(pk >> 16);
                    },
                    u, v);
    } else {
      tri_sample_uv(scw, sch, cw, ch, x, yy, 1.0f,
                    [&](int r, int c, int &u0, int &v0) {
                      const unsigned short pk =
                          __ldg((const unsigned short *)(uv + (size_t)r * uvpitch + c * 2));
                      u0 = (int)(pk & 0xFFu);
                      v0 = (int)(pk >> 8);
                    },
                    u, v);
    }
    dstu[yy * cw + x] = u;
    dstv[yy * cw + x] = v;
  }
}

__global__ void i420_down_kernel(const unsigned char *__restrict__ y, int ypitch,
                                 const unsigned char *__restrict__ u, int upitch,
                                 const unsigned char *__restrict__ v, int vpitch, int sw, int sh,
                                 unsigned char *__restrict__ dsty, unsigned char *__restrict__ dstu,
                                 unsigned char *__restrict__ dstv, int dw, int dh, bool p10) {
  const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  const int yy = (int)(blockIdx.y * blockDim.y + threadIdx.y);
  if (dsty && x < dw && yy < dh) {
    if (p10) {
      dsty[yy * dw + x] = tri_sample_1c(sw, sh, dw, dh, x, yy, 0.25f, [&](int r, int c) {
        return (int)__ldg((const unsigned short *)(y + (size_t)r * ypitch + c * 2));
      });
    } else {
      dsty[yy * dw + x] = tri_sample_1c(sw, sh, dw, dh, x, yy, 1.0f, [&](int r, int c) {
        return (int)__ldg(y + (size_t)r * ypitch + c);
      });
    }
  }
  const int cw = dw >> 1, ch = dh >> 1;
  const int scw = sw >> 1, sch = sh >> 1;
  if (x < cw && yy < ch) {
    if (p10) {
      dstu[yy * cw + x] = tri_sample_1c(scw, sch, cw, ch, x, yy, 0.25f, [&](int r, int c) {
        return (int)__ldg((const unsigned short *)(u + (size_t)r * upitch + c * 2));
      });
      dstv[yy * cw + x] = tri_sample_1c(scw, sch, cw, ch, x, yy, 0.25f, [&](int r, int c) {
        return (int)__ldg((const unsigned short *)(v + (size_t)r * vpitch + c * 2));
      });
    } else {
      dstu[yy * cw + x] = tri_sample_1c(scw, sch, cw, ch, x, yy, 1.0f, [&](int r, int c) {
        return (int)__ldg(u + (size_t)r * upitch + c);
      });
      dstv[yy * cw + x] = tri_sample_1c(scw, sch, cw, ch, x, yy, 1.0f, [&](int r, int c) {
        return (int)__ldg(v + (size_t)r * vpitch + c);
      });
    }
  }
}

// Separable Lanczos3 on luma. For each destination position store the
// first source index followed by its normalized weights. The table is
// tap-major so adjacent threads fetch adjacent weights in the X pass.
__global__ void lanczos_table(float *table, int src, int dst, int taps) {
  const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= dst)
    return;
  const float scale = (float)src / dst;
  const float radius = fmaxf(1.f, scale);
  const float center = (i + .5f) * scale - .5f;
  const int first = (int)floorf(center - 3.f * radius) + 1;
  table[i] = (float)first;
  float sum = 0.f;
  for (int k = 0; k < taps; ++k) {
    const float d = fabsf((first + k - center) / radius);
    const float t = d * 3.14159265f;
    const float weight = d >= 3.f ? 0.f : (d < 1.e-5f ? 1.f :
                         3.f * sinpif(d) * sinpif(d / 3.f) / (t * t));
    table[(k + 1) * dst + i] = weight;
    sum += weight;
  }
  for (int k = 0; k < taps; ++k)
    table[(k + 1) * dst + i] /= sum;
}

template <typename Sample>
__global__ void lanczos_vertical(const unsigned char *__restrict__ src, int pitch,
                                 float *__restrict__ tmp, int sw, int sh, int dh,
                                 const float *__restrict__ weights, int taps, float norm) {
  const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= sw || y >= dh)
    return;
  const int first = (int)weights[y];
  float acc = 0.f;
#pragma unroll 4
  for (int k = 0; k < taps; ++k) {
    const int row = max(0, min(sh - 1, first + k));
    const Sample *p = (const Sample *)(src + (size_t)row * pitch);
    acc += (float)p[x] * weights[(k + 1) * dh + y];
  }
  tmp[y * sw + x] = acc * norm;
}

__global__ void lanczos_horizontal(const float *__restrict__ tmp, float *__restrict__ dst,
                                   int sw, int dw, int dh, const float *__restrict__ weights, int taps) {
  const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= dw || y >= dh)
    return;
  const int first = (int)weights[x];
  const float *p = tmp + y * sw;
  float acc = 0.f;
#pragma unroll 4
  for (int k = 0; k < taps; ++k)
    acc += p[max(0, min(sw - 1, first + k))] * weights[(k + 1) * dw + x];
  dst[y * dw + x] = acc;
}

__global__ void detail_y_kernel(const float *__restrict__ src, unsigned char *__restrict__ dst,
                                 int w, int h, bool sharp, const float *prev) {
  const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= w || y >= h)
    return;
  const float c = src[y * w + x];
  float corrected = c;
  if (sharp) {
    // 5x5 binomial blur at the destination scale. Preserve fractional
    // precision until the final byte conversion. Suppress boost on fine
    // grain and taper it above 21 levels to limit halos at hard edges.
    float sum = 0.f;
#pragma unroll
    for (int j = -2; j <= 2; ++j) {
      const float *p = src + max(0, min(h - 1, y + j)) * w;
      const float inner = p[max(0, x - 1)] + p[min(w - 1, x + 1)];
      const float outer = p[max(0, x - 2)] + p[min(w - 1, x + 2)];
      sum += (outer + 4 * inner + 6 * p[x]) * (j == 0 ? 6 : (abs(j) == 1 ? 4 : 1));
    }
    const float diff = (c - sum * (1.f / 256.f)) * .45f;
    const float mag = fabsf(diff);
    const float boost = fminf(mag, 21.f) + fmaxf(0.f, mag - 21.f) * .25f;
    float gain = 1.02f;
    if (prev) {
      // Only modulate detail gain. Never blend pixels from the previous frame.
      // A five-sample cross keeps isolated fluctuations from driving the gain.
      const int i = y * w + x;
      const int l = x ? i - 1 : i, r = x + 1 < w ? i + 1 : i;
      const int u = y ? i - w : i, d = y + 1 < h ? i + w : i;
      const float delta = (fabsf(c - prev[i]) + fabsf(src[l] - prev[l]) +
                           fabsf(src[r] - prev[r]) + fabsf(src[u] - prev[u]) +
                           fabsf(src[d] - prev[d])) * .2f;
      gain -= .43f * __saturatef((delta - 8.f) / 19.f);
    }
    corrected += copysignf(boost * gain * __saturatef(mag * .8f), diff);
  }
  const int o = __float2int_rn(corrected);
  dst[y * w + x] = (unsigned char)max(0, min(255, o));
}

__global__ void unsharp_y_kernel(const unsigned char *src, unsigned char *dst, int w, int h) {
  const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= w || y >= h)
    return;
  const int k[3][3] = {{1, 2, 1}, {2, 4, 2}, {1, 2, 1}};
  int acc = 0;
  for (int dy = -1; dy <= 1; dy++) {
    int yy = y + dy;
    if (yy < 0) yy = 0;
    if (yy >= h) yy = h - 1;
    for (int dx = -1; dx <= 1; dx++) {
      int xx = x + dx;
      if (xx < 0) xx = 0;
      if (xx >= w) xx = w - 1;
      acc += k[dy + 1][dx + 1] * (int)src[yy * w + xx];
    }
  }
  const int c = (int)src[y * w + x];
  const int blur = (acc + 8) >> 4;
  int o = c + (int)(0.18f * (float)(c - blur) + (c >= blur ? 0.5f : -0.5f));
  if (o < 0) o = 0;
  if (o > 255) o = 255;
  dst[y * w + x] = (unsigned char)o;
}

}  // namespace cuda

// Each decoder uses one stream for all its slots. The temporary planes
// can be reused as soon as the next scale starts on that same stream.
struct LumaScale {
  float *prev = nullptr;
  float *data = nullptr;
  int sw = 0, sh = 0, dw = 0, dh = 0;
};

LumaScale g_nv12_luma, g_i420_luma;

static bool scale_luma(LumaScale &s, cudaStream_t stream, const unsigned char *src, int pitch,
                       int sw, int sh, int dw, int dh, bool high, float norm, bool sharp, bool compare,
                       unsigned char *dst) {
  const int tx = sw > dw ? (6 * sw + dw - 1) / dw : 6;
  const int ty = sh > dh ? (6 * sh + dh - 1) / dh : 6;
  const size_t nx = (size_t)(tx + 1) * dw;
  const size_t ny = (size_t)(ty + 1) * dh;
  if (!s.data || s.sw != sw || s.sh != sh || s.dw != dw || s.dh != dh) {
    cudaFree(s.data);
    s = {};
    const size_t count = nx + ny + (size_t)(sw + 2 * dw) * dh;
    if (cudaMalloc(&s.data, count * sizeof(float)) != cudaSuccess)
      return false;
    cuda::lanczos_table<<<(dw + 127) / 128, 128, 0, stream>>>(s.data, sw, dw, tx);
    cuda::lanczos_table<<<(dh + 127) / 128, 128, 0, stream>>>(s.data + nx, sh, dh, ty);
    if (cudaGetLastError() != cudaSuccess)
      return false;
    s.sw = sw;
    s.sh = sh;
    s.dw = dw;
    s.dh = dh;
  }
  float *tmp = s.data + nx + ny;
  // Both buffers belong to a single ordered scaler stream.
  float *scaled = tmp + (size_t)sw * dh;
  if (scaled == s.prev)
    scaled += (size_t)dw * dh;
  dim3 block(32, 8);
  dim3 vertical((sw + 31) / 32, (dh + 7) / 8);
  dim3 grid((dw + 31) / 32, (dh + 7) / 8);
  if (high)
    cuda::lanczos_vertical<unsigned short><<<vertical, block, 0, stream>>>(
        src, pitch, tmp, sw, sh, dh, s.data + nx, ty, norm);
  else
    cuda::lanczos_vertical<unsigned char><<<vertical, block, 0, stream>>>(
        src, pitch, tmp, sw, sh, dh, s.data + nx, ty, 1.f);
  cuda::lanczos_horizontal<<<grid, block, 0, stream>>>(tmp, scaled, sw, dw, dh, s.data, tx);
  cuda::detail_y_kernel<<<grid, block, 0, stream>>>(scaled, dst, dw, dh, sharp,
                                                     compare ? s.prev : nullptr);
  s.prev = scaled;
  return cudaGetLastError() == cudaSuccess;
}

constexpr int kScaleSlots = 4;

struct Nv12Slot {
  unsigned char *d_i420 = nullptr, *d_sharp = nullptr, *h = nullptr;
  cudaEvent_t src_ev = nullptr;
  cudaEvent_t ev = nullptr;
  int dw = 0, dh = 0;
};

struct I420Slot {
  unsigned char *h_src = nullptr, *d_src = nullptr;
  unsigned char *d_i420 = nullptr, *d_sharp = nullptr, *h = nullptr;
  cudaEvent_t ev = nullptr;
  size_t src_cap = 0;
  int dw = 0, dh = 0;
};

Nv12Slot g_nv12[kScaleSlots];
I420Slot g_i420[kScaleSlots];
cudaStream_t g_nv12_stream = nullptr;
cudaStream_t g_i420_stream = nullptr;

int cuda_bind_primary() {
  if (cudaSetDevice(0) != cudaSuccess)
    return 0;
  return cudaFree(nullptr) == cudaSuccess ? 1 : 0;
}

bool nv12_slot_fit(Nv12Slot &s, int dw, int dh) {
  if (s.dw >= dw && s.dh >= dh && s.d_i420 && s.h)
    return true;
  cudaFree(s.d_i420);
  cudaFree(s.d_sharp);
  cudaFreeHost(s.h);
  s.d_i420 = s.d_sharp = s.h = nullptr;
  s.dw = s.dh = 0;
  const size_t ysz = (size_t)dw * (size_t)dh;
  const size_t fsz = ysz + ysz / 2;
  if (!s.src_ev && cudaEventCreateWithFlags(&s.src_ev, cudaEventDisableTiming) != cudaSuccess)
    return false;
  if (!s.ev && cudaEventCreateWithFlags(&s.ev, cudaEventDisableTiming) != cudaSuccess)
    return false;
  if (cudaMalloc(&s.d_sharp, ysz) != cudaSuccess || cudaMalloc(&s.d_i420, fsz) != cudaSuccess ||
      cudaHostAlloc(&s.h, fsz, cudaHostAllocDefault) != cudaSuccess)
    return false;
  s.dw = dw;
  s.dh = dh;
  return true;
}

bool i420_slot_fit(I420Slot &s, size_t sfsz, int dw, int dh) {
  if (s.src_cap >= sfsz && s.dw >= dw && s.dh >= dh && s.h_src && s.d_src && s.d_i420 && s.h)
    return true;
  cudaFree(s.d_src);
  cudaFree(s.d_i420);
  cudaFree(s.d_sharp);
  cudaFreeHost(s.h_src);
  cudaFreeHost(s.h);
  s.d_src = s.d_i420 = s.d_sharp = s.h_src = s.h = nullptr;
  s.src_cap = 0;
  s.dw = s.dh = 0;
  const size_t dysz = (size_t)dw * (size_t)dh;
  const size_t dfsz = dysz + dysz / 2;
  if (!s.ev && cudaEventCreateWithFlags(&s.ev, cudaEventDisableTiming) != cudaSuccess)
    return false;
  if (cudaHostAlloc(&s.h_src, sfsz, cudaHostAllocWriteCombined) != cudaSuccess ||
      cudaMalloc(&s.d_src, sfsz) != cudaSuccess || cudaMalloc(&s.d_sharp, dysz) != cudaSuccess ||
      cudaMalloc(&s.d_i420, dfsz) != cudaSuccess ||
      cudaHostAlloc(&s.h, dfsz, cudaHostAllocDefault) != cudaSuccess)
    return false;
  s.src_cap = sfsz;
  s.dw = dw;
  s.dh = dh;
  return true;
}

int cuda_nv12_launch(int slot, void *src_stream, const void *y_dev, int y_pitch,
                     const void *uv_dev, int uv_pitch, int sw, int sh, int dw, int dh,
                     bool sharp, bool adaptive, bool compare, bool p010, unsigned char *dst, unsigned char *device) {
  const int min_pitch = p010 ? sw * 2 : sw;
  if (slot < 0 || slot >= kScaleSlots || !y_dev || !uv_dev || sw < 2 || sh < 2 || dw < 2 ||
      dh < 2 || (dw & 1) || (dh & 1) || y_pitch < min_pitch || uv_pitch < min_pitch)
    return 0;
  if (!g_nv12_stream && cudaStreamCreateWithFlags(&g_nv12_stream, cudaStreamNonBlocking) != cudaSuccess)
    return 0;
  Nv12Slot &s = g_nv12[slot];
  if (!nv12_slot_fit(s, dw, dh))
    return 0;
  if (cudaEventRecord(s.src_ev, (cudaStream_t)src_stream) != cudaSuccess ||
      cudaStreamWaitEvent(g_nv12_stream, s.src_ev, 0) != cudaSuccess)
    return 0;
  const size_t ysz = (size_t)dw * (size_t)dh;
  const size_t csz = ysz / 4;
  const size_t fsz = ysz + 2 * csz;
  unsigned char *d_y = device ? device : s.d_i420;
  unsigned char *d_u = d_y + ysz;
  unsigned char *d_v = d_u + csz;
  dim3 block(16, 16);
  dim3 grid((dw + 15) / 16, (dh + 15) / 16);
  const bool detail = adaptive && (sw > dw || sh > dh);
  if (detail && !scale_luma(g_nv12_luma, g_nv12_stream, (const unsigned char *)y_dev, y_pitch, sw, sh,
                             dw, dh, p010, 1.f / 256.f, sharp, compare, d_y)) {
    cudaStreamSynchronize(g_nv12_stream);
    return 0;
  }
  if (detail)
    grid = dim3((dw / 2 + 15) / 16, (dh / 2 + 15) / 16);
  cuda::nv12_down_kernel<<<grid, block, 0, g_nv12_stream>>>(
      (const unsigned char *)y_dev, y_pitch, (const unsigned char *)uv_dev, uv_pitch, sw, sh,
      detail ? nullptr : (sharp ? s.d_sharp : d_y), d_u, d_v, dw, dh, p010);
  if (sharp && !detail)
    cuda::unsharp_y_kernel<<<grid, block, 0, g_nv12_stream>>>(s.d_sharp, d_y, dw, dh);
  if (cudaGetLastError() != cudaSuccess ||
      cudaMemcpyAsync(dst ? dst : s.h, d_y, fsz, cudaMemcpyDeviceToHost, g_nv12_stream) != cudaSuccess ||
      cudaEventRecord(s.ev, g_nv12_stream) != cudaSuccess) {
    cudaStreamSynchronize(g_nv12_stream);
    return 0;
  }
  (void)cudaStreamQuery(g_nv12_stream);
  return 1;
}

int cuda_nv12_wait(int slot) {
  if (slot < 0 || slot >= kScaleSlots || !g_nv12[slot].ev)
    return 0;
  return cudaEventSynchronize(g_nv12[slot].ev) == cudaSuccess ? 1 : 0;
}

const unsigned char *cuda_nv12_data(int slot) {
  if (slot < 0 || slot >= kScaleSlots)
    return nullptr;
  return g_nv12[slot].h;
}

static void copy_rows(unsigned char *dst, int dpitch, const unsigned char *src, int spitch, int w,
                      int h) {
  if (dpitch == w && spitch == w) {
    std::memcpy(dst, src, (size_t)w * (size_t)h);
    return;
  }
  for (int r = 0; r < h; r++)
    std::memcpy(dst + (size_t)r * dpitch, src + (size_t)r * spitch, (size_t)w);
}

int cuda_i420_launch(int slot, const unsigned char *y, int y_pitch, const unsigned char *u,
                     int u_pitch, const unsigned char *v, int v_pitch, int sw, int sh, int dw,
                     int dh, bool sharp, bool adaptive, bool compare, bool p10, unsigned char *dst, unsigned char *device) {
  if (slot < 0 || slot >= kScaleSlots || !y || !u || !v || sw < 2 || sh < 2 || dw < 2 || dh < 2 ||
      (sw & 1) || (sh & 1) || (dw & 1) || (dh & 1))
    return 0;
  if (!g_i420_stream && cudaStreamCreateWithFlags(&g_i420_stream, cudaStreamNonBlocking) != cudaSuccess)
    return 0;
  const int bpp = p10 ? 2 : 1;
  const int scw = sw >> 1, sch = sh >> 1;
  const size_t sysz = (size_t)sw * (size_t)sh * bpp;
  const size_t scsz = (size_t)scw * (size_t)sch * bpp;
  const size_t sfsz = sysz + 2 * scsz;
  I420Slot &s = g_i420[slot];
  if (!i420_slot_fit(s, sfsz, dw, dh))
    return 0;
  copy_rows(s.h_src, sw * bpp, y, y_pitch, sw * bpp, sh);
  copy_rows(s.h_src + sysz, scw * bpp, u, u_pitch, scw * bpp, sch);
  copy_rows(s.h_src + sysz + scsz, scw * bpp, v, v_pitch, scw * bpp, sch);

  const size_t dysz = (size_t)dw * (size_t)dh;
  const size_t dcsz = dysz / 4;
  const size_t dfsz = dysz + 2 * dcsz;
  unsigned char *d_y = device ? device : s.d_i420;
  unsigned char *d_u = d_y + dysz;
  unsigned char *d_v = d_u + dcsz;
  if (cudaMemcpyAsync(s.d_src, s.h_src, sfsz, cudaMemcpyHostToDevice, g_i420_stream) != cudaSuccess)
    return 0;
  dim3 block(16, 16);
  dim3 grid((dw + 15) / 16, (dh + 15) / 16);
  const bool detail = adaptive && (sw > dw || sh > dh);
  if (detail && !scale_luma(g_i420_luma, g_i420_stream, s.d_src, sw * bpp, sw, sh,
                             dw, dh, p10, .25f, sharp, compare, d_y)) {
    cudaStreamSynchronize(g_i420_stream);
    return 0;
  }
  if (detail)
    grid = dim3((dw / 2 + 15) / 16, (dh / 2 + 15) / 16);
  cuda::i420_down_kernel<<<grid, block, 0, g_i420_stream>>>(
      s.d_src, sw * bpp, s.d_src + sysz, scw * bpp, s.d_src + sysz + scsz, scw * bpp, sw, sh,
      detail ? nullptr : (sharp ? s.d_sharp : d_y), d_u, d_v, dw, dh, p10);
  if (sharp && !detail)
    cuda::unsharp_y_kernel<<<grid, block, 0, g_i420_stream>>>(s.d_sharp, d_y, dw, dh);
  if (cudaGetLastError() != cudaSuccess ||
      cudaMemcpyAsync(dst ? dst : s.h, d_y, dfsz, cudaMemcpyDeviceToHost, g_i420_stream) != cudaSuccess ||
      cudaEventRecord(s.ev, g_i420_stream) != cudaSuccess) {
    cudaStreamSynchronize(g_i420_stream);
    return 0;
  }
  (void)cudaStreamQuery(g_i420_stream);
  return 1;
}

int cuda_i420_wait(int slot) {
  if (slot < 0 || slot >= kScaleSlots || !g_i420[slot].ev)
    return 0;
  return cudaEventSynchronize(g_i420[slot].ev) == cudaSuccess ? 1 : 0;
}

const unsigned char *cuda_i420_data(int slot) {
  if (slot < 0 || slot >= kScaleSlots)
    return nullptr;
  return g_i420[slot].h;
}

}  // namespace xvidgpu
