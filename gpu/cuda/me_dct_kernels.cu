#include "me_dct_kernels.cuh"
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

  sh_cur[tid] = cur[(by + (tid >> 4)) * stride + bx + (tid & 15)];
  __syncthreads();

  if (tid == 0)
    sh_sad0 = sad16_shared(sh_cur, ref, stride, bx, by);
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
    for (int r = tid; r < win_h; r += 256) {
      const unsigned char *src = wsrc + r * stride;
      unsigned char *dst = sh_win + r * kWinPitch;
      int c = 0;
      for (; c + 4 <= win_w; c += 4) {
        const unsigned v = load4(src + c);
        dst[c] = (unsigned char)v;
        dst[c + 1] = (unsigned char)(v >> 8);
        dst[c + 2] = (unsigned char)(v >> 16);
        dst[c + 3] = (unsigned char)(v >> 24);
      }
      for (; c < win_w; c++)
        dst[c] = src[c];
      for (; c < kWinPitch; c++)
        dst[c] = 0;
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
      for (int y = 0; y < 8; y++) {
        const unsigned int *q = rw + y * (kWinPitch / 4);
        const unsigned a0 = q[0], a1 = q[1], a2 = q[2], a3 = q[3], a4 = q[4];
        s += __vsadu4(__funnelshift_r(a0, a1, shift), sh_curw[y * 4]);
        s += __vsadu4(__funnelshift_r(a1, a2, shift), sh_curw[y * 4 + 1]);
        s += __vsadu4(__funnelshift_r(a2, a3, shift), sh_curw[y * 4 + 2]);
        s += __vsadu4(__funnelshift_r(a3, a4, shift), sh_curw[y * 4 + 3]);
      }
      /* The other 8 rows cannot make this a winner, including an equal-SAD shorter vector. */
      if (s > best)
        continue;
#pragma unroll
      for (int y = 8; y < 16; y++) {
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
                                     int *__restrict__ sad_out, int lambda) {
  const int mvi = (int)blockIdx.x;
  const int nmb = (w >> 4) * (h >> 4);
  if (mvi >= nmb)
    return;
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
      if (fast && lane < 16)
        row = sad_bytes(shY + lane * 16, ref_y + (y0 + lane) * stride + x0, stride, 16, hx, hy);
      else if (inside && lane < 16)
        row = sad_rows(cur_y + by * stride + bx, stride, ref_y, stride, w, h, x0, y0, hx, hy, 16,
                       lane, 16);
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
                          int *sad_out, int lambda, cudaStream_t stream) {
  const int nmb = (w >> 4) * (h >> 4);
  chroma_refine_kernel<<<nmb, 160, 0, stream>>>(cur_y, ref_y, cur_u, ref_u, cur_v, ref_v, w, h,
                                                stride, mv_in, sad_in, mv_out, sad_out, lambda);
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

/* One block per MB, 32 threads. Prediction in shared memory; every thread takes part in the
 * separable DCT so the transform does not spill through local memory. */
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
                              int *__restrict__ cbp_out) {
  (void)dct;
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
      int pfx = 0, pfy = 0;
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

  const int sad_limit = (mv && sad) ? sad[mvi] + 16 * q : 0x7fffffff;
  for (int k = 0; k < nper; k++) {
    const int mvx = (k < 3) ? sCandX[k] : dx[mvi * nper + k];
    const int mvy = (k < 3) ? sCandY[k] : dy[mvi * nper + k];
    if (mvx == 32767) {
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
      const int lev_base = ((int)mvi * nper + k) * 384 + blk * 64;
      for (int i = tid; i < 64; i += 32) {
      const float c = a[i];
      const float mag = c < 0.f ? -c : c;
      int l = (int)(mag / (float)qmul);
      if (l == 0 && mag >= 1.80f * (float)q)
        l = 1;
        if (c < 0.f)
          l = -l;
        sLev[i] = l;
        levels[lev_base + i] = (short)l;
        const float rec = l == 0 ? 0.f : (float)(l > 0 ? l * qmul + qadd : l * qmul - qadd);
        const float e = c - rec;
        sErr[i] = e * e;
      }
      __syncthreads();
      const int z0 = kZz[tid];
      const int z1 = kZz[tid + 32];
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
      cbp_out[idx] = sCbp;
    }
  }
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
  __shared__ int sh_cbp;
  __shared__ float sc[64], szp[65], sdist[128], sscore[64];
  __shared__ int scand[128], sncand[64], sneg[64], spos[64], sfrom[64], slev[64];
  if (tid == 0)
    sh_cbp = 0;
  __syncthreads();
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
                     int *cbp, cudaStream_t stream) {
  rd_dct_kernel<<<nmb, 32, 0, stream>>>(cur_y, ref_y, cur_u, ref_u, cur_v, ref_v, w, h, stride,
                                        dx, dy, mv, sad, nper, q, dct, levels, dist, bits, cbp);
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
                                        int nper, short *__restrict__ out) {
  const int mvi = (int)blockIdx.x;
  const int k = which[mvi];
  short *dst = out + (size_t)mvi * 384;
  if (k < 0) {
    for (int i = (int)threadIdx.x; i < 384; i += 32)
      dst[i] = 0;
    return;
  }
  const short *src = levels + ((size_t)mvi * nper + k) * 384;
  for (int i = (int)threadIdx.x; i < 384; i += 32)
    dst[i] = src[i];
}

void launch_rd_gather_levels(const short *levels, const int *which, int nmb, int nper, short *out,
                             cudaStream_t stream) {
  rd_gather_levels_kernel<<<nmb, 32, 0, stream>>>(levels, which, nper, out);
  CHECK_CUDA(cudaGetLastError());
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
                             const int *__restrict__ intra_slot, int q, int w, int h) {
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
  } else {
    mc_plane(py, 16, 16, ref_y, w, w, h, x0, y0, dx & 1, dy & 1, tid);
    mc_plane(pu, 8, 8, ref_u, cw, cw, h >> 1, x0 >> 1, y0 >> 1, uvdxy & 1, (uvdxy >> 1) & 1, tid);
    mc_plane(pv, 8, 8, ref_v, cw, cw, h >> 1, x0 >> 1, y0 >> 1, uvdxy & 1, (uvdxy >> 1) & 1, tid);
  }
  __syncthreads();
  const int blocks = (knd == 0) ? 0 : cbp[mvi];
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
                  cudaStream_t stream) {
  recon_kernel<<<nmb, 32, 0, stream>>>(ref_y, ref_u, ref_v, dst_y, dst_u, dst_v, kind, mv, cbp,
                                      inter_coef, intra_coef, intra_slot, q, w, h);
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace cuda
}  // namespace xvidgpu
