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

/* rounding_type=0: (a+b+1)>>1 ; both-odd: (a+b+c+d+2)>>2.
 * 8 of the 256 pixels of a 16x16 candidate (row lane/2, half lane&1), same rounding and edge
 * clamping as sad16_hp. A warp sums one candidate. */
__device__ int sad8_hp_part(const unsigned char cur[256], const unsigned char *__restrict__ ref,
                            int stride, int w, int h, int x0, int y0, int hx, int hy, int lane) {
  const int y = lane >> 1, xs = (lane & 1) * 8;
  const bool inside = x0 >= 0 && y0 >= 0 && x0 + 16 + hx <= w && y0 + 16 + hy <= h;
  int s = 0;
  for (int x = xs; x < xs + 8; x++) {
    int a, b, c, d;
    if (inside) {
      const unsigned char *p = ref + (y0 + y) * stride + (x0 + x);
      a = p[0];
      b = hx ? p[1] : a;
      c = hy ? p[stride] : a;
      d = (hx && hy) ? p[stride + 1] : a;
    } else {
      const int xa = clip_xy(x0 + x, 0, w - 1), ya = clip_xy(y0 + y, 0, h - 1);
      const int xb = clip_xy(x0 + x + 1, 0, w - 1), yb = clip_xy(y0 + y + 1, 0, h - 1);
      a = ref[ya * stride + xa];
      b = ref[ya * stride + xb];
      c = ref[yb * stride + xa];
      d = ref[yb * stride + xb];
    }
    int v;
    if (hx && hy) v = (a + b + c + d + 2) >> 2;
    else if (hx) v = (a + b + 1) >> 1;
    else if (hy) v = (a + c + 1) >> 1;
    else v = a;
    const int cv = cur[y * 16 + x];
    s += cv > v ? cv - v : v - cv;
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
  __shared__ int sh_sad[256];
  __shared__ int sh_dx[256];
  __shared__ int sh_dy[256];
  __shared__ int sh_sad0;

  sh_cur[tid] = cur[(by + (tid >> 4)) * stride + bx + (tid & 15)];
  __syncthreads();

  if (tid == 0)
    sh_sad0 = sad16_shared(sh_cur, ref, stride, bx, by);
  __syncthreads();
  if (sh_sad0 <= skip_sad) {
    if (tid == 0) {
      const int idx = my * mb_w + mx;
      mv_out[idx * 2] = 0;
      mv_out[idx * 2 + 1] = 0;
      if (sad_out)
        sad_out[idx] = sh_sad0;
    }
    return;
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
    /* The whole search window in shared memory; SAD on aligned words, 4 pixels per op. */
    __shared__ __align__(16) unsigned char sh_win[kWinPitch * kWin];
    __shared__ unsigned int sh_curw[64];
    const unsigned char *wsrc = ref + (by + min_dy) * stride + bx + min_dx;
    for (int i = tid; i < win_h * kWinPitch; i += 256) {
      const int r = i / kWinPitch, c = i - r * kWinPitch;
      sh_win[i] = c < win_w ? wsrc[r * stride + c] : 0;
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
      int s = 0;
#pragma unroll
      for (int y = 0; y < 16; y++) {
        const unsigned int *q = rw + y * (kWinPitch / 4);
        const unsigned a0 = q[0], a1 = q[1], a2 = q[2], a3 = q[3], a4 = q[4];
        s += __vsadu4(__funnelshift_r(a0, a1, shift), sh_curw[y * 4]);
        s += __vsadu4(__funnelshift_r(a1, a2, shift), sh_curw[y * 4 + 1]);
        s += __vsadu4(__funnelshift_r(a2, a3, shift), sh_curw[y * 4 + 2]);
        s += __vsadu4(__funnelshift_r(a3, a4, shift), sh_curw[y * 4 + 3]);
      }
      const int dx = min_dx + ox, dy = min_dy + oy;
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

__constant__ int kZigzag[64] = {
    0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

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

__device__ int inter_bits_dev(const int c[64]) {
  int last = -1;
  int lev[64];
  for (int i = 0; i < 64; i++) {
    lev[i] = c[kZigzag[i]];
    if (lev[i])
      last = i;
  }
  if (last < 0)
    return 0;
  int bits = 0, run = 0;
  for (int i = 0; i <= last; i++) {
    if (!lev[i]) {
      run++;
      continue;
    }
    int a = lev[i] < 0 ? -lev[i] : lev[i];
    bits += (a < 6 && run < 12) ? (7 + (a > 1) + run / 4) : 30;
    bits += 1; /* sign */
    run = 0;
  }
  return bits;
}

__global__ void rd_inter_kernel(const unsigned char *__restrict__ cur_y,
                                const unsigned char *__restrict__ ref_y,
                                const unsigned char *__restrict__ cur_u,
                                const unsigned char *__restrict__ ref_u,
                                const unsigned char *__restrict__ cur_v,
                                const unsigned char *__restrict__ ref_v, int w, int h, int stride,
                                int q, const int *__restrict__ dx, const int *__restrict__ dy,
                                int nper, float *__restrict__ dist, int *__restrict__ bits,
                                int *__restrict__ cbp_out) {
  const int mvi = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  const int mb_w = w >> 4, mb_h = h >> 4, nmb = mb_w * mb_h;
  if (mvi >= nmb)
    return;
  const int mx = mvi % mb_w, my = mvi / mb_w;
  const int cw = w / 2, ch = h / 2, cstride = cw;
  const int qmul = 2 * q, qadd = (q - 1) | 1;
  const float inv = 1.f / (float)qmul;
  for (int k = 0; k < nper; k++) {
    const int idx = mvi * nper + k;
    const int mvx = dx[idx], mvy = dy[idx];
    if (mvx == 32767) {
      dist[idx] = 0.f;
      bits[idx] = -1;
      cbp_out[idx] = 0;
      continue;
    }
    const int hx = mvx & 1, hy = mvy & 1;
    const int x0 = mx * 16 + (mvx >> 1), y0 = my * 16 + (mvy >> 1);
    const int uvdxy = ((mvy & 1) << 1) | (mvx & 1) | (mvy & 2) | ((mvx & 2) >> 1);
    const int uvx = x0 >> 1, uvy = y0 >> 1, uhx = uvdxy & 1, uhy = (uvdxy >> 1) & 1;
    float dsum = 0.f;
    int bsum = 0, cbp = 0;
    for (int b = 0; b < 6; b++) {
      float blk[64], orig[64];
      int coef[64];
      if (b < 4) {
        const int bx = mx * 16 + (b & 1) * 8, by = my * 16 + (b >> 1) * 8;
        const int px = x0 + (b & 1) * 8, py = y0 + (b >> 1) * 8;
        for (int y = 0; y < 8; y++)
          for (int x = 0; x < 8; x++) {
            const int cur = cur_y[(by + y) * stride + bx + x];
            const int pred = hp_sample(ref_y, stride, w, h, px + x, py + y, hx, hy);
            blk[y * 8 + x] = (float)(cur - pred);
          }
      } else {
        const unsigned char *cplane = b == 4 ? cur_u : cur_v;
        const unsigned char *rplane = b == 4 ? ref_u : ref_v;
        const int bx = mx * 8, by = my * 8;
        for (int y = 0; y < 8; y++)
          for (int x = 0; x < 8; x++) {
            const int cur = cplane[(by + y) * cstride + bx + x];
            const int pred = hp_sample(rplane, cstride, cw, ch, uvx + x, uvy + y, uhx, uhy);
            blk[y * 8 + x] = (float)(cur - pred);
          }
      }
      dct8x8_dev(blk);
#pragma unroll
      for (int i = 0; i < 64; i++)
        orig[i] = blk[i];
#pragma unroll
      for (int i = 0; i < 64; i++) {
        const float c = blk[i];
        const float a = (c >= 0.f ? c : -c);
        const float lvl = a * inv;
        const int l = (int)lvl;
        coef[i] = c >= 0.f ? l : -l;
        const float rec = l == 0 ? 0.f : (float)(l > 0 ? l * qmul + qadd : -l * qmul - qadd);
        const float e = orig[i] - rec;
        dsum += e * e;
      }
      const int bb = inter_bits_dev(coef);
      if (bb) {
        cbp |= 1 << (5 - b);
        bsum += bb;
      }
    }
    dist[idx] = dsum;
    bits[idx] = bsum;
    cbp_out[idx] = cbp;
  }
}

void launch_rd_inter(const unsigned char *cur_y, const unsigned char *ref_y,
                     const unsigned char *cur_u, const unsigned char *ref_u,
                     const unsigned char *cur_v, const unsigned char *ref_v, int w, int h,
                     int stride, int q, const int *dx, const int *dy, int nmb, int nper,
                     float *dist, int *bits, int *cbp, cudaStream_t stream) {
  const int threads = 64;
  const int grids = (nmb + threads - 1) / threads;
  rd_inter_kernel<<<grids, threads, 0, stream>>>(cur_y, ref_y, cur_u, ref_u, cur_v, ref_v, w, h,
                                                 stride, q, dx, dy, nper, dist, bits, cbp);
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace cuda
}  // namespace xvidgpu
