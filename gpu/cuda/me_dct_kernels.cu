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

/* rounding_type=0: (a+b+1)>>1 ; both-odd: (a+b+c+d+2)>>2 */
__device__ int sad16_hp(const unsigned char cur[256],
                        const unsigned char *__restrict__ ref,
                        int stride, int w, int h, int x0, int y0, int hx, int hy) {
  const int x1 = x0 + 16 + hx;
  const int y1 = y0 + 16 + hy;
  const bool inside = x0 >= 0 && y0 >= 0 && x1 <= w && y1 <= h;
  int s = 0;
  if (inside && !hx && !hy)
    return sad16_shared(cur, ref, stride, x0, y0);
  for (int y = 0; y < 16; y++) {
    for (int x = 0; x < 16; x++) {
      int v;
      if (inside) {
        const unsigned char *p = ref + (y0 + y) * stride + (x0 + x);
        const int a = p[0];
        if (hx && hy)
          v = (a + p[1] + p[stride] + p[stride + 1] + 2) >> 2;
        else if (hx)
          v = (a + p[1] + 1) >> 1;
        else if (hy)
          v = (a + p[stride] + 1) >> 1;
        else
          v = a;
      } else {
        const int xa = clip_xy(x0 + x, 0, w - 1);
        const int ya = clip_xy(y0 + y, 0, h - 1);
        const int a = ref[ya * stride + xa];
        if (hx && hy) {
          const int b = ref[ya * stride + clip_xy(x0 + x + 1, 0, w - 1)];
          const int c = ref[clip_xy(y0 + y + 1, 0, h - 1) * stride + xa];
          const int d = ref[clip_xy(y0 + y + 1, 0, h - 1) * stride +
                            clip_xy(x0 + x + 1, 0, w - 1)];
          v = (a + b + c + d + 2) >> 2;
        } else if (hx) {
          v = (a + ref[ya * stride + clip_xy(x0 + x + 1, 0, w - 1)] + 1) >> 1;
        } else if (hy) {
          v = (a + ref[clip_xy(y0 + y + 1, 0, h - 1) * stride + xa] + 1) >> 1;
        } else {
          v = a;
        }
      }
      s += (int)cur[y * 16 + x] > v ? (int)cur[y * 16 + x] - v
                                    : v - (int)cur[y * 16 + x];
    }
  }
  return s;
}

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
  for (int p = tid; p < npos; p += 256) {
    int dx = min_dx + 2 * (p % nxc);
    int dy = min_dy + 2 * (p / nxc);
    if (dx > max_dx) dx = max_dx;
    if (dy > max_dy) dy = max_dy;
    const int s = sad16_shared(sh_cur, ref, stride, bx + dx, by + dy);
    if (s < best || (s == best && (abs(dx) + abs(dy) < abs(bdx) + abs(bdy)))) {
      best = s;
      bdx = dx;
      bdy = dy;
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

  if (tid == 0) {
    int fdx = sh_dx[0], fdy = sh_dy[0], fsad = sh_sad[0];
    for (int hy = -1; hy <= 1; hy++) {
      for (int hx = -1; hx <= 1; hx++) {
        if (hx == 0 && hy == 0)
          continue;
        const int dx = fdx + hx, dy = fdy + hy;
        if (dx < min_dx || dx > max_dx || dy < min_dy || dy > max_dy)
          continue;
        const int s = sad16_shared(sh_cur, ref, stride, bx + dx, by + dy);
        if (s < fsad) {
          fsad = s;
          fdx = dx;
          fdy = dy;
        }
      }
    }
    /* Half-pel units in the bitstream. Same early-out as CPU refine (SAD < 800). */
    int bhx = fdx * 2, bhy = fdy * 2;
    if (fsad >= 800) {
      for (int hy = -1; hy <= 1; hy++) {
        for (int hx = -1; hx <= 1; hx++) {
          if (hx == 0 && hy == 0)
            continue;
          const int ndx = bhx + hx, ndy = bhy + hy;
          const int s = sad16_hp(sh_cur, ref, stride, width, height,
                                 bx + (ndx >> 1), by + (ndy >> 1), ndx & 1, ndy & 1);
          if (s < fsad) {
            fsad = s;
            bhx = ndx;
            bhy = ndy;
          }
        }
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

}  // namespace cuda
}  // namespace xvidgpu
