#include "dct_8x8.hpp"
#include <emmintrin.h>

namespace xvidgpu {

/*
 * Orthonormal 8-point DCT-II / IDCT-II (α0=1/√8, αk=√(2/8)).
 * Same math as the old cos() loops, but the 8×8 basis is a constant matrix.
 */
namespace {

constexpr float C[8][8] = {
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

static void dct1d(const float *in, float *out) {
  const __m128 x0 = _mm_loadu_ps(in);
  const __m128 x1 = _mm_loadu_ps(in + 4);
  for (int k = 0; k < 8; k++) {
    __m128 p = _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(&C[k][0]), x0),
                          _mm_mul_ps(_mm_loadu_ps(&C[k][4]), x1));
    p = _mm_add_ps(p, _mm_movehl_ps(p, p));
    p = _mm_add_ss(p, _mm_shuffle_ps(p, p, 1));
    out[k] = _mm_cvtss_f32(p);
  }
}

/* C transposed so IDCT can use the same row-vector SSE path as DCT. */
constexpr float CT[8][8] = {
    {0.353553390593273762f,  0.490392640201615215f,  0.461939766255643368f,  0.415734806151272618f,
     0.353553390593273762f,  0.277785116509801112f,  0.191341716182544886f,  0.097545161008064166f},
    {0.353553390593273762f,  0.415734806151272618f,  0.191341716182544886f, -0.097545161008064166f,
    -0.353553390593273762f, -0.490392640201615215f, -0.461939766255643368f, -0.277785116509801112f},
    {0.353553390593273762f,  0.277785116509801112f, -0.191341716182544886f, -0.490392640201615215f,
    -0.353553390593273762f,  0.097545161008064166f,  0.461939766255643368f,  0.415734806151272618f},
    {0.353553390593273762f,  0.097545161008064166f, -0.461939766255643368f, -0.277785116509801112f,
     0.353553390593273762f,  0.415734806151272618f, -0.191341716182544886f, -0.490392640201615215f},
    {0.353553390593273762f, -0.097545161008064166f, -0.461939766255643368f,  0.277785116509801112f,
     0.353553390593273762f, -0.415734806151272618f, -0.191341716182544886f,  0.490392640201615215f},
    {0.353553390593273762f, -0.277785116509801112f, -0.191341716182544886f,  0.490392640201615215f,
    -0.353553390593273762f, -0.097545161008064166f,  0.461939766255643368f, -0.415734806151272618f},
    {0.353553390593273762f, -0.415734806151272618f,  0.191341716182544886f,  0.097545161008064166f,
    -0.353553390593273762f,  0.490392640201615215f, -0.461939766255643368f,  0.277785116509801112f},
    {0.353553390593273762f, -0.490392640201615215f,  0.461939766255643368f, -0.415734806151272618f,
     0.353553390593273762f, -0.277785116509801112f,  0.191341716182544886f, -0.097545161008064166f},
};

static void idct1d(const float *in, float *out) {
  const __m128 x0 = _mm_loadu_ps(in);
  const __m128 x1 = _mm_loadu_ps(in + 4);
  for (int n = 0; n < 8; n++) {
    __m128 p = _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(&CT[n][0]), x0),
                          _mm_mul_ps(_mm_loadu_ps(&CT[n][4]), x1));
    p = _mm_add_ps(p, _mm_movehl_ps(p, p));
    p = _mm_add_ss(p, _mm_shuffle_ps(p, p, 1));
    out[n] = _mm_cvtss_f32(p);
  }
}

static void transpose4(__m128 &r0, __m128 &r1, __m128 &r2, __m128 &r3) {
  const __m128 t0 = _mm_unpacklo_ps(r0, r1);
  const __m128 t1 = _mm_unpackhi_ps(r0, r1);
  const __m128 t2 = _mm_unpacklo_ps(r2, r3);
  const __m128 t3 = _mm_unpackhi_ps(r2, r3);
  r0 = _mm_shuffle_ps(t0, t2, 0x44);
  r1 = _mm_shuffle_ps(t0, t2, 0xEE);
  r2 = _mm_shuffle_ps(t1, t3, 0x44);
  r3 = _mm_shuffle_ps(t1, t3, 0xEE);
}

/* Four 4x4 blocks. Element (i, j) lands at (j, i); values are not changed. */
static void transpose_8x8(float *m) {
  __m128 a0 = _mm_loadu_ps(m + 0), b0 = _mm_loadu_ps(m + 4);
  __m128 a1 = _mm_loadu_ps(m + 8), b1 = _mm_loadu_ps(m + 12);
  __m128 a2 = _mm_loadu_ps(m + 16), b2 = _mm_loadu_ps(m + 20);
  __m128 a3 = _mm_loadu_ps(m + 24), b3 = _mm_loadu_ps(m + 28);
  __m128 a4 = _mm_loadu_ps(m + 32), b4 = _mm_loadu_ps(m + 36);
  __m128 a5 = _mm_loadu_ps(m + 40), b5 = _mm_loadu_ps(m + 44);
  __m128 a6 = _mm_loadu_ps(m + 48), b6 = _mm_loadu_ps(m + 52);
  __m128 a7 = _mm_loadu_ps(m + 56), b7 = _mm_loadu_ps(m + 60);
  transpose4(a0, a1, a2, a3);
  transpose4(a4, a5, a6, a7);
  transpose4(b0, b1, b2, b3);
  transpose4(b4, b5, b6, b7);
  _mm_storeu_ps(m + 0, a0);
  _mm_storeu_ps(m + 4, a4);
  _mm_storeu_ps(m + 8, a1);
  _mm_storeu_ps(m + 12, a5);
  _mm_storeu_ps(m + 16, a2);
  _mm_storeu_ps(m + 20, a6);
  _mm_storeu_ps(m + 24, a3);
  _mm_storeu_ps(m + 28, a7);
  _mm_storeu_ps(m + 32, b0);
  _mm_storeu_ps(m + 36, b4);
  _mm_storeu_ps(m + 40, b1);
  _mm_storeu_ps(m + 44, b5);
  _mm_storeu_ps(m + 48, b2);
  _mm_storeu_ps(m + 52, b6);
  _mm_storeu_ps(m + 56, b3);
  _mm_storeu_ps(m + 60, b7);
}

/* Same orthonormal product as the scalar column pass. dct1d's add order is unchanged,
 * so the coefficients match the matrix form; only the 8x8 transpose moved into SSE. */
static void apply_sep(float *block, void (*xform)(const float *, float *)) {
  float tmp[64];
  float row[8];
  for (int y = 0; y < 8; y++)
    xform(block + y * 8, tmp + y * 8);
  transpose_8x8(tmp);
  for (int y = 0; y < 8; y++) {
    xform(tmp + y * 8, row);
    for (int x = 0; x < 8; x++)
      block[y * 8 + x] = row[x];
  }
  transpose_8x8(block);
}

}  // namespace

void dct_8x8_fwd(float *block) { apply_sep(block, dct1d); }
void dct_8x8_inv(float *block) { apply_sep(block, idct1d); }

}  // namespace xvidgpu
