#include "quant.hpp"
#include <cmath>

namespace xvidgpu {

/* ff_mpeg4_y_dc_scale_table / ff_mpeg4_c_dc_scale_table */
static const int k_y_dc_scale[32] = {
  0, 8, 8, 8, 8, 10, 12, 14, 16, 17, 18, 19, 20, 21, 22, 23,
  24, 25, 26, 27, 28, 29, 30, 31, 32, 34, 36, 38, 40, 42, 44, 46
};
static const int k_c_dc_scale[32] = {
  0, 8, 8, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14,
  14, 15, 15, 16, 16, 17, 17, 18, 18, 19, 20, 21, 22, 23, 24, 25
};

int clamp_qscale(int q) {
  if (q < 1) return 1;
  if (q > 31) return 31;
  return q;
}

int mpeg4_y_dc_scale(int qscale) { return k_y_dc_scale[clamp_qscale(qscale)]; }
int mpeg4_c_dc_scale(int qscale) { return k_c_dc_scale[clamp_qscale(qscale)]; }

static int quant_ac(float coeff, int qmul) {
  if (coeff >= 0.f)
    return (int)std::floor((coeff + 0.5f) / (float)qmul);
  return -(int)std::floor((-coeff + 0.5f) / (float)qmul);
}

void quantize_intra_h263(float *block, int qscale, int dc_scale) {
  qscale = clamp_qscale(qscale);
  if (dc_scale < 1) dc_scale = 8;
  const int qmul = qscale * 2;
  block[0] = (float)(int)std::lround(block[0] / (float)dc_scale);
  for (int i = 1; i < 64; i++)
    block[i] = (float)quant_ac(block[i], qmul);
}

void quantize_inter_h263(float *block, int qscale, float deadzone) {
  qscale = clamp_qscale(qscale);
  const float inv = 1.f / (float)(qscale * 2);
  const float dz = deadzone * (float)qscale;
  for (int i = 0; i < 64; i++) {
    const float c = block[i];
    const float a = (c >= 0.f ? c : -c) - dz;
    const float lvl = a > 0.f ? std::floor(a * inv) : 0.f;
    block[i] = c >= 0.f ? lvl : -lvl;
  }
}

static void apply_ac_h263(float *block, int start, int qscale) {
  /* ffmpeg dct_unquantize_h263: rec = level*(2q) ± ((q-1)|1) */
  const float qmul = (float)(qscale * 2);
  const float qadd = (float)((qscale - 1) | 1);
  for (int i = start; i < 64; i++) {
    const float lvl = block[i];
    if (lvl == 0.f)
      continue;
    block[i] = lvl * qmul + (lvl > 0.f ? qadd : -qadd);
  }
}

static void mpeg4_mismatch(float *block) {
  int xor_sum = 0;
  for (int i = 0; i < 64; i++) {
    int v = (int)std::lround(block[i]);
    if (v > 2047) v = 2047;
    if (v < -2048) v = -2048;
    block[i] = (float)v;
    xor_sum ^= v;
  }
  if ((xor_sum & 1) == 0) {
    int v = (int)block[63];
    v ^= 1;
    block[63] = (float)v;
  }
}

void dequant_intra_h263(float *block, int qscale, int dc_scale) {
  qscale = clamp_qscale(qscale);
  if (dc_scale < 1) dc_scale = 8;
  block[0] *= (float)dc_scale;
  apply_ac_h263(block, 1, qscale);
  /* quant_type=0 (H.263): ffmpeg does not apply MPEG-2 mismatch here */
  (void)mpeg4_mismatch;
}

void dequant_inter_h263(float *block, int qscale) {
  qscale = clamp_qscale(qscale);
  apply_ac_h263(block, 0, qscale);
  (void)mpeg4_mismatch;
}

}  // namespace xvidgpu
