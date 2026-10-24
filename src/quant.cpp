#include "quant.hpp"
#include "mpeg4_syntax.hpp"
#include <algorithm>
#include <cmath>
#include <emmintrin.h>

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
  if (deadzone == 0.f) {
    const __m128 invv = _mm_set1_ps(inv);
    for (int i = 0; i < 64; i += 4) {
      const __m128 q = _mm_mul_ps(_mm_loadu_ps(block + i), invv);
      _mm_storeu_ps(block + i, _mm_cvtepi32_ps(_mm_cvttps_epi32(q)));
    }
    return;
  }
  const float dz = deadzone * (float)qscale;
  for (int i = 0; i < 64; i++) {
    const float c = block[i];
    const float a = (c >= 0.f ? c : -c) - dz;
    const float lvl = a > 0.f ? std::floor(a * inv) : 0.f;
    block[i] = c >= 0.f ? lvl : -lvl;
  }
}

void quantize_inter_trellis(float *block, int qscale, float lambda) {
  qscale = clamp_qscale(qscale);
  const int qmul = qscale * 2, qadd = (qscale - 1) | 1;
  constexpr int kPrev = 8; /* runs past 8 skipped nonzeros cost more than they save */
  float c[64], zp[65];
  bool neg[64];
  int cand[64][2], ncand[64];
  float dist[64][2];
  int last_pos = -1;
  zp[0] = 0.f;
  const float dead = (float)qadd;
  for (int i = 0; i < 64; i++) {
    const float v = block[zigzag_8x8[i]];
    const float a = std::fabs(v);
    neg[i] = v < 0.f;
    c[i] = a;
    zp[i + 1] = zp[i] + a * a;
    ncand[i] = 0;
    /* Below qadd the nearest nonzero level is farther than zero, so this coeff stays uncoded. */
    if (a <= dead)
      continue;
    int lv = (int)(a / (float)qmul);
    const float up = a - (float)((lv + 1) * qmul + qadd);
    const float dn = lv ? a - (float)(lv * qmul + qadd) : a;
    if (up * up < dn * dn) lv++;
    lv = std::min(lv, 2047);
    for (int l = lv; l >= std::max(1, lv - 1); l--) {
      const float e = a - (float)(l * qmul + qadd);
      cand[i][ncand[i]] = l;
      dist[i][ncand[i]] = e * e;
      ncand[i]++;
    }
    if (ncand[i]) last_pos = i;
  }
  for (int i = 0; i < 64; i++)
    block[i] = 0.f;
  if (last_pos < 0)
    return;

  /* node k = nonzero at position pos[k] that is not the last coefficient. */
  int pos[64], n = 0;
  float score[64];
  int from[64], lev[64];
  auto zeros = [&](int a, int b) { return a > b ? 0.f : zp[b + 1] - zp[a]; };
  float best = zeros(0, last_pos);
  int best_node = -2, best_prev = -1, best_lev = 0;
  for (int i = 0; i <= last_pos; i++) {
    if (!ncand[i])
      continue;
    float s_nl = 1e30f, s_l = 1e30f;
    int f_nl = -1, l_nl = 0, f_l = -1, l_l = 0;
    for (int k = std::max(-1, n - 1 - kPrev); k < n; k++) {
      const int pp = k < 0 ? -1 : pos[k];
      const float base = (k < 0 ? 0.f : score[k]) + zeros(pp + 1, i - 1);
      const int run = i - pp - 1;
      for (int t = 0; t < ncand[i]; t++) {
        const float d = base + dist[i][t];
        const float a = d + lambda * (float)inter_rl_bits(run, cand[i][t], 0);
        const float b = d + lambda * (float)inter_rl_bits(run, cand[i][t], 1);
        if (a < s_nl) { s_nl = a; f_nl = k; l_nl = cand[i][t]; }
        if (b < s_l) { s_l = b; f_l = k; l_l = cand[i][t]; }
      }
    }
    const float end = s_l + zeros(i + 1, last_pos);
    if (end < best) {
      best = end;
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
    return;
  auto set = [&](int p, int l) { block[zigzag_8x8[p]] = neg[p] ? (float)-l : (float)l; };
  set(pos[best_node], best_lev);
  for (int k = best_prev; k >= 0; k = from[k])
    set(pos[k], lev[k]);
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
