#include "rate_control.hpp"
#include <cmath>

namespace {

int clamp_q(int q, int lo, int hi) {
  if (q < lo) return lo;
  if (q > hi) return hi;
  return q;
}

}  // namespace

namespace xvidgpu {

void RateControl::init(unsigned bitrate_kbps, unsigned fps_num, unsigned fps_den,
                       unsigned width, unsigned height, int keyint_in) {
  keyint = keyint_in > 0 ? keyint_in : 25;
  frames = 0;
  total_bits = 0;
  total_budget = 0;
  gop_bits = 0;
  overflow = 0;
  min_q = 2;
  max_q = 31;
  enabled = bitrate_kbps > 0;
  if (!enabled) {
    q = 8;
    bits_per_frame = 0;
    i_budget = 0;
    p_budget = 0;
    return;
  }

  if (fps_num == 0) fps_num = 25;
  if (fps_den == 0) fps_den = 1;
  bits_per_frame = ((int64_t)bitrate_kbps * 1000 * (int64_t)fps_den) / (int64_t)fps_num;
  if (bits_per_frame < 1) bits_per_frame = 1;

  const int64_t gop = bits_per_frame * (int64_t)keyint;
  if (keyint <= 1) {
    i_budget = bits_per_frame;
    p_budget = bits_per_frame;
  } else {
    /* Intra is expensive; give it half the GOP so I-VOP does not yank q to 31. */
    i_budget = gop * 50 / 100;
    if (i_budget < bits_per_frame) i_budget = bits_per_frame;
    p_budget = (gop - i_budget) / (keyint - 1);
    if (p_budget < 1) p_budget = 1;
  }

  const double fps = (double)fps_num / (double)fps_den;
  const double pixels = (double)width * (double)height * fps;
  const double bpp = pixels > 0.0 ? ((double)bitrate_kbps * 1000.0 / pixels) : 0.2;
  const double safe_bpp = bpp > 1e-6 ? bpp : 0.2;
  int est = (int)std::lround(0.85 / safe_bpp);
  /* q=31 on a hard scene looks like snow; ABR should overshoot briefly instead. */
  max_q = (int)std::lround(2.4 / safe_bpp);
  if (max_q < 14) max_q = 14;
  if (max_q > 22) max_q = 22;
  q = clamp_q(est, min_q, max_q);
}

int RateControl::q_for_intra() const {
  if (!enabled)
    return q;
  /* Floor 4: q=2 I-VOP wastes the GOP. Cap 12: keep a readable refresh. */
  int qi = q;
  if (qi < 4) qi = 4;
  if (qi > 12) qi = 12;
  return qi;
}

void RateControl::update(unsigned vop_bits, bool intra) {
  if (!enabled) return;
  const int64_t budget = intra ? i_budget : p_budget;
  total_bits += (int64_t)vop_bits;
  total_budget += budget;
  if (keyint > 0 && (frames % keyint) == 0)
    gop_bits = (int64_t)vop_bits;
  else
    gop_bits += (int64_t)vop_bits;
  frames++;

  const int64_t drift = total_bits - total_budget;
  const int64_t equal_target = bits_per_frame * (int64_t)frames;
  const int64_t equal_drift = total_bits - equal_target;
  /* I-VOP is allowed to be ~3× a P; do not count that as panic overshoot. */
  overflow += (int64_t)vop_bits - bits_per_frame;
  if (intra)
    overflow -= bits_per_frame * 2;

  const int64_t react = bits_per_frame * 6;
  int step = 0;
  if (overflow > react && (drift > bits_per_frame || equal_drift > bits_per_frame))
    step = 1;
  else if (overflow < -react || equal_drift < -4 * bits_per_frame)
    step = (overflow < -2 * react) ? -2 : -1;
  q = clamp_q(q + step, min_q, max_q);
  overflow = overflow * 7 / 8;
}

unsigned RateControl::extra_intra_mbs(unsigned mb_count) const {
  if (!enabled || frames < 1 || mb_count < 1)
    return 0;
  const int gop_pos = keyint > 0 ? (frames % keyint) : 0;
  int remaining = keyint - gop_pos;
  if (remaining < 1) remaining = 1;
  const int64_t gop_target = bits_per_frame * (int64_t)keyint;
  if (gop_bits >= gop_target * 90 / 100)
    return 0;
  const int64_t need_avg = (gop_target - gop_bits) / remaining;
  const int64_t typical_p = 20000; /* skip-heavy P-VOP */
  if (need_avg <= typical_p)
    return 0;
  const int64_t extra_bytes = (need_avg - typical_p) / 8;
  unsigned n = (unsigned)(extra_bytes / 80);
  if (n < 1) n = 1;
  if (n > mb_count / 2) n = mb_count / 2;
  return n;
}

int mpeg4_profile_level_indication(int profile, int level,
                                   unsigned width, unsigned height,
                                   unsigned bitrate_kbps) {
  if (profile != 0)
    return profile & 0xFF;
  if (level > 0) {
    if (level == 1) return 0x01;
    if (level == 2) return 0x02;
    return 0x03;
  }
  (void)bitrate_kbps;
  if (width <= 176 && height <= 144) return 0x01; /* Simple L1 */
  if (width <= 352 && height <= 288) return 0x03; /* Simple L3 */
  return 0xF5; /* Advanced Simple L5 — typical 720×400 XviD */
}

}  // namespace xvidgpu
