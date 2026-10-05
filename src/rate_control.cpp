#include "rate_control.hpp"
#include <algorithm>
#include <cmath>

namespace xvidgpu {

void RateControl::init(unsigned bitrate_kbps, unsigned fps_num, unsigned fps_den,
                       unsigned width, unsigned height, int keyint_in, int bframes_in) {
  keyint = keyint_in > 0 ? keyint_in : 25;
  bframes = std::max(0, bframes_in);
  frames = 0;
  total_bits = 0;
  min_q = 2;
  max_q = 31;
  cplx[kI] = cplx[kP] = cplx[kB] = 0;
  frac_i = 1.0 / keyint;
  frac_b = (double)bframes / (bframes + 1);
  enabled = bitrate_kbps > 0;
  if (!enabled) {
    q = 8;
    qf = 8;
    bits_per_frame = 0;
    return;
  }

  if (fps_num == 0) fps_num = 25;
  if (fps_den == 0) fps_den = 1;
  bits_per_frame = ((int64_t)bitrate_kbps * 1000 * (int64_t)fps_den) / (int64_t)fps_num;
  if (bits_per_frame < 1) bits_per_frame = 1;

  const double fps = (double)fps_num / (double)fps_den;
  window = std::max(2 * keyint, (int)std::lround(fps * 8.0));
  const double pixels = (double)width * (double)height * fps;
  const double bpp = pixels > 0.0 ? ((double)bitrate_kbps * 1000.0 / pixels) : 0.2;
  const double safe_bpp = bpp > 1e-6 ? bpp : 0.2;
  /* q=31 on a hard scene looks like snow; ABR should overshoot briefly instead. */
  max_q = std::clamp((int)std::lround(2.4 / safe_bpp), 14, 22);
  qf = std::clamp(0.6 / safe_bpp, (double)min_q, (double)max_q);
  q = (int)std::lround(qf);
}

int RateControl::q_for_intra() const {
  if (!enabled)
    return q;
  return std::clamp(q, 4, 12);
}

static double b_quant(double qp, int mode) {
  switch (mode) {
    case 1: return 1.5 * qp + 1.0;
    case 2: return qp + std::max(2.0, qp * 0.5);
    case 3: return 1.25 * qp + 1.5;
    default: return qp + 2.0;
  }
}

int RateControl::q_for_b() const {
  const int b = (int)std::lround(b_quant(q, b_mode));
  return std::clamp(b, 2, 31);
}

/* Average bits per frame at P quant qp for the recent I/P/B mix. The mix is measured, not
 * assumed: adaptive B-VOPs turn hard motion into runs of P, scene cuts add I. */
double RateControl::predict_frame_bits(double qp) const {
  const double fi = std::max(frac_i, 1.0 / keyint);
  const double qi = std::clamp(qp, 4.0, 12.0);
  const double qb = std::min(31.0, b_quant(qp, b_mode));
  return fi * cplx[kI] / qi +
         (1.0 - fi) * ((1.0 - frac_b) * cplx[kP] / qp + frac_b * cplx[kB] / qb);
}

void RateControl::update(unsigned vop_bits, int type, int q_used) {
  if (!enabled) return;
  total_bits += (int64_t)vop_bits;
  frames++;

  const double c = (double)vop_bits * (double)std::max(1, q_used);
  const double alpha = type == kI ? 0.5 : 0.3;
  cplx[type] = cplx[type] > 0 ? (1.0 - alpha) * cplx[type] + alpha * c : c;
  /* Until a type has been seen, guess it from intra: P ~1/3, B ~1/7 of I at equal q. */
  if (cplx[kP] <= 0) cplx[kP] = cplx[kI] / 3.0;
  if (cplx[kB] <= 0) cplx[kB] = (cplx[kP] > 0 ? cplx[kP] : cplx[kI] / 3.0) / 2.5;
  if (cplx[kI] <= 0) cplx[kI] = cplx[kP] * 3.0;
  const double beta = 0.08;
  frac_i += beta * ((type == kI ? 1.0 : 0.0) - frac_i);
  if (type != kI)
    frac_b += beta * ((type == kB ? 1.0 : 0.0) - frac_b);

  const double bpf = (double)bits_per_frame;
  /* Spread the deficit over `window` frames. Banked savings are capped so an easy intro
   * does not turn into a long q=2 overshoot later. */
  double deficit = (double)total_bits - bpf * frames;
  deficit = std::max(deficit, -bpf * window);
  const double target = std::clamp(bpf - deficit / window, 0.3 * bpf, 2.5 * bpf);

  double lo = min_q, hi = max_q, sol;
  if (predict_frame_bits(lo) <= target) {
    sol = lo;
  } else if (predict_frame_bits(hi) >= target) {
    sol = hi;
  } else {
    for (int i = 0; i < 24; i++) {
      const double mid = 0.5 * (lo + hi);
      (predict_frame_bits(mid) > target ? lo : hi) = mid;
    }
    sol = 0.5 * (lo + hi);
  }
  const double step = frames <= keyint ? 2.0 : 1.0;
  qf = std::clamp(sol, qf - step, qf + step);
  q = std::clamp((int)std::lround(qf), min_q, max_q);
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
