#include "rate_control.hpp"
#include <algorithm>
#include <cmath>

namespace xvidgpu {

void RateControl::init(unsigned bitrate_kbps, unsigned fps_num, unsigned fps_den,
                       unsigned width, unsigned height, int keyint_in, int bframes_in) {
  keyint = keyint_in > 0 ? keyint_in : 100;
  bframes = std::max(0, bframes_in);
  frames = 0;
  total_bits = 0;
  min_q = 1;
  max_q = 31;
  cplx[kI] = cplx[kP] = cplx[kB] = 0;
  cplx_sum = 0;
  cplx_n = 0;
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
  window = std::max(2 * keyint, (int)std::lround(fps * window_sec));
  long_window = std::max(window, (int)std::lround(fps * long_window_sec));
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
  return std::clamp(q, i_min_q, 12);
}

static double b_quant(double qp, int mode) {
  switch (mode) {
    case 1: return 1.25 * qp + 1.0;
    case 2: return qp + std::max(2.0, qp * 0.5);
    case 3: return 1.25 * qp + 1.5;
    default: return qp + 2.0;
  }
}

double RateControl::b_of(double qp) const {
  return std::min(31.0, b_quant(qp, b_mode));
}

int RateControl::q_for_b() const {
  const int b = (int)std::lround(b_of(q));
  return std::clamp(b, 2, 31);
}

/* Average bits per frame at P quant qp for the recent I/P/B mix. The mix is measured, not
 * assumed: adaptive B-VOPs turn hard motion into runs of P, scene cuts add I. */
double RateControl::predict_frame_bits(const double cx[3], double qp) const {
  const double fi = std::max(frac_i, 1.0 / keyint);
  const double qi = std::clamp(qp, (double)i_min_q, 12.0);
  const double qb = b_of(qp);
  return fi * cx[kI] / qi + (1.0 - fi) * ((1.0 - frac_b) * cx[kP] / qp + frac_b * cx[kB] / qb);
}

/* Bits for an average frame now. The deficit is spread over a window that grows with the
 * encode up to long_window: short clips still land on the target, long ones let a hard scene
 * borrow from easy ones. Banked savings are capped so an easy intro does not turn into a long
 * q=1 overshoot later. Complexity compression (x264 qcomp): frame bits follow (complexity /
 * mean complexity of the encode)^qcomp, closer to constant quality than constant rate. */
double RateControl::target_bits(double cp, double mean_cp) const {
  const double bpf = (double)bits_per_frame;
  const double win = std::clamp((double)frames, (double)window, (double)long_window);
  double deficit = (double)total_bits - bpf * frames;
  deficit = std::max(deficit, -bank_frac * bpf * win);
  const double share = qcomp > 0.0 && cp > 0.0 && mean_cp > 0.0 ? std::pow(cp / mean_cp, qcomp) : 1.0;
  return std::clamp((bpf - deficit / win) * share, 0.45 * bpf, 3.0 * bpf);
}

double RateControl::solve_q(const double cx[3], double target) const {
  double lo = min_q, hi = max_q;
  if (predict_frame_bits(cx, lo) <= target)
    return lo;
  if (predict_frame_bits(cx, hi) >= target)
    return hi;
  for (int i = 0; i < 24; i++) {
    const double mid = 0.5 * (lo + hi);
    (predict_frame_bits(cx, mid) > target ? lo : hi) = mid;
  }
  return 0.5 * (lo + hi);
}

/* A new scene changes P/B cost about as much as it changed intra cost. */
static double scene_ratio(double c, double cplx_i) {
  if (cplx_i <= 0.0)
    return 1.0;
  const double r = std::clamp(c / cplx_i, 0.25, 4.0);
  return (r < 0.67 || r > 1.5) ? r : 1.0;
}

int RateControl::q_for_intra_probe(unsigned probe_bits, int probe_q) const {
  if (!enabled || cplx[kI] <= 0.0)
    return probe_q;
  const double c = (double)probe_bits * (double)std::max(1, probe_q);
  const double r = scene_ratio(c, cplx[kI]);
  if (r == 1.0)
    return probe_q;
  const double rp = std::pow(r, cut_exp);
  const double cx[3] = {c, cplx[kP] * rp, cplx[kB] * rp};
  const double mean = cplx_n ? (prior_cplx * window + cplx_sum) / (window + cplx_n) : 0.0;
  const double qs = solve_q(cx, target_bits(cx[kP], mean));
  return std::clamp((int)std::lround(qs), i_min_q, 12);
}

void RateControl::update(unsigned vop_bits, int type, int q_used) {
  if (!enabled) return;
  total_bits += (int64_t)vop_bits;
  frames++;

  const double c = (double)vop_bits * (double)std::max(1, q_used);
  bool is_cut = false;
  if (type == kI) {
    /* Without this the first P-VOPs after a cut are coded with the previous scene's quant.
     * Reset cplx[kI] to c on a cut so stale intra complexity does not spike solve_q. */
    const double r = scene_ratio(c, cplx[kI]);
    if (r != 1.0) {
      is_cut = true;
      const double rp = std::pow(r, cut_exp);
      cplx[kI] = c;
      cplx[kP] *= rp;
      cplx[kB] *= rp;
    }
  }
  const double alpha = type == kI ? 0.5 : 0.3;
  if (!is_cut)
    cplx[type] = cplx[type] > 0 ? (1.0 - alpha) * cplx[type] + alpha * c : c;
  /* Until a type has been seen, guess it from intra: P ~1/3, B ~1/7 of I at equal q. */
  if (cplx[kP] <= 0) cplx[kP] = cplx[kI] / 3.0;
  if (cplx[kB] <= 0) cplx[kB] = (cplx[kP] > 0 ? cplx[kP] : cplx[kI] / 3.0) / 2.5;
  if (cplx[kI] <= 0) cplx[kI] = cplx[kP] * 3.0;
  const double beta = 0.08;
  frac_i += beta * ((type == kI ? 1.0 : 0.0) - frac_i);
  if (type != kI)
    frac_b += beta * ((type == kB ? 1.0 : 0.0) - frac_b);

  /* The mean complexity starts from a prior worth `window` frames: the initial q spending the
   * whole budget. */
  if (cplx_n == 0)
    prior_cplx = (double)bits_per_frame * qf;
  cplx_sum += cplx[kP];
  cplx_n++;
  const double mean = (prior_cplx * window + cplx_sum) / (window + cplx_n);
  const double sol = solve_q(cplx, target_bits(cplx[kP], mean));
  const double step = is_cut ? std::max(1.0, std::fabs(sol - qf) * 0.75)
                             : std::max(1.0, qf * step_frac);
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
