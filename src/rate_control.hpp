#ifndef XVIDGPU_RATE_CONTROL_HPP
#define XVIDGPU_RATE_CONTROL_HPP

#include <cstdint>

namespace xvidgpu {

/** 1-pass ABR. A bits*q model per VOP type picks the P quant that makes an average frame of
 *  the recent I/P/B mix fit the budget; the deficit is spread over a few seconds so easy scenes bank bits for hard
 *  ones instead of burning them. */
struct RateControl {
  enum { kI = 0, kP = 1, kB = 2 };

  int q = 8;
  int min_q = 1;
  int max_q = 31;
  int i_min_q = 2;
  int64_t bits_per_frame = 0;
  int64_t total_bits = 0;
  int frames = 0;
  int keyint = 100;
  int bframes = 2;
  int window = 200;
  double window_sec = 8.0;
  int b_mode = 1;
  bool enabled = false;
  double qf = 8.0;
  double cplx[3] = {0, 0, 0};
  /* Recent share of I among all VOPs and of B among P+B. */
  double frac_i = 0.04, frac_b = 0.67;
  /* 0 = constant bits per window; >0 = bits follow (complexity / mean complexity)^qcomp.
   * 0.6 cut the VMAF BD-rate gap to 2-pass xvid_encraw on a 4 min episode cut from +17% to
   * +5%; constant rate starves hard scenes and the easy scene after them. */
  double qcomp = 0.55;
  double cplx_sum = 0.0, prior_cplx = 0.0;
  int cplx_n = 0;
  int long_window = 1500;
  double long_window_sec = 60.0;
  /* Savings kept for later, as a fraction of the deficit window (caps the later boost). */
  double bank_frac = 0.5;
  /* Largest quant change per VOP, as a fraction of the quant (at least 1). */
  double step_frac = 0.25;
  /* On a scene cut P/B cost is scaled by (new intra cost / old intra cost)^cut_exp. Motion
   * usually changes with detail: a still face after moving foliage is far cheaper to predict
   * than its intra cost says. 2 cut the long-episode VMAF BD-rate gap from +6.1% to +5.4%. */
  double cut_exp = 2.0;

  void init(unsigned bitrate_kbps, unsigned fps_num, unsigned fps_den,
            unsigned width, unsigned height, int keyint_in, int bframes_in = 2);
  void update(unsigned vop_bits, int type, int q_used);
  /** I-VOP quant: floor 4 (q=2 I-VOP wastes the GOP), cap 12 (readable refresh). */
  int q_for_intra() const;
  int q_for_b() const;

  /** I-VOP quant after a trial encode at probe_q cost probe_bits: on a scene change the RC
   *  re-solves with the new scene's cost; otherwise probe_q. */
  int q_for_intra_probe(unsigned probe_bits, int probe_q) const;

 private:
  double b_of(double qp) const;
  double predict_frame_bits(const double cx[3], double qp) const;
  double target_bits(double cp, double mean_cp) const;
  double solve_q(const double cx[3], double target) const;
};

/** profile/level → 8-bit profile_and_level_indication. 0/0 = auto from size. */
int mpeg4_profile_level_indication(int profile, int level,
                                   unsigned width, unsigned height,
                                   unsigned bitrate_kbps);

}  // namespace xvidgpu

#endif
