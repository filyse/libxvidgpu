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
  int min_q = 2;
  int max_q = 31;
  int64_t bits_per_frame = 0;
  int64_t total_bits = 0;
  int frames = 0;
  int keyint = 25;
  int bframes = 2;
  int window = 200;
  int b_mode = 1;
  bool enabled = false;
  double qf = 8.0;
  double cplx[3] = {0, 0, 0};
  /* Recent share of I among all VOPs and of B among P+B. */
  double frac_i = 0.04, frac_b = 0.67;

  void init(unsigned bitrate_kbps, unsigned fps_num, unsigned fps_den,
            unsigned width, unsigned height, int keyint_in, int bframes_in = 2);
  void update(unsigned vop_bits, int type, int q_used);
  /** I-VOP quant: floor 4 (q=2 I-VOP wastes the GOP), cap 12 (readable refresh). */
  int q_for_intra() const;
  int q_for_b() const;

 private:
  double predict_frame_bits(double qp) const;
};

/** profile/level → 8-bit profile_and_level_indication. 0/0 = auto from size. */
int mpeg4_profile_level_indication(int profile, int level,
                                   unsigned width, unsigned height,
                                   unsigned bitrate_kbps);

}  // namespace xvidgpu

#endif
