#ifndef XVIDGPU_RATE_CONTROL_HPP
#define XVIDGPU_RATE_CONTROL_HPP

#include <cstdint>

namespace xvidgpu {

/** 1-pass ABR: q for the next VOP from bitrate target and last VOP size. */
struct RateControl {
  int q = 8;
  int min_q = 2;
  int max_q = 31;
  int64_t bits_per_frame = 0;
  int64_t i_budget = 0;
  int64_t p_budget = 0;
  int64_t total_bits = 0;
  int64_t total_budget = 0;
  int64_t gop_bits = 0;
  int64_t overflow = 0;
  int frames = 0;
  int keyint = 25;
  bool enabled = false;

  void init(unsigned bitrate_kbps, unsigned fps_num, unsigned fps_den,
            unsigned width, unsigned height, int keyint_in);
  void update(unsigned vop_bits, bool intra);
  /** I-VOP quant: a few steps below P so a hard scene does not refresh as blocks. */
  int q_for_intra() const;
  /** How many P-VOP MBs to code intra so a skip-heavy GOP still tracks the target. */
  unsigned extra_intra_mbs(unsigned mb_count) const;
};

/** profile/level → 8-bit profile_and_level_indication. 0/0 = auto from size. */
int mpeg4_profile_level_indication(int profile, int level,
                                   unsigned width, unsigned height,
                                   unsigned bitrate_kbps);

}  // namespace xvidgpu

#endif
