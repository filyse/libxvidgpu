#ifndef XVIDGPU_MPEG4_SYNTAX_HPP
#define XVIDGPU_MPEG4_SYNTAX_HPP

#include "quadrant_bitstream.hpp"

namespace xvidgpu {

struct Mpeg4VolConfig {
  unsigned int width;
  unsigned int height;
  unsigned int time_increment_resolution;
  unsigned int fixed_vop_time_increment; /* 0 = variable rate */
  int profile_level;
};

int mpeg4_time_increment_bits(unsigned int time_increment_resolution);

void write_vol(BitstreamWriter &bs, const Mpeg4VolConfig &vol);

/** ISO user_data 0xB2: "XviD0069" — MediaInfo Writing library = XviD 69. */
void write_xvid_user_data(BitstreamWriter &bs);

/** coding_type: 0 = I, 1 = P. fcode used only for P. qscale is 1..31. */
void write_vop_header(BitstreamWriter &bs, int coding_type,
                      unsigned int modulo_time_base, unsigned int vop_time_increment,
                      int time_increment_bits, int qscale, int fcode);

extern const int zigzag_8x8[64];

/** Intra MB: MCBPC + ac_pred=0 + CBPY. cbpc = chroma CBP (0..3), cbpy = luma CBP (0..15). */
void write_mb_intra_header(BitstreamWriter &bs, int cbpc, int cbpy);

/** P-VOP skip (COD=1). */
void write_mb_skip(BitstreamWriter &bs);

/** P-VOP coded inter MB: COD=0, inter MCBPC, CBPY (xor 0xF), then MVD. */
void write_mb_inter_header(BitstreamWriter &bs, int cbpc, int cbpy);

/** P-VOP intra MB: COD=0, inter-table MCBPC intra, ac_pred=0, CBPY (not xor). */
void write_mb_p_intra_header(BitstreamWriter &bs, int cbpc, int cbpy);

void write_motion_vector(BitstreamWriter &bs, int mvd_x, int mvd_y, int fcode);

/** Intra: DC (MPEG-4 size+level) + AC run-level. dc_diff is already predicted. */
void write_intra_block_coeffs(BitstreamWriter &bs, const int coeffs[64], int dc_diff, int is_luma);

/** Inter: 64 TCOEFF with inter VLC, including DC. */
void write_inter_block_coeffs(BitstreamWriter &bs, const int coeffs[64]);

int block_last_ac(const int coeffs[64]);
int block_last_any(const int coeffs[64]);

int mpeg4_pred_dc(int left, int top_left, int top);
int mpeg4_encode_dc_diff(int quant_dc, int pred_recon, int dc_scale);

}  // namespace xvidgpu

#endif
