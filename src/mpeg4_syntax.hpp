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
  int low_delay; /* 1 = IPPP (no reorder). 0 = B-VOP, decoder must delay refs. */
};

int mpeg4_time_increment_bits(unsigned int time_increment_resolution);

/** Map 23.976-family fractions (23976/1000, 2997/125, …) to 24000/1001 so AVI and VOL agree. */
void mpeg4_snap_ntsc_rate(unsigned *num, unsigned *den);

void write_vol(BitstreamWriter &bs, const Mpeg4VolConfig &vol);

/** ISO user_data 0xB2: "xvidgpu <ver>" — MediaInfo Writing library. */
void write_encoder_user_data(BitstreamWriter &bs, const char *version);

/** coding_type: 0 = I, 1 = P, 2 = B. fcode_b used only for B. qscale is 1..31. */
void write_vop_header(BitstreamWriter &bs, int coding_type,
                      unsigned int modulo_time_base, unsigned int vop_time_increment,
                      int time_increment_bits, int qscale, int fcode, int fcode_b = 4);

/** B-VOP: modb1=1, decoder uses direct MV (colocated, delta 0). */
void write_mb_b_not_coded(BitstreamWriter &bs);

/** B-VOP coded MB. mb_type: 0 direct, 1 interpolate, 2 backward, 3 forward. */
void write_mb_b_coded(BitstreamWriter &bs, int mb_type, int cbp);

extern const int zigzag_8x8[64];

/** Intra MB: MCBPC + ac_pred=0 + CBPY. cbpc = chroma CBP (0..3), cbpy = luma CBP (0..15). */
void write_mb_intra_header(BitstreamWriter &bs, int cbpc, int cbpy);

/** P-VOP skip (COD=1). */
void write_mb_skip(BitstreamWriter &bs);

/** P-VOP coded inter MB: COD=0, inter MCBPC, CBPY (xor 0xF), then MVD. */
void write_mb_inter_header(BitstreamWriter &bs, int cbpc, int cbpy, int delta = 0, bool four = false);

/** P-VOP intra MB: COD=0, inter-table MCBPC intra, ac_pred=0, CBPY (not xor). */
void write_mb_p_intra_header(BitstreamWriter &bs, int cbpc, int cbpy, int delta = 0);

void write_motion_vector(BitstreamWriter &bs, int mvd_x, int mvd_y, int fcode);

/** Intra: DC (MPEG-4 size+level) + AC run-level. dc_diff is already predicted. */
void write_intra_block_coeffs(BitstreamWriter &bs, const int coeffs[64], int dc_diff, int is_luma);

/** Inter: 64 TCOEFF with inter VLC, including DC. */
void write_inter_block_coeffs(BitstreamWriter &bs, const int coeffs[64]);
void write_inter_block_coeffs(BitstreamWriter &bs, const short *coeffs);

/** Bits of one inter TCOEF (run, level, last) including sign and escapes. */
int inter_rl_bits(int run, int level, int last);

/** 2×64×64 inter RL code lengths, layout [last][run][abs level]. */
void mpeg4_copy_inter_rl_len(unsigned char *dst);

/** Bit counts of what write_* would emit, for rate-distortion decisions.
 *  cbp: bit 5..2 = luma blocks 0..3, bit 1..0 = U, V. */
int inter_block_bits(const int coeffs[64]);
int intra_block_ac_bits(const int coeffs[64]);
int dc_diff_bits(int diff, int is_luma);
int p_inter_header_bits(int cbp);
int p_intra_header_bits(int cbp);

int block_last_ac(const int coeffs[64]);
int block_last_any(const int coeffs[64]);

int mpeg4_pred_dc(int left, int top_left, int top);
int mpeg4_encode_dc_diff(int quant_dc, int pred_recon, int dc_scale);

}  // namespace xvidgpu

#endif
