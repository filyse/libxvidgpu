#include "mpeg4_syntax.hpp"
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <emmintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace xvidgpu {

const int zigzag_8x8[64] = {
  0,  1,  8, 16,  9,  2,  3, 10,
  17, 24, 32, 25, 18, 11,  4,  5,
  12, 19, 26, 33, 40, 48, 41, 34,
  27, 20, 13,  6,  7, 14, 21, 28,
  35, 42, 49, 56, 57, 50, 43, 36,
  29, 22, 15, 23, 30, 37, 44, 51,
  58, 59, 52, 45, 38, 31, 39, 46,
  53, 60, 61, 54, 47, 55, 62, 63
};

/* ffmpeg ff_mpeg4_DCtab_* : [0]=code, [1]=length */
static const unsigned char k_dc_lum[13][2] = {
  { 3, 3 }, { 3, 2 }, { 2, 2 }, { 2, 3 }, { 1, 3 }, { 1, 4 }, { 1, 5 }, { 1, 6 }, { 1, 7 },
  { 1, 8 }, { 1, 9 }, { 1, 10 }, { 1, 11 },
};
static const unsigned char k_dc_chrom[13][2] = {
  { 3, 2 }, { 2, 2 }, { 1, 2 }, { 1, 3 }, { 1, 4 }, { 1, 5 }, { 1, 6 }, { 1, 7 }, { 1, 8 },
  { 1, 9 }, { 1, 10 }, { 1, 11 }, { 1, 12 },
};

static const unsigned char k_intra_MCBPC_code[9] = { 1, 1, 2, 3, 1, 1, 2, 3, 1 };
static const unsigned char k_intra_MCBPC_bits[9]  = { 1, 3, 3, 3, 4, 6, 6, 6, 9 };

static const unsigned char k_inter_MCBPC_code[28] = {
  1, 3, 2, 5, 3, 4, 3, 3, 3, 7, 6, 5, 4, 4, 3, 2, 2, 5, 4, 5, 1, 0, 0, 0, 2, 12, 14, 15,
};
static const unsigned char k_inter_MCBPC_bits[28] = {
  1, 4, 4, 6, 5, 8, 8, 7, 3, 7, 7, 9, 6, 9, 9, 9, 3, 7, 7, 8, 9, 0, 0, 0, 11, 13, 13, 13,
};

static const unsigned char k_cbpy_tab[16][2] = {
  { 3, 4 }, { 5, 5 }, { 4, 5 }, { 9, 4 }, { 3, 5 }, { 7, 4 }, { 2, 6 },
  { 11, 4 }, { 2, 5 }, { 3, 6 }, { 5, 4 }, { 10, 4 }, { 4, 4 }, { 8, 4 },
  { 6, 4 }, { 3, 2 }
};

static const unsigned char k_mvtab[33][2] = {
  { 1, 1 }, { 1, 2 }, { 1, 3 }, { 1, 4 }, { 3, 6 }, { 5, 7 },
  { 4, 7 }, { 3, 7 }, { 11, 9 }, { 10, 9 }, { 9, 9 }, { 17, 10 },
  { 16, 10 }, { 15, 10 }, { 14, 10 }, { 13, 10 }, { 12, 10 }, { 11, 10 },
  { 10, 10 }, { 9, 10 }, { 8, 10 }, { 7, 10 }, { 6, 10 }, { 5, 10 },
  { 4, 10 }, { 7, 11 }, { 6, 11 }, { 5, 11 }, { 4, 11 }, { 3, 11 },
  { 2, 11 }, { 3, 12 }, { 2, 12 }
};

static const uint16_t k_intra_vlc[103][2] = {
  { 0x2, 2 }, { 0x6, 3 }, { 0xf, 4 }, { 0xd, 5 }, { 0xc, 5 },
  { 0x15, 6 }, { 0x13, 6 }, { 0x12, 6 }, { 0x17, 7 },
  { 0x1f, 8 }, { 0x1e, 8 }, { 0x1d, 8 }, { 0x25, 9 },
  { 0x24, 9 }, { 0x23, 9 }, { 0x21, 9 }, { 0x21, 10 },
  { 0x20, 10 }, { 0xf, 10 }, { 0xe, 10 }, { 0x7, 11 },
  { 0x6, 11 }, { 0x20, 11 }, { 0x21, 11 }, { 0x50, 12 },
  { 0x51, 12 }, { 0x52, 12 }, { 0xe, 4 }, { 0x14, 6 },
  { 0x16, 7 }, { 0x1c, 8 }, { 0x20, 9 }, { 0x1f, 9 },
  { 0xd, 10 }, { 0x22, 11 }, { 0x53, 12 }, { 0x55, 12 },
  { 0xb, 5 }, { 0x15, 7 }, { 0x1e, 9 }, { 0xc, 10 },
  { 0x56, 12 }, { 0x11, 6 }, { 0x1b, 8 }, { 0x1d, 9 },
  { 0xb, 10 }, { 0x10, 6 }, { 0x22, 9 }, { 0xa, 10 },
  { 0xd, 6 }, { 0x1c, 9 }, { 0x8, 10 }, { 0x12, 7 },
  { 0x1b, 9 }, { 0x54, 12 }, { 0x14, 7 }, { 0x1a, 9 },
  { 0x57, 12 }, { 0x19, 8 }, { 0x9, 10 }, { 0x18, 8 },
  { 0x23, 11 }, { 0x17, 8 }, { 0x19, 9 }, { 0x18, 9 },
  { 0x7, 10 }, { 0x58, 12 }, { 0x7, 4 }, { 0xc, 6 },
  { 0x16, 8 }, { 0x17, 9 }, { 0x6, 10 }, { 0x5, 11 },
  { 0x4, 11 }, { 0x59, 12 }, { 0xf, 6 }, { 0x16, 9 },
  { 0x5, 10 }, { 0xe, 6 }, { 0x4, 10 }, { 0x11, 7 },
  { 0x24, 11 }, { 0x10, 7 }, { 0x25, 11 }, { 0x13, 7 },
  { 0x5a, 12 }, { 0x15, 8 }, { 0x5b, 12 }, { 0x14, 8 },
  { 0x13, 8 }, { 0x1a, 8 }, { 0x15, 9 }, { 0x14, 9 },
  { 0x13, 9 }, { 0x12, 9 }, { 0x11, 9 }, { 0x26, 11 },
  { 0x27, 11 }, { 0x5c, 12 }, { 0x5d, 12 }, { 0x5e, 12 },
  { 0x5f, 12 }, { 0x3, 7 },
};
static const int8_t k_intra_run[102] = {
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 9, 9, 10, 11, 12, 13, 14,
  0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
};
static const int8_t k_intra_level[102] = {
  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4, 5, 1, 2, 3, 4, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 1, 2, 1, 1, 1, 1, 1,
  1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
};

static const uint16_t k_inter_vlc[103][2] = {
  { 0x2, 2 }, { 0xf, 4 }, { 0x15, 6 }, { 0x17, 7 },
  { 0x1f, 8 }, { 0x25, 9 }, { 0x24, 9 }, { 0x21, 10 },
  { 0x20, 10 }, { 0x7, 11 }, { 0x6, 11 }, { 0x20, 11 },
  { 0x6, 3 }, { 0x14, 6 }, { 0x1e, 8 }, { 0xf, 10 },
  { 0x21, 11 }, { 0x50, 12 }, { 0xe, 4 }, { 0x1d, 8 },
  { 0xe, 10 }, { 0x51, 12 }, { 0xd, 5 }, { 0x23, 9 },
  { 0xd, 10 }, { 0xc, 5 }, { 0x22, 9 }, { 0x52, 12 },
  { 0xb, 5 }, { 0xc, 10 }, { 0x53, 12 }, { 0x13, 6 },
  { 0xb, 10 }, { 0x54, 12 }, { 0x12, 6 }, { 0xa, 10 },
  { 0x11, 6 }, { 0x9, 10 }, { 0x10, 6 }, { 0x8, 10 },
  { 0x16, 7 }, { 0x55, 12 }, { 0x15, 7 }, { 0x14, 7 },
  { 0x1c, 8 }, { 0x1b, 8 }, { 0x21, 9 }, { 0x20, 9 },
  { 0x1f, 9 }, { 0x1e, 9 }, { 0x1d, 9 }, { 0x1c, 9 },
  { 0x1b, 9 }, { 0x1a, 9 }, { 0x22, 11 }, { 0x23, 11 },
  { 0x56, 12 }, { 0x57, 12 }, { 0x7, 4 }, { 0x19, 9 },
  { 0x5, 11 }, { 0xf, 6 }, { 0x4, 11 }, { 0xe, 6 },
  { 0xd, 6 }, { 0xc, 6 }, { 0x13, 7 }, { 0x12, 7 },
  { 0x11, 7 }, { 0x10, 7 }, { 0x1a, 8 }, { 0x19, 8 },
  { 0x18, 8 }, { 0x17, 8 }, { 0x16, 8 }, { 0x15, 8 },
  { 0x14, 8 }, { 0x13, 8 }, { 0x18, 9 }, { 0x17, 9 },
  { 0x16, 9 }, { 0x15, 9 }, { 0x14, 9 }, { 0x13, 9 },
  { 0x12, 9 }, { 0x11, 9 }, { 0x7, 10 }, { 0x6, 10 },
  { 0x5, 10 }, { 0x4, 10 }, { 0x24, 11 }, { 0x25, 11 },
  { 0x26, 11 }, { 0x27, 11 }, { 0x58, 12 }, { 0x59, 12 },
  { 0x5a, 12 }, { 0x5b, 12 }, { 0x5c, 12 }, { 0x5d, 12 },
  { 0x5e, 12 }, { 0x5f, 12 }, { 0x3, 7 },
};
static const int8_t k_inter_level[102] = {
  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4,
  5, 6, 1, 2, 3, 4, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1,
  2, 3, 1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 1, 2, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1,
};
static const int8_t k_inter_run[102] = {
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1,
  1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6,
  6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 12, 13, 14, 15, 16,
  17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 0, 0, 0, 1, 1, 2,
  3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
  19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34,
  35, 36, 37, 38, 39, 40,
};

int mpeg4_time_increment_bits(unsigned int tir) {
  if (tir <= 1) return 1;
  unsigned v = tir - 1;
  int bits = 0;
  while (v) {
    bits++;
    v >>= 1;
  }
  return bits;
}

void mpeg4_snap_ntsc_rate(unsigned *num, unsigned *den) {
  if (!num || !den || !*num || !*den)
    return;
  if (*den == 1001)
    return;
  if ((*num == 23976 && *den == 1000) || (*num == 2997 && *den == 125)) {
    *num = 24000;
    *den = 1001;
    return;
  }
  if ((*num == 29970 && *den == 1000) || (*num == 2997 && *den == 100)) {
    *num = 30000;
    *den = 1001;
    return;
  }
  if (*num == 47952 && *den == 1000) {
    *num = 48000;
    *den = 1001;
    return;
  }
  const double fps = (double)*num / (double)*den;
  for (unsigned base : {24u, 30u, 48u, 60u, 120u}) {
    const double ntsc = base * 1000.0 / 1001.0;
    if (std::fabs(fps - ntsc) < 0.002) {
      *num = base * 1000;
      *den = 1001;
      return;
    }
  }
}

void write_encoder_user_data(BitstreamWriter &bs, const char *version) {
  char id[40];
  std::snprintf(id, sizeof(id), "xvidgpu %s", version && version[0] ? version : "0");
  bs.put_start_code(0xB2);
  bs.put_bytes(reinterpret_cast<const unsigned char *>(id), std::strlen(id));
}

void write_vol(BitstreamWriter &bs, const Mpeg4VolConfig &vol) {
  const int profile_level = vol.profile_level ? vol.profile_level : 1;
  const int vo_ver_id = 1;
  /* 0xF0..0xFF = Advanced Simple. MediaInfo reads this + VOS byte. */
  const int vo_type = (profile_level >= 0xF0) ? 17 : 1;

  bs.put_start_code(0xB0);
  bs.put_byte((unsigned char)(profile_level & 0xFF));

  bs.put_start_code(0xB5);
  bs.put_bits(1, 1);          /* is_visual_object_identifier */
  bs.put_bits(4, vo_ver_id);
  bs.put_bits(3, 1);          /* priority */
  bs.put_bits(4, 1);          /* visual_object_type = video */
  bs.put_bits(1, 0);          /* video_signal_type = 0 */
  bs.mpeg4_stuffing();

  bs.put_start_code(0x00);    /* video_object_start_code */
  bs.put_start_code(0x20);    /* video_object_layer_start_code */

  bs.put_bits(1, 0);          /* random_accessible_vol */
  bs.put_bits(8, vo_type);
  bs.put_bits(1, 1);          /* is_object_layer_identifier */
  bs.put_bits(4, vo_ver_id);
  bs.put_bits(3, 1);          /* priority */
  bs.put_bits(4, 1);          /* aspect_ratio_info = 1:1 */
  bs.put_bits(1, 1);          /* vol_control_parameters */
  bs.put_bits(2, 1);          /* chroma_format = 4:2:0 */
  bs.put_bits(1, vol.low_delay ? 1u : 0u); /* 0 when B-VOPs are used */
  bs.put_bits(1, 0);          /* vbv_parameters */
  bs.put_bits(2, 0);          /* rectangular */
  bs.put_bits(1, 1);          /* marker */
  bs.put_bits(16, vol.time_increment_resolution & 0xFFFF);
  bs.put_bits(1, 1);          /* marker */
  if (vol.fixed_vop_time_increment) {
    bs.put_bits(1, 1);        /* fixed_vop_rate */
    const int n = mpeg4_time_increment_bits(vol.time_increment_resolution);
    bs.put_bits(n, vol.fixed_vop_time_increment);
  } else {
    bs.put_bits(1, 0);        /* fixed_vop_rate = 0 */
  }
  bs.put_bits(1, 1);          /* marker */
  bs.put_bits(13, vol.width & 0x1FFF);
  bs.put_bits(1, 1);          /* marker */
  bs.put_bits(13, vol.height & 0x1FFF);
  bs.put_bits(1, 1);          /* marker */
  bs.put_bits(1, 0);          /* progressive */
  bs.put_bits(1, 1);          /* obmc_disable */
  bs.put_bits(1, 0);          /* sprite_enable (1 bit, vo_ver_id==1) */
  bs.put_bits(1, 0);          /* not_8_bit */
  bs.put_bits(1, 0);          /* quant_type = H.263 */
  bs.put_bits(1, 1);          /* complexity_estimation_disable */
  bs.put_bits(1, 1);          /* resync_marker_disable */
  bs.put_bits(1, 0);          /* data_partitioning */
  bs.put_bits(1, 0);          /* scalability */
  bs.mpeg4_stuffing();
}

void write_vop_header(BitstreamWriter &bs, int coding_type,
                      unsigned int modulo_time_base, unsigned int vop_time_increment,
                      int time_increment_bits, int qscale, int fcode, int fcode_b) {
  if (time_increment_bits < 1) time_increment_bits = 1;
  if (time_increment_bits > 16) time_increment_bits = 16;
  if (qscale < 1) qscale = 1;
  if (qscale > 31) qscale = 31;
  if (fcode < 1) fcode = 1;
  if (fcode > 7) fcode = 7;
  if (fcode_b < 1) fcode_b = 1;
  if (fcode_b > 7) fcode_b = 7;

  bs.put_start_code(0xB6);
  bs.put_bits(2, coding_type & 3);
  while (modulo_time_base--)
    bs.put_bits(1, 1);
  bs.put_bits(1, 0);          /* end of modulo_time_base */
  bs.put_bits(1, 1);          /* marker */
  bs.put_bits(time_increment_bits, vop_time_increment & ((1u << time_increment_bits) - 1));
  bs.put_bits(1, 1);          /* marker */
  bs.put_bits(1, 1);          /* vop_coded */
  if (coding_type == 1)
    bs.put_bits(1, 0);        /* rounding_type */
  bs.put_bits(3, 0);          /* intra_dc_vlc_thr */
  bs.put_bits(5, (unsigned)qscale);
  if (coding_type != 0)
    bs.put_bits(3, (unsigned)fcode);
  if (coding_type == 2)
    bs.put_bits(3, (unsigned)fcode_b);
}

void write_mb_b_not_coded(BitstreamWriter &bs) {
  bs.put_bits(1, 1); /* modb1: not coded → direct, cbp=0, delta=0 */
}

void write_mb_b_coded(BitstreamWriter &bs, int mb_type, int cbp) {
  if (mb_type < 0) mb_type = 0;
  if (mb_type > 3) mb_type = 3;
  cbp &= 63;
  bs.put_bits(1, 0);                 /* modb1: coded */
  bs.put_bits(1, cbp ? 0 : 1);       /* modb2: 1 = no cbp */
  bs.put_bits(mb_type + 1, 1);       /* 1 / 01 / 001 / 0001 */
  if (cbp)
    bs.put_bits(6, (unsigned)cbp);
  if (cbp && mb_type)
    bs.put_bits(1, 0);               /* dquant=0 */
}

void write_mb_intra_header(BitstreamWriter &bs, int cbpc, int cbpy) {
  cbpc &= 3;
  cbpy &= 15;
  bs.put_bits(k_intra_MCBPC_bits[cbpc], k_intra_MCBPC_code[cbpc]);
  bs.put_bits(1, 0);          /* ac_pred_flag */
  bs.put_bits(k_cbpy_tab[cbpy][1], k_cbpy_tab[cbpy][0]);
}

void write_mb_skip(BitstreamWriter &bs) {
  bs.put_bits(1, 1);
}

// A skipped MB carries the previous quantizer. The two-bit delta is sent
// immediately after CBPY only for INTER_Q or INTRA_Q.
static void write_dquant(BitstreamWriter &bs, int delta) {
  if (delta)
    bs.put_bits(2, (delta > 0 ? 2 : 0) | (delta == 2 || delta == -2));
}

void write_mb_inter_header(BitstreamWriter &bs, int cbpc, int cbpy, int delta, bool four) {
  cbpc &= 3;
  cbpy &= 15;
  bs.put_bits(1, 0);          /* COD = coded */
  if (four) cbpc += 16;
  else if (delta) cbpc += 8;
  bs.put_bits(k_inter_MCBPC_bits[cbpc], k_inter_MCBPC_code[cbpc]);
  int cbpy_code = cbpy ^ 0xF;
  bs.put_bits(k_cbpy_tab[cbpy_code][1], k_cbpy_tab[cbpy_code][0]);
  write_dquant(bs, delta);
}

void write_mb_p_intra_header(BitstreamWriter &bs, int cbpc, int cbpy, int delta) {
  cbpc &= 3;
  cbpy &= 15;
  bs.put_bits(1, 0);          /* COD = coded */
  if (delta) cbpc += 8;
  bs.put_bits(k_inter_MCBPC_bits[4 + cbpc], k_inter_MCBPC_code[4 + cbpc]);
  bs.put_bits(1, 0);          /* ac_pred_flag */
  bs.put_bits(k_cbpy_tab[cbpy][1], k_cbpy_tab[cbpy][0]);
  write_dquant(bs, delta);
}

static int sign_extend(int val, int bits) {
  const int shift = 32 - bits;
  return (val << shift) >> shift;
}

static void write_one_mv(BitstreamWriter &bs, int val, int fcode) {
  /* H.263 / MPEG-4: VLC, then SIGN, then fcode-1 residual bits (ff_h263_encode_motion). */
  if (val == 0) {
    bs.put_bits(k_mvtab[0][1], k_mvtab[0][0]);
    return;
  }
  const int bit_size = fcode - 1;
  const int range = 1 << bit_size;
  val = sign_extend(val, 6 + bit_size);
  int sign = val < 0 ? 1 : 0;
  int aval = val < 0 ? -val : val;
  aval--;
  int code = (aval >> bit_size) + 1;
  int bits = aval & (range - 1);
  if (code > 32) code = 32;
  bs.put_bits(k_mvtab[code][1] + 1, (unsigned)((k_mvtab[code][0] << 1) | sign));
  if (bit_size)
    bs.put_bits(bit_size, (unsigned)bits);
}

void write_motion_vector(BitstreamWriter &bs, int mvd_x, int mvd_y, int fcode) {
  write_one_mv(bs, mvd_x, fcode);
  write_one_mv(bs, mvd_y, fcode);
}

static void write_dc(BitstreamWriter &bs, int level, int is_luma) {
  if (level > 255) level = 255;
  if (level < -255) level = -255;
  int size = 0;
  unsigned v = (unsigned)(level < 0 ? -level : level);
  while (v) {
    v >>= 1;
    size++;
  }
  if (size > 12) size = 12;
  const unsigned char (*tab)[2] = is_luma ? k_dc_lum : k_dc_chrom;
  bs.put_bits(tab[size][1], tab[size][0]);
  if (size > 0) {
    int l = level;
    if (l < 0)
      l = (-level) ^ ((1 << size) - 1);
    bs.put_bits(size, (unsigned)l);
  }
}

namespace {

constexpr int kLutLevels = 64;

/* [last][run][|level|] → VLC without the sign bit. len 0: needs escape mode 3. */
struct RlLut {
  uint32_t code[2][64][kLutLevels];
  uint8_t len[2][64][kLutLevels];
};

RlLut build_rl_lut(const uint16_t vlc[][2], const int8_t *runs, const int8_t *levels,
                   int last_start, int n) {
  RlLut t;
  std::memset(&t, 0, sizeof(t));
  int idx[2][64][kLutLevels];
  int max_level[2][64] = {};
  int max_run[2][kLutLevels] = {};
  std::memset(idx, -1, sizeof(idx));
  for (int i = 0; i < n; i++) {
    const int last = i >= last_start ? 1 : 0;
    const int run = runs[i], level = levels[i];
    idx[last][run][level] = i;
    max_level[last][run] = std::max(max_level[last][run], level);
    max_run[last][level] = std::max(max_run[last][level], run);
  }
  const uint32_t esc = vlc[n][0];
  const int esc_len = vlc[n][1];
  for (int last = 0; last < 2; last++) {
    for (int run = 0; run < 64; run++) {
      for (int level = 1; level < kLutLevels; level++) {
        int i = idx[last][run][level];
        if (i >= 0) {
          t.code[last][run][level] = vlc[i][0];
          t.len[last][run][level] = (uint8_t)vlc[i][1];
          continue;
        }
        /* Escape 1: level offset by LMAX(last, run). */
        const int level1 = level - max_level[last][run];
        if (level1 >= 1 && (i = idx[last][run][level1]) >= 0) {
          t.code[last][run][level] = (((esc << 1) | 0u) << vlc[i][1]) | vlc[i][0];
          t.len[last][run][level] = (uint8_t)(esc_len + 1 + vlc[i][1]);
          continue;
        }
        /* Escape 2: run offset by RMAX(last, level) + 1. */
        const int run1 = run - max_run[last][level] - 1;
        if (run1 >= 0 && (i = idx[last][run1][level]) >= 0) {
          t.code[last][run][level] = (((esc << 2) | 2u) << vlc[i][1]) | vlc[i][0];
          t.len[last][run][level] = (uint8_t)(esc_len + 2 + vlc[i][1]);
        }
      }
    }
  }
  return t;
}

}  // namespace

static void write_escape3(BitstreamWriter &bs, int last, int run, int level) {
  if (level > 2047) level = 2047;
  if (level < -2048) level = -2048;
  bs.put_bits(7, 3);
  bs.put_bits(2, 3);
  bs.put_bits(1, last ? 1 : 0);
  bs.put_bits(6, (unsigned)run & 63);
  bs.put_bits(1, 1);
  bs.put_sbits(12, level);
  bs.put_bits(1, 1);
}

static const RlLut &intra_lut() {
  static const RlLut t = build_rl_lut(k_intra_vlc, k_intra_run, k_intra_level, 67, 102);
  return t;
}

static const RlLut &inter_lut() {
  static const RlLut t = build_rl_lut(k_inter_vlc, k_inter_run, k_inter_level, 58, 102);
  return t;
}

static inline void write_runlevel(BitstreamWriter &bs, const RlLut &t, int run, int level,
                                  int last) {
  const int a = level < 0 ? -level : level;
  if (a < kLutLevels) {
    const int n = t.len[last][run][a];
    if (n) {
      bs.put_bits(n + 1, (t.code[last][run][a] << 1) | (level < 0 ? 1u : 0u));
      return;
    }
  }
  write_escape3(bs, last, run, level);
}

void mpeg4_copy_inter_rl_len(unsigned char *dst) {
  if (dst)
    std::memcpy(dst, inter_lut().len, 2 * 64 * 64);
}

int inter_rl_bits(int run, int level, int last) {
  const int a = level < 0 ? -level : level;
  if (a < kLutLevels) {
    const int n = inter_lut().len[last][run][a];
    if (n)
      return n + 1;
  }
  return 30;
}

static inline int ctz64(uint64_t m) {
#if defined(_MSC_VER)
  unsigned long i;
  _BitScanForward64(&i, m);
  return (int)i;
#else
  return __builtin_ctzll(m);
#endif
}

static inline int msb64(uint64_t m) {
#if defined(_MSC_VER)
  unsigned long i;
  _BitScanReverse64(&i, m);
  return (int)i;
#else
  return 63 - __builtin_clzll(m);
#endif
}

/* movemask byte -> 4 "coeff is nonzero" bits. Shorts: 2 mask bits per coeff. */
static const unsigned char kPackShort4[256] = {
#define P4(b) (unsigned char)((((b) & 3) != 3) | ((((b) >> 2) & 3) != 3 ? 2 : 0) | ((((b) >> 4) & 3) != 3 ? 4 : 0) | ((((b) >> 6) & 3) != 3 ? 8 : 0))
    P4(0), P4(1), P4(2), P4(3), P4(4), P4(5), P4(6), P4(7), P4(8), P4(9), P4(10), P4(11), P4(12), P4(13), P4(14), P4(15),
    P4(16), P4(17), P4(18), P4(19), P4(20), P4(21), P4(22), P4(23), P4(24), P4(25), P4(26), P4(27), P4(28), P4(29), P4(30), P4(31),
    P4(32), P4(33), P4(34), P4(35), P4(36), P4(37), P4(38), P4(39), P4(40), P4(41), P4(42), P4(43), P4(44), P4(45), P4(46), P4(47),
    P4(48), P4(49), P4(50), P4(51), P4(52), P4(53), P4(54), P4(55), P4(56), P4(57), P4(58), P4(59), P4(60), P4(61), P4(62), P4(63),
    P4(64), P4(65), P4(66), P4(67), P4(68), P4(69), P4(70), P4(71), P4(72), P4(73), P4(74), P4(75), P4(76), P4(77), P4(78), P4(79),
    P4(80), P4(81), P4(82), P4(83), P4(84), P4(85), P4(86), P4(87), P4(88), P4(89), P4(90), P4(91), P4(92), P4(93), P4(94), P4(95),
    P4(96), P4(97), P4(98), P4(99), P4(100), P4(101), P4(102), P4(103), P4(104), P4(105), P4(106), P4(107), P4(108), P4(109), P4(110), P4(111),
    P4(112), P4(113), P4(114), P4(115), P4(116), P4(117), P4(118), P4(119), P4(120), P4(121), P4(122), P4(123), P4(124), P4(125), P4(126), P4(127),
    P4(128), P4(129), P4(130), P4(131), P4(132), P4(133), P4(134), P4(135), P4(136), P4(137), P4(138), P4(139), P4(140), P4(141), P4(142), P4(143),
    P4(144), P4(145), P4(146), P4(147), P4(148), P4(149), P4(150), P4(151), P4(152), P4(153), P4(154), P4(155), P4(156), P4(157), P4(158), P4(159),
    P4(160), P4(161), P4(162), P4(163), P4(164), P4(165), P4(166), P4(167), P4(168), P4(169), P4(170), P4(171), P4(172), P4(173), P4(174), P4(175),
    P4(176), P4(177), P4(178), P4(179), P4(180), P4(181), P4(182), P4(183), P4(184), P4(185), P4(186), P4(187), P4(188), P4(189), P4(190), P4(191),
    P4(192), P4(193), P4(194), P4(195), P4(196), P4(197), P4(198), P4(199), P4(200), P4(201), P4(202), P4(203), P4(204), P4(205), P4(206), P4(207),
    P4(208), P4(209), P4(210), P4(211), P4(212), P4(213), P4(214), P4(215), P4(216), P4(217), P4(218), P4(219), P4(220), P4(221), P4(222), P4(223),
    P4(224), P4(225), P4(226), P4(227), P4(228), P4(229), P4(230), P4(231), P4(232), P4(233), P4(234), P4(235), P4(236), P4(237), P4(238), P4(239),
    P4(240), P4(241), P4(242), P4(243), P4(244), P4(245), P4(246), P4(247), P4(248), P4(249), P4(250), P4(251), P4(252), P4(253), P4(254), P4(255),
#undef P4
};

/* Ints: 4 mask bits per coeff, one byte covers two coeffs. */
static const unsigned char kPackInt2[256] = {
#define P2(b) (unsigned char)((((b) & 15) != 15) | ((((b) >> 4) & 15) != 15 ? 2 : 0))
    P2(0), P2(1), P2(2), P2(3), P2(4), P2(5), P2(6), P2(7), P2(8), P2(9), P2(10), P2(11), P2(12), P2(13), P2(14), P2(15),
    P2(16), P2(17), P2(18), P2(19), P2(20), P2(21), P2(22), P2(23), P2(24), P2(25), P2(26), P2(27), P2(28), P2(29), P2(30), P2(31),
    P2(32), P2(33), P2(34), P2(35), P2(36), P2(37), P2(38), P2(39), P2(40), P2(41), P2(42), P2(43), P2(44), P2(45), P2(46), P2(47),
    P2(48), P2(49), P2(50), P2(51), P2(52), P2(53), P2(54), P2(55), P2(56), P2(57), P2(58), P2(59), P2(60), P2(61), P2(62), P2(63),
    P2(64), P2(65), P2(66), P2(67), P2(68), P2(69), P2(70), P2(71), P2(72), P2(73), P2(74), P2(75), P2(76), P2(77), P2(78), P2(79),
    P2(80), P2(81), P2(82), P2(83), P2(84), P2(85), P2(86), P2(87), P2(88), P2(89), P2(90), P2(91), P2(92), P2(93), P2(94), P2(95),
    P2(96), P2(97), P2(98), P2(99), P2(100), P2(101), P2(102), P2(103), P2(104), P2(105), P2(106), P2(107), P2(108), P2(109), P2(110), P2(111),
    P2(112), P2(113), P2(114), P2(115), P2(116), P2(117), P2(118), P2(119), P2(120), P2(121), P2(122), P2(123), P2(124), P2(125), P2(126), P2(127),
    P2(128), P2(129), P2(130), P2(131), P2(132), P2(133), P2(134), P2(135), P2(136), P2(137), P2(138), P2(139), P2(140), P2(141), P2(142), P2(143),
    P2(144), P2(145), P2(146), P2(147), P2(148), P2(149), P2(150), P2(151), P2(152), P2(153), P2(154), P2(155), P2(156), P2(157), P2(158), P2(159),
    P2(160), P2(161), P2(162), P2(163), P2(164), P2(165), P2(166), P2(167), P2(168), P2(169), P2(170), P2(171), P2(172), P2(173), P2(174), P2(175),
    P2(176), P2(177), P2(178), P2(179), P2(180), P2(181), P2(182), P2(183), P2(184), P2(185), P2(186), P2(187), P2(188), P2(189), P2(190), P2(191),
    P2(192), P2(193), P2(194), P2(195), P2(196), P2(197), P2(198), P2(199), P2(200), P2(201), P2(202), P2(203), P2(204), P2(205), P2(206), P2(207),
    P2(208), P2(209), P2(210), P2(211), P2(212), P2(213), P2(214), P2(215), P2(216), P2(217), P2(218), P2(219), P2(220), P2(221), P2(222), P2(223),
    P2(224), P2(225), P2(226), P2(227), P2(228), P2(229), P2(230), P2(231), P2(232), P2(233), P2(234), P2(235), P2(236), P2(237), P2(238), P2(239),
    P2(240), P2(241), P2(242), P2(243), P2(244), P2(245), P2(246), P2(247), P2(248), P2(249), P2(250), P2(251), P2(252), P2(253), P2(254), P2(255),
#undef P2
};

struct ZzLut {
  uint64_t t[8][256];
  ZzLut() {
    int inv[64];
    for (int i = 0; i < 64; i++)
      inv[zigzag_8x8[i]] = i;
    for (int b = 0; b < 8; b++) {
      for (int v = 0; v < 256; v++) {
        uint64_t m = 0;
        for (int k = 0; k < 8; k++)
          if (v & (1 << k))
            m |= 1ull << inv[b * 8 + k];
        t[b][v] = m;
      }
    }
  }
};

static uint64_t zigzag_permute(uint64_t nz) {
  static const ZzLut lut;
  if (!nz)
    return 0;
  uint64_t m = 0;
  for (int b = 0; b < 8; b++)
    m |= lut.t[b][(nz >> (8 * b)) & 255];
  return m;
}

/* Bit i set = raster coefficient i is nonzero. */
static inline uint64_t raster_nz(const short *c) {
  const __m128i z = _mm_setzero_si128();
  uint64_t bits = 0;
  for (int i = 0; i < 64; i += 8) {
    const unsigned m =
        (unsigned)_mm_movemask_epi8(_mm_cmpeq_epi16(_mm_loadu_si128((const __m128i *)(c + i)), z));
    const unsigned nz = (unsigned)kPackShort4[m & 255] | ((unsigned)kPackShort4[m >> 8] << 4);
    bits |= (uint64_t)nz << i;
  }
  return bits;
}

static inline uint64_t raster_nz(const int *c) {
  const __m128i z = _mm_setzero_si128();
  uint64_t bits = 0;
  for (int i = 0; i < 64; i += 4) {
    const unsigned m =
        (unsigned)_mm_movemask_epi8(_mm_cmpeq_epi32(_mm_loadu_si128((const __m128i *)(c + i)), z));
    const unsigned nz = (unsigned)kPackInt2[m & 255] | ((unsigned)kPackInt2[m >> 8] << 2);
    bits |= (uint64_t)nz << i;
  }
  return bits;
}

template <typename T>
static inline uint64_t zz_mask_of(const T *coeffs) {
  return zigzag_permute(raster_nz(coeffs));
}

static inline uint64_t zz_mask(const int coeffs[64]) { return zz_mask_of(coeffs); }

/* m: nonzero positions from zz_mask(); prev: position before the first codable one. */
static int block_bits(const RlLut &t, const int coeffs[64], uint64_t m, int prev) {
  int bits = 0;
  while (m) {
    const int i = ctz64(m);
    m &= m - 1;
    const int level = coeffs[zigzag_8x8[i]];
    const int a = level < 0 ? -level : level;
    const int run = i - prev - 1, l = m ? 0 : 1;
    const int n = a < kLutLevels ? t.len[l][run][a] : 0;
    bits += n ? n + 1 : 30;
    prev = i;
  }
  return bits;
}

int inter_block_bits(const int coeffs[64]) {
  const uint64_t m = zz_mask(coeffs);
  return m ? block_bits(inter_lut(), coeffs, m, -1) : 0;
}

int intra_block_ac_bits(const int coeffs[64]) {
  const uint64_t m = zz_mask(coeffs) & ~1ull;
  return m ? block_bits(intra_lut(), coeffs, m, 0) : 0;
}

int dc_diff_bits(int diff, int is_luma) {
  unsigned v = (unsigned)std::min(std::abs(diff), 255);
  int size = 0;
  while (v) {
    v >>= 1;
    size++;
  }
  return (is_luma ? k_dc_lum : k_dc_chrom)[size][1] + size;
}

int p_inter_header_bits(int cbp) {
  return 1 + k_inter_MCBPC_bits[cbp & 3] + k_cbpy_tab[((cbp >> 2) & 15) ^ 15][1];
}

int p_intra_header_bits(int cbp) {
  return 2 + k_inter_MCBPC_bits[4 + (cbp & 3)] + k_cbpy_tab[(cbp >> 2) & 15][1];
}

int block_last_ac(const int coeffs[64]) {
  const uint64_t m = zz_mask(coeffs) & ~1ull;
  return m ? msb64(m) : 0;
}

int block_last_any(const int coeffs[64]) {
  const uint64_t m = zz_mask(coeffs);
  return m ? msb64(m) : -1;
}

template <typename T>
static void write_block_runs_of(BitstreamWriter &bs, const RlLut &t, const T *coeffs, uint64_t m,
                                int prev) {
  while (m) {
    const int i = ctz64(m);
    m &= m - 1;
    write_runlevel(bs, t, i - prev - 1, (int)coeffs[zigzag_8x8[i]], m ? 0 : 1);
    prev = i;
  }
}

static void write_block_runs(BitstreamWriter &bs, const RlLut &t, const int coeffs[64],
                             uint64_t m, int prev) {
  write_block_runs_of(bs, t, coeffs, m, prev);
}

void write_intra_block_coeffs(BitstreamWriter &bs, const int coeffs[64], int dc_diff, int is_luma) {
  write_dc(bs, dc_diff, is_luma);
  write_block_runs(bs, intra_lut(), coeffs, zz_mask(coeffs) & ~1ull, 0);
}

void write_inter_block_coeffs(BitstreamWriter &bs, const int coeffs[64]) {
  write_block_runs(bs, inter_lut(), coeffs, zz_mask(coeffs), -1);
}

void write_inter_block_coeffs(BitstreamWriter &bs, const short *coeffs) {
  write_block_runs_of(bs, inter_lut(), coeffs, zz_mask_of(coeffs), -1);
}

int mpeg4_pred_dc(int left, int top_left, int top) {
  if (std::abs(left - top_left) < std::abs(top_left - top))
    return top;
  return left;
}

int mpeg4_encode_dc_diff(int quant_dc, int pred_recon, int dc_scale) {
  const int pred_q = (pred_recon + (dc_scale >> 1)) / dc_scale;
  return quant_dc - pred_q;
}

}  // namespace xvidgpu
