/* Diagnostic I-VOP parser: walk our bitstream with ffmpeg-like checks. */
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>

struct BitReader {
  const unsigned char *p;
  size_t n, bit;
  explicit BitReader(const unsigned char *d, size_t sz) : p(d), n(sz), bit(0) {}
  size_t bits() const { return bit; }
  int left() const { return (int)(n * 8 - bit); }
  unsigned show(int k) const {
    if (k <= 0) return 0;
    unsigned v = 0;
    size_t b = bit;
    for (int i = 0; i < k; i++) {
      if (b / 8 >= n) return v << (k - i);
      v = (v << 1) | ((p[b / 8] >> (7 - (b % 8))) & 1);
      b++;
    }
    return v;
  }
  unsigned get(int k) {
    unsigned v = show(k);
    bit += (size_t)k;
    return v;
  }
  int get_s(int k) {
    unsigned v = get(k);
    if (k <= 0) return 0;
    if (v & (1u << (k - 1)))
      return (int)v - (1 << k);
    return (int)v;
  }
};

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
static const unsigned char k_cbpy_tab[16][2] = {
  { 3, 4 }, { 5, 5 }, { 4, 5 }, { 9, 4 }, { 3, 5 }, { 7, 4 }, { 2, 6 },
  { 11, 4 }, { 2, 5 }, { 3, 6 }, { 5, 4 }, { 10, 4 }, { 4, 4 }, { 8, 4 },
  { 6, 4 }, { 3, 2 }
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
  1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
};

static int match_vlc(BitReader &br, const unsigned char *codes, const unsigned char *bits, int n) {
  for (int len = 1; len <= 16; len++) {
    if (br.left() < len) break;
    unsigned v = br.show(len);
    for (int i = 0; i < n; i++) {
      if (bits[i] == len && codes[i] == v) {
        br.get(len);
        return i;
      }
    }
  }
  return -1;
}

static int match_cbpy(BitReader &br) {
  for (int len = 2; len <= 6; len++) {
    unsigned v = br.show(len);
    for (int i = 0; i < 16; i++) {
      if (k_cbpy_tab[i][1] == len && k_cbpy_tab[i][0] == v) {
        br.get(len);
        return i;
      }
    }
  }
  return -1;
}

static int read_dc(BitReader &br, int is_luma, int *err) {
  const unsigned char (*tab)[2] = is_luma ? k_dc_lum : k_dc_chrom;
  int size = -1;
  for (int s = 0; s < 13; s++) {
    int len = tab[s][1];
    if (br.left() >= len && br.show(len) == tab[s][0]) {
      br.get(len);
      size = s;
      break;
    }
  }
  if (size < 0) {
    *err = 1;
    return 0;
  }
  if (size == 0) return 0;
  unsigned bits = br.get(size);
  int level;
  if (bits & (1u << (size - 1)))
    level = (int)bits;
  else
    level = (int)bits - (int)((1u << size) - 1);
  if (size > 8)
    (void)br.get(1);
  return level;
}

static int read_intra_ac(BitReader &br, const char **why) {
  int i = 0;
  for (;;) {
    if (br.left() < 2) {
      *why = "ac_eof";
      return -1;
    }
    /* escape 0000011 */
    if (br.left() >= 7 && br.show(7) == 3) {
      br.get(7);
      int type = (int)br.get(2);
      if (type != 3) {
        *why = "esc_not_type3";
        return -1;
      }
      int last = (int)br.get(1);
      int run = (int)br.get(6);
      if (br.get(1) != 1) {
        *why = "esc_marker1";
        return -1;
      }
      br.get_s(12);
      if (br.get(1) != 1) {
        *why = "esc_marker2";
        return -1;
      }
      i += run + 1;
      if (i > 63) {
        *why = "esc_i>63";
        return -1;
      }
      if (last) return 0;
      continue;
    }
    int idx = -1;
    for (int len = 2; len <= 12; len++) {
      if (br.left() < len) break;
      unsigned v = br.show(len);
      for (int k = 0; k < 102; k++) {
        if (k_intra_vlc[k][1] == (uint16_t)len && k_intra_vlc[k][0] == v) {
          idx = k;
          br.get(len);
          break;
        }
      }
      if (idx >= 0) break;
    }
    if (idx < 0) {
      *why = "ac_vlc";
      return -1;
    }
    br.get(1); /* sign */
    int last = idx >= 67;
    int run = k_intra_run[idx];
    i += run + 1;
    if (i > 63) {
      *why = "vlc_i>63";
      return -1;
    }
    if (last) return 0;
  }
}

static void skip_to_sc(BitReader &br) {
  while (br.left() >= 32) {
    if (br.show(24) == 1) return;
    br.get(1);
  }
}

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: diag_ivop file.m4v\n");
    return 1;
  }
  FILE *f = std::fopen(argv[1], "rb");
  if (!f) return 2;
  std::fseek(f, 0, SEEK_END);
  long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  std::vector<unsigned char> buf((size_t)sz);
  std::fread(buf.data(), 1, (size_t)sz, f);
  std::fclose(f);

  BitReader br(buf.data(), buf.size());
  int w = 0, h = 0, q = 8, tbits = 5;
  /* scan start codes */
  auto find_sc = [&](unsigned code) -> int {
    while (br.left() >= 32) {
      if (br.show(32) == (0x00000100u | code)) {
        br.get(32);
        return 1;
      }
      br.get(8);
    }
    return 0;
  };
  /* crude: find VOL 0x20 after VO */
  while (br.left() >= 32) {
    if (br.show(24) == 1) {
      br.get(24);
      unsigned c = br.get(8);
      if (c == 0x20) {
        br.get(1);
        br.get(8);
        int id = (int)br.get(1);
        if (id) { br.get(4); br.get(3); }
        br.get(4);
        int ctrl = (int)br.get(1);
        if (ctrl) { br.get(2); br.get(1); br.get(1); }
        br.get(2);
        br.get(1);
        unsigned tir = br.get(16);
        br.get(1);
        int fixed = (int)br.get(1);
        (void)fixed;
        br.get(1);
        w = (int)br.get(13);
        br.get(1);
        h = (int)br.get(13);
        br.get(1);
        tbits = 0;
        unsigned v = tir ? tir - 1 : 0;
        while (v) { tbits++; v >>= 1; }
        if (tbits < 1) tbits = 1;
        std::printf("VOL %dx%d tir=%u tbits=%d\n", w, h, tir, tbits);
        break;
      }
    } else {
      br.get(8);
    }
  }
  /* find VOP */
  while (br.left() >= 32) {
    if (br.show(32) == 0x000001B6) {
      br.get(32);
      break;
    }
    br.get(1);
  }
  int ctype = (int)br.get(2);
  while (br.get(1) == 1) {}
  br.get(1);
  br.get(tbits);
  br.get(1);
  int coded = (int)br.get(1);
  if (ctype == 1) br.get(1);
  br.get(3);
  q = (int)br.get(5);
  if (ctype != 0) br.get(3);
  std::printf("VOP type=%d coded=%d q=%d bit=%zu\n", ctype, coded, q, br.bits());

  if (w < 16 || h < 16) {
    std::printf("bad vol\n");
    return 3;
  }
  const int mbw = w / 16, mbh = h / 16, nmb = mbw * mbh;
  const uint16_t resync_prefix[8] = { 0x7F00, 0x7E00, 0x7C00, 0x7800, 0x7000, 0x6000, 0x4000, 0x0000 };

  for (int mb = 0; mb < nmb; mb++) {
    unsigned peek16 = br.left() >= 16 ? br.show(16) : 0;
    int align = (int)(br.bits() & 7);
    int stuffing_eat = (peek16 <= 0xFF && (peek16 >> 7) == 1);
    int resync_look = (peek16 == resync_prefix[align]);
    if (stuffing_eat || resync_look || mb == 278 || mb == 279 || mb == 9 || mb == 8) {
      std::printf("mb=%d align=%d peek16=0x%04X eat=%d resync=%d bits=%zu\n",
                  mb, align, peek16, stuffing_eat, resync_look, br.bits());
    }

    int cbpc = match_vlc(br, k_intra_MCBPC_code, k_intra_MCBPC_bits, 9);
    if (cbpc < 0) {
      std::printf("FAIL mb=%d MCBPC bits=%zu peek=0x%04X\n", mb, br.bits(), peek16);
      return 4;
    }
    if (cbpc == 8) { mb--; continue; } /* stuffing */
    if (cbpc >= 4) cbpc -= 4;
    int ac_pred = (int)br.get(1);
    int cbpy = match_cbpy(br);
    if (cbpy < 0) {
      std::printf("FAIL mb=%d CBPY bits=%zu\n", mb, br.bits());
      return 5;
    }
    int cbp = (cbpy << 2) | (cbpc & 3);
    for (int b = 0; b < 6; b++) {
      int err = 0;
      read_dc(br, b < 4, &err);
      if (err) {
        std::printf("FAIL mb=%d blk=%d DC bits=%zu\n", mb, b, br.bits());
        return 6;
      }
      if ((cbp >> (5 - b)) & 1) {
        const char *why = "";
        if (read_intra_ac(br, &why) < 0) {
          std::printf("FAIL mb=%d blk=%d AC %s bits=%zu cbp=%d ac_pred=%d\n",
                      mb, b, why, br.bits(), cbp, ac_pred);
          return 7;
        }
      }
    }
    /* ffmpeg mpeg4_is_resync() for I-VOP: may skip padding-looking bits. */
    if (br.left() >= 16) {
      unsigned v = br.show(16);
      int skipped = 0;
      while (v <= 0xFF && (v >> 7) == 1 && br.left() >= 9) {
        br.get(9);
        skipped += 9;
        v = br.left() >= 16 ? br.show(16) : 0;
      }
      if (skipped)
        std::printf("ffmpeg-skip after mb=%d ate %d bits now_peek=0x%04X bits=%zu\n",
                    mb, skipped, v, br.bits());
      const uint16_t pref = resync_prefix[(int)(br.bits() & 7)];
      if (br.left() >= 16 && br.show(16) == pref)
        std::printf("resync-prefix after mb=%d align=%zu peek=0x%04X\n",
                    mb, br.bits() & 7, br.show(16));
    }
  }
  std::printf("PARSE OK %d MBs leftover_bits=%d\n", nmb, br.left());
  return 0;
}
