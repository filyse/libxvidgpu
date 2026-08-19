#include "quadrant_bitstream.hpp"
#include <algorithm>
#include <cassert>

namespace xvidgpu {

void BitstreamWriter::put_bits(int n, unsigned int v) {
  assert(n >= 0 && n <= 32);
  while (n > 0) {
    if (buf_.empty() || bit_pos_ == 8) {
      buf_.push_back(0);
      bit_pos_ = 0;
    }
    int take = std::min(n, 8 - (int)bit_pos_);
    unsigned int mask = (1u << take) - 1;
    buf_.back() |= ((v >> (n - take)) & mask) << (8 - (int)bit_pos_ - take);
    bit_pos_ += take;
    n -= take;
  }
}

void BitstreamWriter::put_bits1() { put_bits(1, 1); }
void BitstreamWriter::put_bits0() { put_bits(1, 0); }

void BitstreamWriter::byte_align() {
  /* When bit_pos_ == 8 we are already at byte boundary (past last byte); do not push padding. */
  if (bit_pos_ != 0) {
    if (bit_pos_ != 8)
      buf_.push_back(0);
    bit_pos_ = 0;
  }
}

void BitstreamWriter::start_new_byte() {
  /* When bit_pos_ == 8 we are already at byte boundary; do not push (same as byte_align). */
  if (bit_pos_ != 0) {
    if (bit_pos_ != 8)
      buf_.push_back(0);
    bit_pos_ = 0;
  } else if (!buf_.empty()) {
    buf_.push_back(0);
  }
}

void BitstreamWriter::put_bit_in_lsb(unsigned int bit) {
  if (buf_.empty()) return;
  buf_.back() = (unsigned char)((buf_.back() & 0xFE) | (bit & 1));
  bit_pos_ = 8;
}

void BitstreamWriter::put_start_code(unsigned char code) {
  byte_align();
  put_byte(0);
  put_byte(0);
  put_byte(1);
  put_byte(code);
}

void BitstreamWriter::put_byte(unsigned char b) {
  byte_align();
  buf_.push_back(b);
  bit_pos_ = 8;  /* next put_bits must start a new byte, not write into this one */
}

void BitstreamWriter::push_byte(unsigned char b) {
  buf_.push_back(b);
}

void BitstreamWriter::put_bytes(const unsigned char *data, size_t n) {
  byte_align();
  for (size_t i = 0; i < n; i++) buf_.push_back(data[i]);
  bit_pos_ = 8;  /* next put_bits must start a new byte */
}

void BitstreamWriter::put_sbits(int n, int value) {
  unsigned int mask = (1u << n) - 1;
  put_bits(n, (unsigned int)value & mask);
}

void BitstreamWriter::mpeg4_stuffing() {
  int length = 8 - (int)(bits_written() & 7);
  if (length <= 0) length = 8;
  put_bits(length, (1u << (length - 1)) - 1u);
}

}  // namespace xvidgpu
