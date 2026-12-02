#include "quadrant_bitstream.hpp"
#include <algorithm>
#include <cassert>
#include <cstdint>

namespace xvidgpu {

void BitstreamWriter::pull_slow() {
  if (acc_n_ != 0 || buf_.empty() || bit_pos_ == 8)
    return;
  if (bit_pos_ == 0) {
    buf_.pop_back();
    bit_pos_ = buf_.empty() ? 0 : 8;
    return;
  }
  const int nbits = (int)bit_pos_;
  acc_ = (uint64_t)buf_.back() >> (8 - nbits);
  acc_n_ = nbits;
  buf_.pop_back();
  bit_pos_ = buf_.empty() ? 0 : 8;
}

void BitstreamWriter::spill32() {
  do {
    acc_n_ -= 32;
    const unsigned w = (unsigned)(acc_ >> acc_n_);
    acc_ &= acc_n_ ? ((1ull << acc_n_) - 1ull) : 0ull;
    const size_t pos = buf_.size();
    buf_.resize(pos + 4);
    unsigned char *d = buf_.data() + pos;
    d[0] = (unsigned char)(w >> 24);
    d[1] = (unsigned char)(w >> 16);
    d[2] = (unsigned char)(w >> 8);
    d[3] = (unsigned char)w;
  } while (acc_n_ >= 32);
  /* An exact multiple of 8 bits closes the last byte. bit_pos 0 would make the
   * next pull_slow() drop that byte. */
  if (acc_n_ == 0 && !buf_.empty())
    bit_pos_ = 8;
}

void BitstreamWriter::put_zeros_slow(int k) {
  while (k > 0) {
    const int step = k > 32 ? 32 : k;
    put_bits(step, 0);
    k -= step;
  }
}

void BitstreamWriter::byte_align() {
  commit();
  /* When bit_pos_ == 8 we are already at byte boundary (past last byte); do not push padding. */
  if (bit_pos_ != 0) {
    if (bit_pos_ != 8)
      buf_.push_back(0);
    bit_pos_ = 0;
  }
}

void BitstreamWriter::start_new_byte() {
  commit();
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
  commit();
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
  commit();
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

void BitstreamWriter::append(const BitstreamWriter &o) {
  commit();
  o.commit();
  if (o.buf_.empty())
    return;
  const bool aligned = buf_.empty() || bit_pos_ == 8;
  if (aligned) {
    const unsigned char *p = o.buf_.data();
    const size_t full = o.buf_.size() - 1;
    buf_.insert(buf_.end(), p, p + full);
    const int tail = o.bit_pos_ == 0 ? 8 : (int)o.bit_pos_;
    if (tail == 8) {
      buf_.push_back(p[full]);
      bit_pos_ = 8;
    } else {
      buf_.push_back((unsigned char)((p[full] >> (8 - tail)) << (8 - tail)));
      bit_pos_ = (size_t)tail;
    }
    return;
  }
  const unsigned char *p = o.buf_.data();
  const size_t full = o.buf_.size() - 1;
  const int tail = o.bit_pos_ == 0 ? 8 : (int)o.bit_pos_;
  const int shift = (int)bit_pos_;
  unsigned char carry = buf_.back();
  buf_.pop_back();
  buf_.reserve(buf_.size() + full + 2);
  for (size_t i = 0; i < full; i++) {
    buf_.push_back((unsigned char)(carry | (p[i] >> shift)));
    carry = (unsigned char)(p[i] << (8 - shift));
  }
  const unsigned bits = (unsigned)p[full] >> (8 - tail);
  const int room = 8 - shift;
  if (tail < room) {
    buf_.push_back((unsigned char)(carry | (bits << (room - tail))));
    bit_pos_ = (size_t)(shift + tail);
  } else if (tail == room) {
    buf_.push_back((unsigned char)(carry | bits));
    bit_pos_ = 8;
  } else {
    buf_.push_back((unsigned char)(carry | (bits >> (tail - room))));
    const int left = tail - room;
    buf_.push_back((unsigned char)(bits << (8 - left)));
    bit_pos_ = (size_t)left;
  }
}

void BitstreamWriter::mpeg4_stuffing() {
  int length = 8 - (int)(bits_written() & 7);
  if (length <= 0) length = 8;
  put_bits(length, (1u << (length - 1)) - 1u);
}

}  // namespace xvidgpu
