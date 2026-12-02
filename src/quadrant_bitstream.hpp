#ifndef XVIDGPU_QUADRANT_BITSTREAM_HPP
#define XVIDGPU_QUADRANT_BITSTREAM_HPP

#if defined(_MSC_VER) && !defined(__clang__)
#include <stdint.h>
#else
#include <cstdint>
#endif
#include <vector>

#if defined(_MSC_VER)
#define XVID_BIT_INLINE __forceinline
#else
#define XVID_BIT_INLINE inline
#endif

namespace xvidgpu {

/** Simple bitstream writer: put bits, byte align, buffer. */
class BitstreamWriter {
public:
  /* Inline: the VLC loop calls this once per code.
   * No self-recursion and no push_back loop here so MSVC inlines the shift+or fast path. */
  XVID_BIT_INLINE void put_bits(int n, unsigned int v) {
    if (n <= 0)
      return;
    if (n > 32) {
      put_zeros_slow(n - 32);
      n = 32;
    }
    if (acc_n_ == 0 && !buf_.empty() && bit_pos_ != 8)
      pull_slow();
    if (n < 32)
      v &= (1u << n) - 1u;
    acc_ = (acc_ << n) | v;
    acc_n_ += n;
    if (acc_n_ >= 32)
      spill32();
  }
  XVID_BIT_INLINE void put_bits1() { put_bits(1, 1); }
  XVID_BIT_INLINE void put_bits0() { put_bits(1, 0); }
  void byte_align();
  /** Ensure next bit is in a new byte (do not write into current last byte). */
  void start_new_byte();
  /** Write one bit into the LSB of the current byte (bit_pos must be 0). Used so the first VOL bit sits in the 0x20 start-code byte for ffmpeg. */
  void put_bit_in_lsb(unsigned int bit);
  /** Append start code 0x000001 + byte */
  void put_start_code(unsigned char code);
  void put_byte(unsigned char b);
  /** Append one byte without byte_align (for VOL alignment so first bit is at 96). */
  void push_byte(unsigned char b);
  void put_bytes(const unsigned char *data, size_t n);
  /** Write n bits as signed (two's complement, low n bits of value). */
  void put_sbits(int n, int value);
  /** ISO 14496-2 next_start_code stuffing: 0 followed by 1s to the byte boundary (0x7F if already aligned). */
  void mpeg4_stuffing();

  const unsigned char *data() const {
    commit();
    return buf_.data();
  }
  size_t size_bytes() const {
    commit();
    return buf_.size();
  }
  size_t bit_pos() const {
    commit();
    return bit_pos_;
  }
  /** Total bits written (for comparison with ffmpeg get_bits_count). */
  size_t bits_written() const {
    commit();
    if (buf_.empty()) return 0;
    return (buf_.size() - 1) * 8 + bit_pos_;
  }
  void reset() {
    buf_.clear();
    buf_.reserve(1 << 20);
    bit_pos_ = 0;
    acc_ = 0;
    acc_n_ = 0;
  }
  /** Empty, keeping the capacity. */
  void clear() {
    buf_.clear();
    bit_pos_ = 0;
    acc_ = 0;
    acc_n_ = 0;
  }
  /** Append the bits of o (written with put_bits only) at the current bit position. */
  void append(const BitstreamWriter &o);

  /** Position to come back to with rewind() (re-encode a VOP at another quant). */
  struct Mark {
    size_t bytes, bit_pos;
    unsigned char last;
  };
  Mark mark() const {
    commit();
    return {buf_.size(), bit_pos_, buf_.empty() ? (unsigned char)0 : buf_.back()};
  }
  void rewind(const Mark &m) {
    acc_ = 0;
    acc_n_ = 0;
    buf_.resize(m.bytes);
    if (!buf_.empty()) buf_.back() = m.last;
    bit_pos_ = m.bit_pos;
  }

private:
  /* Materialise the register into the same trailing-byte layout as the old writer. */
  void commit() const {
    if (acc_n_ <= 0)
      return;
    while (acc_n_ >= 8) {
      acc_n_ -= 8;
      buf_.push_back((unsigned char)(acc_ >> acc_n_));
    }
    if (acc_n_ > 0) {
      buf_.push_back((unsigned char)(acc_ << (8 - acc_n_)));
      bit_pos_ = (size_t)acc_n_;
    } else {
      bit_pos_ = buf_.empty() ? 0 : 8;
    }
    acc_ = 0;
    acc_n_ = 0;
  }
  /* Continue a byte that commit() or byte_align() left in the buffer. */
  void pull_slow();
  void spill32();
  void put_zeros_slow(int k);

  mutable std::vector<unsigned char> buf_;
  mutable size_t bit_pos_ = 0; /* next bit index in current byte; 8 = byte is closed */
  mutable uint64_t acc_ = 0;
  mutable int acc_n_ = 0;
};

}  // namespace xvidgpu

#endif
