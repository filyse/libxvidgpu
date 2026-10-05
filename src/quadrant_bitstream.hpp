#ifndef XVIDGPU_QUADRANT_BITSTREAM_HPP
#define XVIDGPU_QUADRANT_BITSTREAM_HPP

#if defined(_MSC_VER) && !defined(__clang__)
#include <stdint.h>
#else
#include <cstdint>
#endif
#include <vector>

namespace xvidgpu {

/** Simple bitstream writer: put bits, byte align, buffer. */
class BitstreamWriter {
public:
  void put_bits(int n, unsigned int v);
  void put_bits1();
  void put_bits0();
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

  const unsigned char *data() const { return buf_.data(); }
  size_t size_bytes() const { return buf_.size(); }
  size_t bit_pos() const { return bit_pos_; }
  /** Total bits written (for comparison with ffmpeg get_bits_count). */
  size_t bits_written() const {
    if (buf_.empty()) return 0;
    return (buf_.size() - 1) * 8 + bit_pos_;
  }
  void reset() { buf_.clear(); bit_pos_ = 0; }

  /** Position to come back to with rewind() (re-encode a VOP at another quant). */
  struct Mark {
    size_t bytes, bit_pos;
    unsigned char last;
  };
  Mark mark() const { return {buf_.size(), bit_pos_, buf_.empty() ? (unsigned char)0 : buf_.back()}; }
  void rewind(const Mark &m) {
    buf_.resize(m.bytes);
    if (!buf_.empty()) buf_.back() = m.last;
    bit_pos_ = m.bit_pos;
  }

private:
  std::vector<unsigned char> buf_;
  size_t bit_pos_ = 0;  /* next bit index in current byte */
};

}  // namespace xvidgpu

#endif
