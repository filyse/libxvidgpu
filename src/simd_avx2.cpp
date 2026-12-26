/* AVX2 of the averaged half-pel SAD used by bi-directional B candidates.
 * Compiled with /arch:AVX2. Every other file stays SSE2 and calls in only after
 * CPUID, so an older CPU keeps the SSE loop. Rounding matches hp_row16 / avg4. */
#include <cstddef>
#include <immintrin.h>

namespace xvidgpu {

namespace {

__m128i avg4_epu8(__m128i a, __m128i b, __m128i c, __m128i d) {
  const __m128i z = _mm_setzero_si128();
  const __m128i two = _mm_set1_epi16(2);
  __m128i lo = _mm_add_epi16(_mm_unpacklo_epi8(a, z), _mm_unpacklo_epi8(b, z));
  lo = _mm_add_epi16(lo, _mm_unpacklo_epi8(c, z));
  lo = _mm_add_epi16(lo, _mm_unpacklo_epi8(d, z));
  lo = _mm_srli_epi16(_mm_add_epi16(lo, two), 2);
  __m128i hi = _mm_add_epi16(_mm_unpackhi_epi8(a, z), _mm_unpackhi_epi8(b, z));
  hi = _mm_add_epi16(hi, _mm_unpackhi_epi8(c, z));
  hi = _mm_add_epi16(hi, _mm_unpackhi_epi8(d, z));
  hi = _mm_srli_epi16(_mm_add_epi16(hi, two), 2);
  return _mm_packus_epi16(lo, hi);
}

__m128i hp_row16(const unsigned char *src, int stride, int x, int y, int hx, int hy) {
  const unsigned char *s0 = src + (size_t)y * stride + x;
  if (!hx && !hy)
    return _mm_loadu_si128((const __m128i *)s0);
  if (hx && !hy)
    return _mm_avg_epu8(_mm_loadu_si128((const __m128i *)s0),
                        _mm_loadu_si128((const __m128i *)(s0 + 1)));
  if (!hx && hy)
    return _mm_avg_epu8(_mm_loadu_si128((const __m128i *)s0),
                        _mm_loadu_si128((const __m128i *)(s0 + stride)));
  return avg4_epu8(_mm_loadu_si128((const __m128i *)s0),
                   _mm_loadu_si128((const __m128i *)(s0 + 1)),
                   _mm_loadu_si128((const __m128i *)(s0 + stride)),
                   _mm_loadu_si128((const __m128i *)(s0 + stride + 1)));
}

} // namespace

int sad_avg16_avx2(const unsigned char *cur, int cstride, const unsigned char *fy,
                   const unsigned char *by, int stride, int fx, int fy0, int fhx, int fhy,
                   int bx, int by0, int bhx, int bhy) {
  __m256i acc = _mm256_setzero_si256();
  for (int row = 0; row < 16; row += 2) {
    const __m128i avg0 = _mm_avg_epu8(hp_row16(fy, stride, fx, fy0 + row, fhx, fhy),
                                      hp_row16(by, stride, bx, by0 + row, bhx, bhy));
    const __m128i pc0 = _mm_loadu_si128((const __m128i *)(cur + (size_t)row * cstride));
    const __m128i avg1 = _mm_avg_epu8(hp_row16(fy, stride, fx, fy0 + row + 1, fhx, fhy),
                                      hp_row16(by, stride, bx, by0 + row + 1, bhx, bhy));
    const __m128i pc1 = _mm_loadu_si128((const __m128i *)(cur + (size_t)(row + 1) * cstride));
    acc = _mm256_add_epi64(acc, _mm256_sad_epu8(_mm256_set_m128i(pc1, pc0),
                                               _mm256_set_m128i(avg1, avg0)));
  }
  return (int)_mm256_extract_epi64(acc, 0) + (int)_mm256_extract_epi64(acc, 1) +
         (int)_mm256_extract_epi64(acc, 2) + (int)_mm256_extract_epi64(acc, 3);
}

} // namespace xvidgpu
