/**
 * Unit test: 8x8 DCT forward then inverse should recover input (within rounding).
 */
#include "dct_8x8.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>

int main() {
  float block[64];
  for (int i = 0; i < 64; i++)
    block[i] = (float)((i * 7) % 256 - 128);

  float orig[64];
  for (int i = 0; i < 64; i++) orig[i] = block[i];

  xvidgpu::dct_8x8_fwd(block);
  xvidgpu::dct_8x8_inv(block);

  float max_err = 0;
  for (int i = 0; i < 64; i++) {
    float e = std::fabs(block[i] - orig[i]);
    if (e > max_err) max_err = e;
  }
  if (max_err > 1.0f) {
    fprintf(stderr, "FAIL: DCT round-trip max error %f\n", max_err);
    return 1;
  }
  printf("OK: DCT round-trip max error %f\n", max_err);
  return 0;
}
