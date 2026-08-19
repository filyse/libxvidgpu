/**
 * Bitstream test: encoded output should contain MPEG-4 start codes (0x00 0x00 0x01).
 */
#include "xvidgpu.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>

int main() {
  xvidgpu_params params = {};
  params.width = 64;
  params.height = 64;
  params.bitrate_kbps = 1500;
  params.fps_num = 25;
  params.fps_den = 1;

  xvidgpu_encoder *enc = xvidgpu_encoder_create(&params);
  if (!enc) {
    fprintf(stderr, "FAIL: encoder_create NULL\n");
    return 1;
  }

  std::vector<unsigned char> y_buf(64 * 64, 128);
  std::vector<unsigned char> uv_buf(32 * 32, 128);
  xvidgpu_frame frame = {};
  frame.y = y_buf.data();
  frame.u = uv_buf.data();
  frame.v = uv_buf.data();
  frame.stride_y = 64;
  frame.stride_u = 32;
  frame.stride_v = 32;

  xvidgpu_output out = {};
  int r = xvidgpu_encode(enc, &frame, &out);
  xvidgpu_encoder_destroy(enc);
  if (r != 0 || !out.data || out.size < 4) {
    fprintf(stderr, "FAIL: encode failed or empty output\n");
    return 1;
  }

  /* Look for start code 0x000001 */
  bool found = false;
  for (unsigned int i = 0; i + 3 <= out.size; i++) {
    if (out.data[i] == 0 && out.data[i+1] == 0 && out.data[i+2] == 1) {
      found = true;
      break;
    }
  }
  if (!found) {
    fprintf(stderr, "FAIL: no MPEG-4 start code (0x00 0x00 0x01) in output\n");
    return 1;
  }
  printf("OK: bitstream contains start codes, size %u\n", out.size);
  return 0;
}
