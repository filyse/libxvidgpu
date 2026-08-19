/**
 * Minimal test runner: create/destroy encoder, encode stub frame.
 */
#include "xvidgpu.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

int main() {
  xvidgpu_params params = {};
  params.width = 720;
  params.height = 400;
  params.bitrate_kbps = 1500;
  params.fps_num = 25;
  params.fps_den = 1;

  xvidgpu_encoder *enc = xvidgpu_encoder_create(&params);
  if (!enc) {
    fprintf(stderr, "FAIL: xvidgpu_encoder_create returned NULL\n");
    return 1;
  }

  /* Minimal frame: 720x400, I420. Null planes = black; encoder still produces bitstream. */
  std::vector<unsigned char> y_buf(720 * 400, 128);
  std::vector<unsigned char> uv_buf(360 * 200, 128);
  xvidgpu_frame frame = {};
  frame.y = y_buf.data();
  frame.u = uv_buf.data();
  frame.v = uv_buf.data();
  frame.stride_y = 720;
  frame.stride_u = 360;
  frame.stride_v = 360;

  xvidgpu_output out = {};
  int r = xvidgpu_encode(enc, &frame, &out);
  if (r != 0) {
    fprintf(stderr, "FAIL: xvidgpu_encode returned %d\n", r);
    xvidgpu_encoder_destroy(enc);
    return 1;
  }
  if (out.size == 0) {
    fprintf(stderr, "FAIL: expected non-zero output size\n");
    xvidgpu_encoder_destroy(enc);
    return 1;
  }
  if (!out.data || !out.keyframe) {
    fprintf(stderr, "FAIL: expected keyframe output\n");
    xvidgpu_encoder_destroy(enc);
    return 1;
  }

  const unsigned int nbytes = out.size;
  xvidgpu_flush(enc, &out);
  xvidgpu_encoder_destroy(enc);

  printf("OK: libxvidgpu tests passed (encode 720x400, output %u bytes)\n", nbytes);
  return 0;
}
