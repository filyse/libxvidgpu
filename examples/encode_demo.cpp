/**
 * Example: encode several frames to a file.
 * Run: encode_demo.exe [output_file] [num_frames]
 * Playback (ffmpeg in PATH): ffmpeg -f m4v -i encoded.bin -c copy out.mp4 && ffplay out.mp4
 */
#include "xvidgpu.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>

int main(int argc, char **argv) {
  const char *out_path = (argc > 1) ? argv[1] : "encoded.bin";
  int num_frames = (argc > 2) ? atoi(argv[2]) : 25;
  unsigned bitrate = (argc > 3) ? (unsigned)atoi(argv[3]) : 1500u;
  if (num_frames < 1) num_frames = 25;
  if (bitrate < 1) bitrate = 1500;

  fprintf(stdout, "libxvidgpu %s\n", xvidgpu_version());

  const unsigned int w = 720, h = 400;
  xvidgpu_params params = {};
  params.width = w;
  params.height = h;
  params.bitrate_kbps = bitrate;
  params.fps_num = 25;
  params.fps_den = 1;

  xvidgpu_encoder *enc = xvidgpu_encoder_create(&params);
  if (!enc) {
    fprintf(stderr, "Error: failed to create encoder.\n");
    return 1;
  }

  std::vector<unsigned char> y_buf(w * h);
  std::vector<unsigned char> uv_buf((w / 2) * (h / 2));

  FILE *fp = fopen(out_path, "wb");
  if (!fp) {
    fprintf(stderr, "Error: cannot open file %s\n", out_path);
    xvidgpu_encoder_destroy(enc);
    return 1;
  }

  unsigned int total_bytes = 0;
  for (int i = 0; i < num_frames; i++) {
    /* Простой паттерн: градиент по кадрам (для наглядности) */
    for (size_t j = 0; j < y_buf.size(); j++)
      y_buf[j] = (unsigned char)((i * 3 + (j % 256)) % 256);
    for (size_t j = 0; j < uv_buf.size(); j++)
      uv_buf[j] = 128;

    xvidgpu_frame frame = {};
    frame.y = y_buf.data();
    frame.u = uv_buf.data();
    frame.v = uv_buf.data();
    frame.stride_y = (int)w;
    frame.stride_u = (int)(w / 2);
    frame.stride_v = (int)(w / 2);

    xvidgpu_output out = {};
    int r = xvidgpu_encode(enc, &frame, &out);
    if (r != 0) {
      fprintf(stderr, "Error encoding frame %d\n", i);
      break;
    }
    if (out.size > 0 && out.data) {
      size_t n = fwrite(out.data, 1, out.size, fp);
      if (n != out.size) {
        fprintf(stderr, "Error writing to file\n");
        break;
      }
      total_bytes += (unsigned int)out.size;
      if (i % 10 == 0 || i == num_frames - 1)
        printf("  Frame %d: %u bytes (keyframe=%d)\n", i, out.size, out.keyframe);
      /* Optional: dump first 24 bytes for ffmpeg "Marker at 113" debugging */
      if (i == 0 && std::getenv("XVIDGPU_DEBUG_STREAM_HEAD")) {
        const size_t head = (out.size < 24) ? out.size : 24u;
        FILE *dh = std::fopen("stream_head.bin", "wb");
        if (dh) {
          std::fwrite(out.data, 1, head, dh);
          std::fclose(dh);
        }
        if (out.size >= 16) {
          unsigned char b14 = out.data[14];
          int bit112 = (b14 >> 7) & 1, bit113 = (b14 >> 6) & 1;
          fprintf(stderr, "[XVIDGPU_DEBUG_STREAM_HEAD] First %zu bytes -> stream_head.bin; byte14=0x%02X bit112=%d bit113=%d (ffmpeg expects marker at 113 -> bit113=1)\n",
                  head, b14, bit112, bit113);
        }
      }
    }
  }

  for (;;) {
    xvidgpu_output tail = {};
    if (xvidgpu_flush(enc, &tail) != 0 || !tail.data || !tail.size)
      break;
    fwrite(tail.data, 1, tail.size, fp);
    total_bytes += (unsigned int)tail.size;
  }
  xvidgpu_encoder_destroy(enc);
  fclose(fp);

  printf("\nDone: %u frames, %u bytes -> %s\n", (unsigned)num_frames, total_bytes, out_path);
  printf("Mux to MP4: ffmpeg -f m4v -i %s -c copy out.mp4\n", out_path);
  printf("Play: ffplay out.mp4\n");
  return 0;
}
