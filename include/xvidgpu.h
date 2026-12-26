/**
 * libxvidgpu — GPU-accelerated MPEG-4 Part 2 (XviD-compatible) encoder
 * Public API: frame in, compressed data out.
 */
#ifndef XVIDGPU_H
#define XVIDGPU_H

#ifdef _WIN32
  #ifdef XVIDGPU_EXPORTS
    #define XVIDGPU_API __declspec(dllexport)
  #else
    #define XVIDGPU_API __declspec(dllimport)
  #endif
#else
  #define XVIDGPU_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct xvidgpu_encoder xvidgpu_encoder;

/** Encoding parameters (resolution, bitrate, fps, profile). */
typedef struct xvidgpu_params {
  unsigned int width;
  unsigned int height;
  unsigned int bitrate_kbps;
  unsigned int fps_num;
  unsigned int fps_den;
  int profile;   /* MPEG-4 profile, 0 = default */
  int level;     /* MPEG-4 level, 0 = default */
  int keyint;    /* GOP length; 0 = 100 */
  int max_bframes; /* 0 = IPPP (default). 2 = IBBP. ASP B-VOP, decode-order output. */
} xvidgpu_params;

/** Input frame: YUV planar (e.g. Y, U, V or I420). */
typedef struct xvidgpu_frame {
  const unsigned char *y;
  const unsigned char *u;
  const unsigned char *v;
  int stride_y;
  int stride_u;
  int stride_v;
} xvidgpu_frame;

/** Output: compressed chunk and size. */
typedef struct xvidgpu_output {
  unsigned char *data;
  unsigned int size;
  int keyframe;  /* 1 if I-frame */
} xvidgpu_output;

/**
 * Create encoder context. Returns NULL on error.
 */
XVIDGPU_API xvidgpu_encoder *xvidgpu_encoder_create(const xvidgpu_params *params);

/** Spend more bits on poorly predicted motion. CUDA adjusts inter quantization
 *  by frequency and local contrast. In-process CUDA downscaling also adapts
 *  luma sharpening. Flags apply only to this encoder/job. */
#define XVIDGPU_MOTION_QUALITY 1u
XVIDGPU_API xvidgpu_encoder *xvidgpu_encoder_create_ex(const xvidgpu_params *params, unsigned flags);

/**
 * Destroy encoder and free resources.
 */
XVIDGPU_API void xvidgpu_encoder_destroy(xvidgpu_encoder *enc);

/**
 * Encode one frame. Output is written to out->data (internal buffer; copy before next call).
 * Returns 0 on success, negative on error.
 */
XVIDGPU_API int xvidgpu_encode(xvidgpu_encoder *enc, const xvidgpu_frame *frame, xvidgpu_output *out);

/**
 * Flush delayed frames (if any). Call before closing.
 */
XVIDGPU_API int xvidgpu_flush(xvidgpu_encoder *enc, xvidgpu_output *out);

/** Library version as a NUL-terminated major.minor.patch string. */
XVIDGPU_API const char *xvidgpu_version(void);

/**
 * The next input frame is fully in memory. Safe from the reader thread.
 * The encoder may start that frame's ME while it is still writing the current one.
 */
XVIDGPU_API void xvidgpu_hint_next_frame(xvidgpu_encoder *enc, const xvidgpu_frame *frame);

/** "cuda" if this build linked a working CUDA backend, else "cpu". */
XVIDGPU_API const char *xvidgpu_backend_name(void);

/** Host worker threads used after GPU ME (OpenMP). 0 if enc is NULL. */
XVIDGPU_API int xvidgpu_encoder_threads(const xvidgpu_encoder *enc);

/**
 * Progress, same numbers NVEncC exposes to a pipeline:
 * percent 0..100, frame is 1-based, eta_sec may be 0 until enough samples.
 */
typedef void (*xvidgpu_progress_fn)(void *user, double percent,
                                    unsigned frame, unsigned total,
                                    double fps, double eta_sec,
                                    unsigned long long bytes_out);

/** One log line (already formatted, no trailing newline). */
typedef void (*xvidgpu_log_fn)(void *user, const char *line);

/**
 * File job (NVEncC-style): Y4M, raw I420, or a container (ffmpeg) in, AVI (XVID) out.
 * Use .m4v / .m4s / .mpeg / .mpg for raw elementary instead.
 * params.width/height required for raw; Y4M may override them.
 * frames==0 reads until EOF (Y4M) or is an error for raw.
 */
typedef struct xvidgpu_job {
  const char *input_path;
  const char *output_path;
  xvidgpu_params params;
  unsigned frames;
  xvidgpu_progress_fn progress;
  xvidgpu_log_fn log;
  void *user;
  /** Optional. Polled by the encoding thread between frames and during waits. Nonzero stops the job,
   *  removes the partial output and makes xvidgpu_encode_file return XVIDGPU_STOPPED. */
  int (*should_stop)(void *user);
} xvidgpu_job;

#define XVIDGPU_STOPPED (-13)

/** Encode a file. Returns 0 on success, XVIDGPU_STOPPED if stopped, negative on error. */
XVIDGPU_API int xvidgpu_encode_file(const xvidgpu_job *job);
/** As above, with 0 (legacy behavior) or XVIDGPU_MOTION_QUALITY. */
XVIDGPU_API int xvidgpu_encode_file_ex(const xvidgpu_job *job, unsigned flags);

#ifdef __cplusplus
}
#endif

#endif /* XVIDGPU_H */
