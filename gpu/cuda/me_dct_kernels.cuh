#ifndef XVIDGPU_ME_DCT_KERNELS_CUH
#define XVIDGPU_ME_DCT_KERNELS_CUH

#include <cuda_runtime.h>

namespace xvidgpu {
namespace cuda {

/** One CUDA block per MB. Integer-pel 16×16, SAD-best in ±range. */
void launch_me_16x16(const unsigned char *current, const unsigned char *ref,
                     int width, int height, int stride,
                     int *mv_out, int *sad_out, int search_range, int skip_sad,
                     cudaStream_t stream = 0);

/** Half-pel chroma refine of an existing MV field. mv_in is not written. */
void launch_chroma_refine(const unsigned char *cur_y, const unsigned char *ref_y,
                          const unsigned char *cur_u, const unsigned char *ref_u,
                          const unsigned char *cur_v, const unsigned char *ref_v,
                          int w, int h, int stride, const int *mv_in, const int *sad_in,
                          int *mv_out, int *sad_out, int lambda, cudaStream_t stream = 0);

/** Orthonormal 8×8 DCT-II, same matrix as src/dct_8x8.cpp. */
void launch_dct_8x8(float *blocks, int num_blocks);

/** Inter TCOEF length table, 2*64*64 bytes, layout [last][run][level]. */
void upload_inter_rl_len(const void *bytes);

/** Half-pel MC + DCT kept on device. Scores (H.263 quant, real RL lengths) are written
 *  for every candidate that is not the 32767 sentinel. */
void launch_rd_inter(const unsigned char *cur_y, const unsigned char *ref_y,
                     const unsigned char *cur_u, const unsigned char *ref_u,
                     const unsigned char *cur_v, const unsigned char *ref_v, int w, int h,
                     int stride, const int *dx, const int *dy, const int *mv, const int *sad,
                     int nmb, int nper, int q, float *dct, short *levels, float *dist, int *bits,
                     int *cbp, cudaStream_t stream = 0);

/** Trellis of the chosen candidate. coef: nmb * 384 levels. which < 0 leaves cbp 0. */
void launch_rd_trellis(const float *dct, const int *which, int nmb, int nper, int q, float lambda,
                       int *coef, int *cbp, cudaStream_t stream = 0);

/** Pack the chosen candidate's 384 DCT floats. which < 0 writes zeros. */
void launch_rd_gather(const float *dct, const int *which, int nmb, int nper, float *out,
                      cudaStream_t stream = 0);

void launch_rd_gather_levels(const short *levels, const int *which, int nmb, int nper, short *out,
                             cudaStream_t stream = 0);

/** Write n compact intra blocks (384 shorts) into coef[mb[k]]. */
void launch_splat_intra(short *coef, const int *mb, const short *src, int n, cudaStream_t stream = 0);

/** Reconstruct the next reference from the current device reference. kind: 0 skip, 1 intra, 2 inter.
 *  Inter coefficients are gathered per MB. Intra coefficients are packed; intra_slot[mb] is the pack index or -1. */
void launch_recon(const unsigned char *ref_y, const unsigned char *ref_u, const unsigned char *ref_v,
                  unsigned char *dst_y, unsigned char *dst_u, unsigned char *dst_v,
                  const unsigned char *kind, const int *mv, const int *cbp, const short *inter_coef,
                  const short *intra_coef, const int *intra_slot, int nmb, int q, int w, int h,
                  cudaStream_t stream = 0);

}  // namespace cuda
}  // namespace xvidgpu

#endif
