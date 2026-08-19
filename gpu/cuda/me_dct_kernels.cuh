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

/** Orthonormal 8×8 DCT-II, same matrix as src/dct_8x8.cpp. */
void launch_dct_8x8(float *blocks, int num_blocks);

}  // namespace cuda
}  // namespace xvidgpu

#endif
