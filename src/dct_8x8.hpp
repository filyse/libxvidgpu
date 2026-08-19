#ifndef XVIDGPU_DCT_8X8_HPP
#define XVIDGPU_DCT_8X8_HPP

#ifdef _WIN32
  #ifdef XVIDGPU_EXPORTS
    #define XVIDGPU_DCT_API __declspec(dllexport)
  #else
    #define XVIDGPU_DCT_API __declspec(dllimport)
  #endif
#else
  #define XVIDGPU_DCT_API
#endif

namespace xvidgpu {

/** Forward 8x8 DCT-II (input/output in row-major order, 64 floats). */
XVIDGPU_DCT_API void dct_8x8_fwd(float *block);

/** Inverse 8x8 DCT (IDCT) for reconstruction. */
XVIDGPU_DCT_API void dct_8x8_inv(float *block);

}  // namespace xvidgpu

#endif
