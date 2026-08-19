#ifndef XVIDGPU_IDCT_XVID_HPP
#define XVIDGPU_IDCT_XVID_HPP

#include <cstdint>

namespace xvidgpu {

/** Walken IDCT — same reconstruction as ffmpeg ff_xvid_idct (FourCC XVID). */
void idct_xvid(int16_t block[64]);

}  // namespace xvidgpu

#endif
