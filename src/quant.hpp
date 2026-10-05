#ifndef XVIDGPU_QUANT_HPP
#define XVIDGPU_QUANT_HPP

namespace xvidgpu {

int clamp_qscale(int q);
int mpeg4_y_dc_scale(int qscale);
int mpeg4_c_dc_scale(int qscale);

/** H.263-style intra: DC / mpeg4_*_dc_scale, AC / (2*qscale). */
void quantize_intra_h263(float *block, int qscale, int dc_scale);
void dequant_intra_h263(float *block, int qscale, int dc_scale);

/** Inter: level = (|c| - deadzone*q) / (2q). XviD uses deadzone 0.5. */
void quantize_inter_h263(float *block, int qscale, float deadzone);
void dequant_inter_h263(float *block, int qscale);

}  // namespace xvidgpu

#endif
