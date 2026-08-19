#include "gpu_backend.hpp"
#include "me_dct_kernels.cuh"
#include <cuda_runtime.h>
#include <memory>
#include <cstdio>

namespace xvidgpu {

class CudaBuffer : public GpuBuffer {
public:
  explicit CudaBuffer(size_t n) : bytes_(n) { cudaMalloc(&ptr_, n); }
  ~CudaBuffer() override {
    if (ptr_)
      cudaFree(ptr_);
    ptr_ = nullptr;
  }
  void *ptr() const override { return ptr_; }
  size_t bytes() const override { return bytes_; }

private:
  void *ptr_ = nullptr;
  size_t bytes_;
};

class CudaBackend : public GpuBackend {
public:
  ~CudaBackend() override {
    free_me();
    free_dct();
    if (stream_)
      cudaStreamDestroy(stream_);
  }

  bool init() override {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1)
      return false;
    if (cudaSetDevice(0) != cudaSuccess)
      return false;
    return cudaStreamCreate(&stream_) == cudaSuccess;
  }

  std::unique_ptr<GpuBuffer> alloc(size_t bytes) override {
    if (bytes == 0)
      return nullptr;
    std::unique_ptr<CudaBuffer> b(new CudaBuffer(bytes));
    if (b->ptr() == nullptr)
      return nullptr;
    return std::move(b);
  }

  bool copy_to_device(GpuBuffer &buf, const void *host_src, size_t bytes) override {
    if (buf.bytes() < bytes)
      return false;
    return cudaMemcpy(buf.ptr(), host_src, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
  }

  bool copy_to_host(void *host_dst, const GpuBuffer &buf, size_t bytes) override {
    if (buf.bytes() < bytes)
      return false;
    return cudaMemcpy(host_dst, buf.ptr(), bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
  }

  void run_me(unsigned int width, unsigned int height,
              GpuBuffer *current, GpuBuffer *reference,
              GpuBuffer *motion_vectors) override {
    if (!current || !reference || !motion_vectors)
      return;
    cuda::launch_me_16x16(
        (const unsigned char *)current->ptr(),
        (const unsigned char *)reference->ptr(),
        (int)width, (int)height, (int)width,
        (int *)motion_vectors->ptr(), nullptr, 16, 0, stream_);
    cudaStreamSynchronize(stream_);
  }

  void run_dct_8x8(GpuBuffer *blocks, int num_blocks) override {
    if (!blocks || num_blocks <= 0)
      return;
    cuda::launch_dct_8x8((float *)blocks->ptr(), num_blocks);
    cudaDeviceSynchronize();
  }

  bool upload_reference(const unsigned char *ref, int w, int h, int stride) override {
    if (!ref || w < 16 || h < 16 || stride != w)
      return false;
    const int mb = (w >> 4) * (h >> 4);
    if (!ensure_me((size_t)w * (size_t)h, (size_t)mb))
      return false;
    if (cudaMemcpyAsync(d_ref_, ref, plane_bytes_, cudaMemcpyHostToDevice, stream_) !=
        cudaSuccess)
      return false;
    ref_ready_ = true;
    return true;
  }

  bool start_estimate_motion(const unsigned char *cur, const unsigned char *ref,
                             int w, int h, int stride, int range, int skip_sad) override {
    if (!cur || w < 16 || h < 16 || (w & 15) || (h & 15) || stride != w)
      return false;
    const int mb = (w >> 4) * (h >> 4);
    if (!ensure_me((size_t)w * (size_t)h, (size_t)mb))
      return false;
    if (cudaMemcpyAsync(d_cur_, cur, plane_bytes_, cudaMemcpyHostToDevice, stream_) !=
        cudaSuccess)
      return false;
    if (ref) {
      if (cudaMemcpyAsync(d_ref_, ref, plane_bytes_, cudaMemcpyHostToDevice, stream_) !=
          cudaSuccess)
        return false;
      ref_ready_ = true;
    } else if (!ref_ready_ || !d_ref_) {
      return false;
    }
    cuda::launch_me_16x16(d_cur_, d_ref_, w, h, stride, d_mv_, d_sad_, range,
                          skip_sad > 0 ? skip_sad : 0, stream_);
    if (cudaGetLastError() != cudaSuccess)
      return false;
    pending_mb_ = mb;
    pending_ = true;
    return true;
  }

  bool finish_estimate_motion(int *mv_xy, int *sad_out) override {
    if (!pending_ || !mv_xy || pending_mb_ <= 0)
      return false;
    if (cudaMemcpyAsync(mv_xy, d_mv_, (size_t)pending_mb_ * 2 * sizeof(int),
                        cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
      return false;
    if (sad_out &&
        cudaMemcpyAsync(sad_out, d_sad_, (size_t)pending_mb_ * sizeof(int),
                        cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
      return false;
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
      return false;
    pending_ = false;
    return true;
  }

  bool estimate_motion(const unsigned char *cur, const unsigned char *ref,
                       int w, int h, int stride, int range, int skip_sad,
                       int *mv_xy, int *sad_out) override {
    if (!start_estimate_motion(cur, ref, w, h, stride, range, skip_sad))
      return false;
    return finish_estimate_motion(mv_xy, sad_out);
  }

  bool transform_dct(float *blocks, int num_blocks) override {
    if (!blocks || num_blocks <= 0)
      return false;
    const size_t n = (size_t)num_blocks * 64;
    if (!ensure_dct(n))
      return false;
    if (cudaMemcpy(d_dct_, blocks, n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
      return false;
    cuda::launch_dct_8x8(d_dct_, num_blocks);
    if (cudaGetLastError() != cudaSuccess)
      return false;
    return cudaMemcpy(blocks, d_dct_, n * sizeof(float), cudaMemcpyDeviceToHost) ==
           cudaSuccess;
  }

  bool supports_me() const override { return true; }
  bool supports_dct() const override { return true; }

private:
  unsigned char *d_cur_ = nullptr;
  unsigned char *d_ref_ = nullptr;
  int *d_mv_ = nullptr;
  int *d_sad_ = nullptr;
  float *d_dct_ = nullptr;
  size_t plane_bytes_ = 0;
  size_t mb_count_ = 0;
  size_t dct_floats_ = 0;
  bool ref_ready_ = false;
  cudaStream_t stream_ = nullptr;
  bool pending_ = false;
  int pending_mb_ = 0;

  void free_me() {
    cudaFree(d_cur_);
    cudaFree(d_ref_);
    cudaFree(d_mv_);
    cudaFree(d_sad_);
    d_cur_ = d_ref_ = nullptr;
    d_mv_ = d_sad_ = nullptr;
    plane_bytes_ = 0;
    mb_count_ = 0;
    ref_ready_ = false;
  }

  void free_dct() {
    cudaFree(d_dct_);
    d_dct_ = nullptr;
    dct_floats_ = 0;
  }

  bool ensure_me(size_t plane, size_t mb) {
    if (plane > plane_bytes_) {
      cudaFree(d_cur_);
      cudaFree(d_ref_);
      d_cur_ = d_ref_ = nullptr;
      ref_ready_ = false;
      if (cudaMalloc(&d_cur_, plane) != cudaSuccess)
        return false;
      if (cudaMalloc(&d_ref_, plane) != cudaSuccess)
        return false;
      plane_bytes_ = plane;
    }
    if (mb > mb_count_) {
      cudaFree(d_mv_);
      cudaFree(d_sad_);
      d_mv_ = d_sad_ = nullptr;
      if (cudaMalloc(&d_mv_, mb * 2 * sizeof(int)) != cudaSuccess)
        return false;
      if (cudaMalloc(&d_sad_, mb * sizeof(int)) != cudaSuccess)
        return false;
      mb_count_ = mb;
    }
    return d_cur_ && d_ref_ && d_mv_ && d_sad_;
  }

  bool ensure_dct(size_t floats) {
    if (floats <= dct_floats_ && d_dct_)
      return true;
    cudaFree(d_dct_);
    d_dct_ = nullptr;
    if (cudaMalloc(&d_dct_, floats * sizeof(float)) != cudaSuccess)
      return false;
    dct_floats_ = floats;
    return true;
  }
};

std::unique_ptr<GpuBackend> create_cuda_backend() {
  auto b = std::make_unique<CudaBackend>();
  if (!b->init())
    return nullptr;
  return std::move(b);
}

}  // namespace xvidgpu
