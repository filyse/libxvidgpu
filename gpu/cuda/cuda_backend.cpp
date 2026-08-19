#include "gpu_backend.hpp"
#include <cstdlib>

#ifdef __CUDACC__
#error "This file should be compiled as C++, not CUDA"
#endif

#if defined(ENABLE_CUDA) || defined(XVIDGPU_CUDA_BUILD)
#include <cuda_runtime.h>
#endif

namespace xvidgpu {

#if defined(ENABLE_CUDA) || defined(XVIDGPU_CUDA_BUILD)

class CudaBuffer : public GpuBuffer {
public:
  CudaBuffer(size_t n) : bytes_(n) {
    cudaMalloc(&ptr_, n);
  }
  ~CudaBuffer() override {
    if (ptr_) cudaFree(ptr_);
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
  bool init() override {
    int dev = 0;
    cudaError_t e = cudaSetDevice(dev);
    return (e == cudaSuccess);
  }

  std::unique_ptr<GpuBuffer> alloc(size_t bytes) override {
    if (bytes == 0) return nullptr;
    std::unique_ptr<CudaBuffer> b(new CudaBuffer(bytes));
    if (b->ptr() == nullptr) return nullptr;
    return std::move(b);
  }

  bool copy_to_device(GpuBuffer &buf, const void *host_src, size_t bytes) override {
    if (buf.bytes() < bytes) return false;
    cudaError_t e = cudaMemcpy(buf.ptr(), host_src, bytes, cudaMemcpyHostToDevice);
    return (e == cudaSuccess);
  }

  bool copy_to_host(void *host_dst, const GpuBuffer &buf, size_t bytes) override {
    if (buf.bytes() < bytes) return false;
    cudaError_t e = cudaMemcpy(host_dst, buf.ptr(), bytes, cudaMemcpyDeviceToHost);
    return (e == cudaSuccess);
  }
};

std::unique_ptr<GpuBackend> create_cuda_backend() {
  auto b = std::make_unique<CudaBackend>();
  if (!b->init()) return nullptr;
  return std::move(b);
}

#else

std::unique_ptr<GpuBackend> create_cuda_backend() {
  return nullptr;
}

#endif

}  // namespace xvidgpu
