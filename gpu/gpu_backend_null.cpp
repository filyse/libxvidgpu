#include "gpu_backend.hpp"
#include <cstdlib>
#include <cstring>

namespace xvidgpu {

class NullBuffer : public GpuBuffer {
public:
  NullBuffer(size_t n) : bytes_(n) { ptr_ = malloc(n); }
  ~NullBuffer() override { if (ptr_) free(ptr_); }
  void *ptr() const override { return ptr_; }
  size_t bytes() const override { return bytes_; }
private:
  void *ptr_ = nullptr;
  size_t bytes_;
};

class NullBackend : public GpuBackend {
public:
  bool init() override { return true; }
  std::unique_ptr<GpuBuffer> alloc(size_t bytes) override {
    if (bytes == 0) return nullptr;
    return std::make_unique<NullBuffer>(bytes);
  }
  bool copy_to_device(GpuBuffer &buf, const void *host_src, size_t bytes) override {
    if (buf.bytes() < bytes) return false;
    memcpy(buf.ptr(), host_src, bytes);
    return true;
  }
  bool copy_to_host(void *host_dst, const GpuBuffer &buf, size_t bytes) override {
    if (buf.bytes() < bytes) return false;
    memcpy(host_dst, buf.ptr(), bytes);
    return true;
  }
};

std::unique_ptr<GpuBackend> create_null_backend() {
  return std::make_unique<NullBackend>();
}

}  // namespace xvidgpu
