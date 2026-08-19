# Шов GpuBackend: CUDA и Null

Тяжёлые этапы спрятаны за `GpuBackend`. Два адаптера: CUDA (`gpu/cuda/`) и Null. Encoder берёт CUDA если `init()` успешен, иначе Null. Горячий путь 0.1.0 — CUDA ME; DCT на CPU.

Vulkan/OpenCL — ещё один адаптер на том же шве, не вторая ветка Encoder.

**Status:** accepted (2026-08-20: ME на CUDA в проде)
