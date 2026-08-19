# Development

Как менять код, не разъехавшись с Compatibility и швом GPU.

## Карта правок

| Хочешь изменить | Иди в | Не ходи в |
|-----------------|-------|-----------|
| Публичный контракт | `include/xvidgpu.h`, [API.md](API.md) | `src/*` в обход заголовка |
| Порядок VOL/VOP/MB, таблицы VLC | `src/mpeg4_syntax.cpp` | `encoder.cpp` (там только вызов) |
| Выравнивание бит / start code | `src/quadrant_bitstream.cpp` | сырые `push_back` в syntax |
| Оркестрация кадра, q, GPU pick | `src/encoder.cpp` | дублировать VOP-биты |
| CPU DCT/IDCT | `src/dct_8x8.cpp`, `idct_xvid.cpp` | копипастить формулу в `.cu` без сверки |
| CUDA ME | `gpu/cuda/me_dct_kernels.cu` | вызывать `cuda*` из Encoder |
| Контейнер / ffmpeg / AVI | `src/job.cpp`, `avi_writer.*` | Encoder |
| Новый вендор GPU | новый адаптер `GpuBackend` | второй Encoder |
| Portable pack | `scripts/pack-portable.ps1` | коммитить `dist/` |
| Сборка Windows | `CMakeLists.txt` | руками править `build-cuda/CMakeCache.txt` |

Глоссарий: [CONTEXT.md](../CONTEXT.md).

## Сборка

Инкремент (не `build.ps1`):

```powershell
cmake --build build-cuda
```

Нужна среда `vcvars64`. Подробности: [BUILD.md](BUILD.md).

CPU-only: `cmake -DENABLE_CUDA=OFF`.

## Правило Compatibility

Любая правка `mpeg4_syntax.cpp` или заголовка VOP:

1. Один кадр `encode_demo`.
2. `ffmpeg -f m4v -i … -f null -`.
3. При расхождении заголовка — `compare_vol_with_ffmpeg.ps1` и строка в [BITSTREAM_LAYOUT.md](BITSTREAM_LAYOUT.md).

Эталон — ISO 14496-2 + ffmpeg decode, не «подогнать hex».

Инварианты skip / scene-cut / half-pel — [STATUS.md](STATUS.md).

## Правило GPU

- Encoder говорит «сделай ME», не знает про `cudaMalloc`.
- После ядра проверять `cudaGetLastError`. Тихий провал маскируется под «битый q».
- Не звать NVENC и не называть это XviD.
- Не обещать ровный FPS на всём ролике: работа кадра зависит от сцены.

## Стиль

- C++17, без исключений в публичном C API.
- Экспорт только `xvidgpu_*`.
- Новые параметры — в `xvidgpu_params`, не через env (env — дампы и отладочные обходы).
- Комментарии про биты VOL — с номером поля, не «fix ffmpeg».

## Документы, которые обновлять вместе с кодом

| Изменение | Файл |
|-----------|------|
| Новый этап пайплайна | FORMAT.md, ARCHITECTURE.md |
| Сдвиг фазы / снимок скорости | ROADMAP.md, STATUS.md |
| Поле API | API.md, xvidgpu.h |
| Решение «почему так» | `docs/adr/NNNN-…` |
| Новый термин | CONTEXT.md |
| Состав portable | PORTABLE.md |
