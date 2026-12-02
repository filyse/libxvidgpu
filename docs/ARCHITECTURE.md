# Architecture

libxvidgpu — один глубокий модуль снаружи (`xvidgpu.h`) и несколько внутренних модулей внутри. Вызывающий отдаёт Frame и забирает кусок Bitstream. VOL, VLC, DCT и GPU за этим швом.

Термины — в [CONTEXT.md](../CONTEXT.md). Решения — в [adr/](adr/). Снимок — [STATUS.md](STATUS.md).

## Зачем этот шов

Пайплайн кодирования (например MPW) выбирает формат:

- H.264 / HEVC / AV1 → NVEncC (аппаратный блок).
- MPEG-4 Part 2 (XviD) → эта библиотека.

NVENC формат XviD не умеет ([ADR-0001](adr/0001-software-gpu-mpeg4-not-nvenc.md)). Подмена — на уровне выбора кодера, не внутри NVENC.

## Внешний шов

Публичный интерфейс — C API в `include/xvidgpu.h` ([ADR-0002](adr/0002-own-c-api.md)):

| Вызов | Контракт |
|--------|----------|
| `xvidgpu_encoder_create` | Параметры сессии → Encoder или `NULL` |
| `xvidgpu_encode` | Frame → Bitstream в `out->data` / `out->size` |
| `xvidgpu_flush` | Слить отложенные VOP (B-VOP: якорь, затем B в decode order) |
| `xvidgpu_encoder_destroy` | Освободить Encoder и GPU |
| `xvidgpu_encode_file` | Y4M / I420 / контейнер → AVI или elementary |
| `xvidgpu_version` | `"0.36.2"` |
| `xvidgpu_backend_name` | `"cuda"` после успешного create, иначе `"cpu"` |

Инварианты:

- Ширина и высота кратны 16.
- Вход — планарный I420. Нулевые плоскости = 128.
- `out->data` живёт до следующего `encode` / `destroy`.
- `out->keyframe == 1` только на I-VOP.
- Кадровый API отдаёт elementary MPEG-4. Job / `xvidgpuC` по умолчанию пишут AVI `XVID`. `.m4v` — сырой поток.
- Job не читает MKV/MP4 как raw I420: только ffmpeg pipe.

## Слои

```
+---------------------------------------------------------+
|  xvidgpu.h   create / encode / flush / encode_file      |
+---------------------------------------------------------+
|  Encoder     I/P, RC, ME dispatch, OpenMP after ME      |
|  job         NVDEC/Y4M prefetch, AVI, MP3 mux           |
+------------------+------------------+-------------------+
|  MPEG-4 syntax   |  DCT / Quant     |  GpuBackend       |
|  VOL VOP MB VLC  |  CPU + Walken    |  CUDA | Null      |
+------------------+------------------+-------------------+
|  BitstreamWriter   bits, start codes, byte align        |
+---------------------------------------------------------+
```

## Внутренние модули

### Encoder (`src/encoder.cpp`)

1. Первый кадр — VOL + userdata `xvidgpu <version>`.
2. I или P: `keyint`, нет опоры, или scene-cut (avg colocated SAD > 8000).
3. P: GPU ME (или CPU fallback) → решение skip / intra / inter → MC → residual → DCT → quant → VLC → recon.
4. Rate Control задаёт q и extra-intra MB.
5. OpenMP после ME: MC, residual, DCT, quant, recon. Потоки: `XVIDGPU_THREADS` или `hardware_concurrency()-1`, потолок 8.

DCT на GPU не в горячем пути: residual уже на хосте, H2D на 720×400 дороже CPU SIMD DCT.

### MPEG-4 syntax (`src/mpeg4_syntax.*`)

- VOL: auto ASP L5 `0xF5` для 720×400, `vo_type=17`, `fixed_vop_rate`, increment = `fps_den`.
- Intra: MCBPC, ac_pred=0, CBPY, DC pred, run-level.
- Inter: COD, MCBPC, CBPY xor 0xF, MVD (VLC, SIGN, residual `fcode-1`), inter VLC.
- `fcode` по умолчанию 4. MV в битстриме — half-pel.

### BitstreamWriter (`src/quadrant_bitstream.*`)

Имя файла историческое. `put_bits` копит биты в `uint64_t` и сбрасывает по 32; раскладка байтов перед `append` та же, что у побайтового писателя. При `bit_pos_ == 8` padding-байт не пишется.

### DCT / IDCT / Quant

CPU orthonormal DCT-II, Walken IDCT (как ffmpeg `xvididct`), H.263 quant. SIMD на горячих местах (`store_idct_add`, DCT-1D, транспонирование 8×8).

### GpuBackend (`gpu/gpu_backend.hpp`)

| Метод | Сейчас |
|--------|--------|
| `supports_me` | CUDA `true` |
| `start_estimate_motion` / `finish_estimate_motion` | async H2D + ядро, overlap с CPU scene-cut SAD |
| `upload_reference` | persistent luma на device |
| `run_dct_8x8` | есть, Encoder не зовёт в P-пути |

Ядро ME (`me_dct_kernels.cu`): 256 нитей на MB, shared 16×16, step-2, ±1 integer, half-pel. Early-out в ноль, если colocated SAD ≤ `skip_sad` (`min(16·q, 240)` на входе ME). Редукция — дерево в shared memory.

`nvcuda.dll` — только драйвер. Нет GPU → `create_cuda_backend()` = `nullptr` → Null backend.

### Job (`src/job.cpp`)

Контейнер → ffmpeg Y4M pipe: NVDEC + `scale_cuda` bilinear, при уменьшении кадра после `hwdownload` — `unsharp=3:3:0.18` только по яркости (`XVIDGPU_NO_SHARP=1` отключает). CPU-путь — `scale` lanczos. Чтение идёт в кольцо из 8 слотов через 8 МБ pipe. Packed I420 без `fill_plane`; слоты и пул кадров регистрируются в `cudaHostRegister`. AVI index резервируется, если известен `total`. MP3 192 kbps 48 kHz кодируется вместе с видео и пишется в тот же AVI (`01wb`); если lame не стартовал, остаётся mux ffmpeg после видео. `XVIDGPU_NO_AUDIO=1` отключает звук.

ffmpeg ищется рядом с `xvidgpu.dll`, затем `C:\FFmpeg\bin`, затем PATH.

## Поток P-VOP

```mermaid
sequenceDiagram
  participant Job as encode_file
  participant Enc as Encoder
  participant GPU as Cuda ME
  participant Syn as mpeg4_syntax

  Job->>Enc: I420 (prefetch next)
  Enc->>GPU: start_estimate_motion
  Enc->>Enc: scene-cut SAD (CPU, overlap)
  Enc->>GPU: finish_estimate_motion
  Enc->>Enc: skip / intra / inter
  Enc->>Enc: MC residual DCT quant (OpenMP)
  Enc->>Syn: VOP + MB VLC
  Enc->>GPU: upload_reference
  Enc-->>Job: VOP bytes
  Job->>Job: AVI 00dc
```

## Сборка

CMake 3.16, C++17, `ENABLE_CUDA` ON. Нет Toolkit — CPU. Windows CUDA: Ninja + `vcvars64`, arch `75` и `89`. Инкремент: `cmake --build build-cuda`. `build.ps1` сносит кэш — не для повседневной правки.

## Границы

Входит: кодирование MPEG-4 Part 2, CUDA ME, C API, AVI job, portable pack.

Не входит: MP4/MKV mux (кроме ffmpeg audio remux), декодер, H.264, ABI libxvid, исходники внутри MPW.

## Известные разрывы

1. DCT float, не integer XviD. Картинка совместима, коэффициенты не байт-в-байт с libxvid.
2. Нет VBV / qpel. B-VOP — `max_bframes`.
3. FPS зависит от сцены (~470 лёгкие / ~320 тяжёлые на 720×400). Это стоимость работы, не баг пайплайна.
4. Нет lavc wrapper.
