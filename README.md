# libxvidgpu

Программный кодер **MPEG-4 Part 2 (XviD)** с CUDA motion estimation. Выход — AVI FourCC `XVID`, который читают обычные плееры и ffmpeg. NVENC этот формат не кодирует ([ADR-0001](docs/adr/0001-software-gpu-mpeg4-not-nvenc.md)).

**[Скачать 0.46.0 для Windows x64](https://github.com/filyse/libxvidgpu/releases/download/v0.46.0/xvidgpu-portable.zip)** · [Релиз и SHA-256](https://github.com/filyse/libxvidgpu/releases/tag/v0.46.0) · [Спецификация](docs/SPEC.md) · [Изменения режима качества](docs/SPEC.md#изменения-режима-качества) · [Замеры](docs/STATUS.md)

Для 1080p → 720×400 в GUI оставьте **«Чище движение»** включённым и **fps = 0**. При уменьшении кадра встроенный CUDA-фильтр применяет Lanczos3 к яркости и регулирует резкость по окрестности 5×5. В журнале появится `CUDA Lanczos3 Y`. При быстром изменении яркости фильтр локально ослабляет усиление деталей. Снимите флажок для базового режима. В CLI качество включается через `--motion-quality`.

CUDA повторно использует кадры после масштабирования, выбирает режимы B и обычных P при 720×400 и передаёт на CPU коэффициенты только для кодируемых блоков. При поиске четырёх векторов GPU уточняет предсказания 8×8, а CPU сравнивает стоимость режимов. В режиме качества при 720×400 и стандартных настройках файловый кодер оценивает движение на 16 кадров вперёд. На GPU он дополнительно проверяет варианты кодирования последних коэффициентов яркости в P-блоках.

Основной код распространяется по [MIT](LICENSE). Для `src/idct_xvid.cpp` и `gpu/cuda/idct_dev.cuh` действует [LGPL-2.1-or-later](LICENSES/LGPL-2.1.txt). См. [уведомления о компонентах](THIRD_PARTY_NOTICES.md).

## Зачем это

Аппаратные блоки NVIDIA/AMD/Intel умеют H.264, HEVC, AV1. MPEG-4 Part 2 в них нет. «XviD на GPU» — свой кодер: ME, RD/DCT inter, chroma и recon P-VOP на CUDA, VLC на CPU.

## Что умеет 0.46.0

- I-VOP / P-VOP / B-VOP (`--bframes` — максимум B подряд, по умолчанию 2; `0` = IPPP). Число B адаптивное: на резком движении кадр идёт как P, как в XviD. На CUDA вынесены ME, chroma refine, оценка кандидатов `direct`/`bi` и 6-варповый MC + DCT + quant B-VOP (на Y4M 720×400 — **1815–1851 fps** против ~1399 fps на CPU B-VOP; `XVIDGPU_CPU_BVOP=1` возвращает CPU trellis).
- Контейнер декодируется внутри процесса с гибридным распределением закрытых GOP между NVDEC и CPU. Звук MP3 192 кбит/с пишется в AVI параллельно с видео. Для внешнего FFmpeg предусмотрен `XVIDGPU_FFMPEG_PIPE=1`.
- При уменьшении кадра базовый режим использует bilinear и unsharp 0,18. В режиме качества яркостный канал проходит два одномерных фильтра Lanczos3 на GPU. Цветность обрабатывается прежним bilinear. `XVIDGPU_NO_SHARP=1` отключает коррекцию резкости и сохраняет выбранный фильтр масштабирования.
- При смене сцен регулятор битрейта учитывает сложность нового I-кадра. На CUDA пороги квантования inter P/B зависят от частоты и локального контраста.
- Качество за один проход против 2-pass `xvid_encraw` (замер 0.7.0, шесть клипов): BD-rate VMAF −3.7%, PSNR +1.2%. GOP 100 ([docs/STATUS.md](docs/STATUS.md)).
- NTSC 23.976 в AVI и в VOL — одна дробь `24000/1001` (MediaInfo без второй строки Original 23976/1000).
- GUI показывает, что видео кодирует libxvidgpu, и проверяет подпись в готовом файле. Кнопка «Стоп» (API: `xvidgpu_job.should_stop`).
- CLI `xvidgpuC` (лог как у NVEncC) и GUI `xvidgpuGUI`.
- C API: кадр → байты, или файл → AVI (`xvidgpu_encode_file`).

Не умеет: VBV, qpel, плагин lavc. Подробности и цифры FPS — [docs/STATUS.md](docs/STATUS.md).

## Портативный exe (чужая машина)

Скопировать папку `dist/xvidgpu-portable/` целиком. Внутри exe, `xvidgpu.dll`, VC runtime и ffmpeg. CUDA Toolkit и Visual Studio не нужны.

```
xvidgpuGUI.exe
xvidgpuC.exe -i episode.mkv -o episode.avi --output-res 720x400 --cbr 1500 --gop-len 100 --motion-quality
```

Windows 10/11 x64. NVIDIA-драйвер — для CUDA ME и NVDEC; без него стартует CPU-путь. Как собрать папку: [docs/PORTABLE.md](docs/PORTABLE.md).

## Сборка из исходников

Нужны CMake 3.16+, VS 2022 Build Tools, CUDA Toolkit 13.3. **Не гоняй `build.ps1` каждый раз** — он сносит кэш и пишет в каталог `build/`, не в `build-cuda/`.

```powershell
# CUDA вручную (инкремент): vcvars64 + cmake -G Ninja -B build-cuda ...
cmake --build build-cuda
```

Без NVIDIA: `-DENABLE_CUDA=OFF`. Полные шаги — [docs/BUILD.md](docs/BUILD.md).

## Документы

| Документ | Содержание |
|----------|------------|
| [docs/SPEC.md](docs/SPEC.md) | Технические характеристики, режимы, параметры и проверка AVI |
| [docs/STATUS.md](docs/STATUS.md) | Сравнение с CPU-образцом, измерения качества и скорости |
| [docs/ROADMAP.md](docs/ROADMAP.md) | История оптимизаций и дальнейшие задачи |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Швы и поток кадра |
| [docs/API.md](docs/API.md) | Контракт `xvidgpu.h` |
| [docs/PORTABLE.md](docs/PORTABLE.md) | Папка для чужой машины |
| [docs/BUILD.md](docs/BUILD.md) | Сборка |
| [CONTEXT.md](CONTEXT.md) | Термины MPEG-4 |
| [docs/README.md](docs/README.md) | Полный индекс |

## Структура

```
include/xvidgpu.h     публичный C API
src/                  Encoder, syntax, DCT, RC, AVI, job
gpu/                  GpuBackend: CUDA / Null
examples/             xvidgpuC, xvidgpuGUI, encode_demo
tests/                ctest
docs/                 спеки и ADR
scripts/pack-portable.ps1
```

## Пайплайн рядом с NVEncC

- H.264 / HEVC / AV1 → NVEncC.
- XviD → эта библиотека. Тот же стиль лога: `[ 12.5%] 3/25 frames`.
