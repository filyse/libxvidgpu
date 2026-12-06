# libxvidgpu

Программный кодер **MPEG-4 Part 2 (XviD)** с CUDA motion estimation. Выход — AVI FourCC `XVID`, который читают обычные плееры и ffmpeg. NVENC этот формат не кодирует ([ADR-0001](docs/adr/0001-software-gpu-mpeg4-not-nvenc.md)).

Версия **0.36.2** (2026-12-02). Лицензия [MIT](LICENSE).

Файлы `src/idct_xvid.cpp` и `gpu/cuda/idct_dev.cuh` — [LGPL-2.1-or-later](LICENSES/LGPL-2.1.txt); остальное — MIT. Подробности: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Зачем это

Аппаратные блоки NVIDIA/AMD/Intel умеют H.264, HEVC, AV1. MPEG-4 Part 2 в них нет. «XviD на GPU» — свой кодер: ME, RD/DCT inter, chroma и recon P-VOP на CUDA, VLC на CPU.

## Что умеет 0.36.2

- I-VOP / P-VOP / B-VOP (`--bframes` — максимум B подряд, по умолчанию 2; `0` = IPPP). Число B адаптивное: на резком движении кадр идёт как P, как в XviD.
- Контейнер 1080p → 720×400 с параллельным MP3 192 kbps держит около 970+ fps. Звук пишется в тот же AVI, без второго прохода по видео.
- Даунскейл: NVDEC + `scale_cuda` bilinear, при уменьшении кадра лёгкий `unsharp` по яркости (уровень Lanczos, без диагональной лесенки). CPU-путь — `lanczos`. `XVIDGPU_NO_SHARP=1` отключает коррекцию.
- Тёмные сцены не теряют мелкую текстуру: RC не задирает q на склейке, B-квантизатор `1.25·qp+1`, слабые AC не срезаются мёртвой зоной.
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
xvidgpuC.exe -i episode.mkv -o episode.avi --output-res 720x400 --cbr 1500 --gop-len 100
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
| [docs/STATUS.md](docs/STATUS.md) | Снимок 0.36.2, замер 0.7.0 и инварианты |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Скорость и качество: 0.5.0–0.36.2. Чёткий даунскейл и детали тёмных сцен при ~970+ fps, параллельный звук |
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
