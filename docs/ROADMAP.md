# Roadmap

Живой план. Снимок фактов — [STATUS.md](STATUS.md). Цель не меняется: Bitstream MPEG-4 Part 2, который читает ffmpeg/XviD, GPU на тяжёлых этапах, API «Frame → байты».

Статус на **2026-10-05** (v0.4.0).

## Сейчас

| Область | Состояние |
|---------|-----------|
| CMake, C API, job API | есть |
| I-VOP / P-VOP / GOP / ABR | **готово** |
| CUDA ME + half-pel, stream overlap с scene-cut | **готово** (`build-cuda`, Toolkit 13.3) |
| DCT/quant/VLC/recon | CPU (OpenMP). GPU DCT в дереве, на 720×400 проигрывает PCIe |
| AVI XVID + MP3 192k 48 kHz | **готово** |
| MediaInfo: ASP L5, userdata `xvidgpu`, fps источника | **готово**. BVOP = Yes при `--bframes>0` |
| CLI / GUI / portable pack | **готово** |
| Обёртка lavc / ABI libxvid | нет |
| B-VOP | есть при `max_bframes>0` (decode order, число B адаптивное по движению) |
| Качество vs xvid_encraw 2-pass (StaxRip «XviD 192») | один проход: BD-rate VMAF −1.4%, PSNR −4.9%; trellis, RD-режим P-VOP, GOP 100 — [STATUS.md](STATUS.md) |
| VBV / qpel | нет |
| Vulkan / OpenCL | нет |

P0–P4 закрыты. Следующее — не «выровнять 470 fps», а либо поднять пол тяжёлых сцен, либо B-VOP/качество, либо lavc.

## Принцип порядка

Сначала Compatibility. Потом P-VOP. Потом скорость GPU. Иначе ускоряем поток, который декодер помечает как damaged.

```mermaid
flowchart LR
  P0[P0: I-VOP]
  P1[P1: P-VOP]
  P2[P2: Rate Control]
  P3[P3: GPU pipeline]
  P4[P4: интеграция]
  P6[P6: пол FPS / качество]
  P5[P5: мультивендор]
  P0 --> P1 --> P2 --> P3 --> P4 --> P6
  P3 --> P5
```

---

## P0 — I-VOP  ✅

ffmpeg читает 16×16…720×400 без `Error at MB`. `test_sizes`, `test_compat`.

## P1 — P-VOP  ✅

GOP IPPP, реконструкция, half-pel MV, skip только при нулевом CBP и нулевом MV. Scene-cut I при colocated SAD > **8000**.

## P2 — Rate Control  ✅

1-pass ABR: модель bits·q по типам VOP и измеренная смесь I/P/B. `test_ratecontrol`: без перелёта >30%, размер растёт с целью. Auto profile: QCIF Simple L1, CIF Simple L3, иначе ASP L5 `0xF5`. VBV нет.

## P3 — GPU pipeline  ✅ (ME)

Постоянные device-буферы, async H2D, `start_estimate_motion` / `finish_estimate_motion`. Half-pel на GPU. DCT остаётся на CPU: residual уже на хосте.

Эпизод 720×400: лёгкие ~470 fps, тяжёлые ~320. Выровнять на пике нельзя без потери качества — см. [STATUS.md](STATUS.md).

## P4 — Интеграция  ✅

`xvidgpuC` / `xvidgpuGUI` / `xvidgpu_encode_file`, AVI + MP3, portable pack. lavc wrapper — снаружи, когда понадобится пайплайну.

## P5 — Мультивендор (опционально)

Vulkan/OpenCL. Начинать только если нужен не-NVIDIA. Linux CI — сюда же.

## P6 — Дальше (открыто)

Делать по явному запросу, не «заодно»:

1. Поднять пол тяжёлых сцен (~320 → ~400) ценой качества на экшене — только если согласован trade-off.
2. B-VOP **есть** (`max_bframes`, CLI `--bframes`, адаптивное число). Дальше: RD-выбор режима в B-VOP, trellis для intra, 4MV, AC prediction в I-VOP, ME для B на GPU. 2-pass не делаем — один проход ради скорости.
3. VBV / max bitrate.
4. lavc / ABI libxvid.
5. Больше CUDA arch в fatbin, если portable должны крыть старые GPU (сейчас 75 + 89).

## Вне скоупа

- Декодер.
- Аппаратный MPEG-4 Part 2 (его нет в NVENC).
- H.264/HEVC в этой библиотеке.
- Слияние исходников в MPW.
- Фейковый ровный FPS на всём ролике.

## Бэклог качества

- Имя `quadrant_bitstream` → `bitstream`.
- Тест GPU DCT vs CPU на известном блоке.
- `xvidgpu_flush(enc, nullptr)` — UB, не вызывать.
- Не пересоздавать CMake-кэш на каждый `build.ps1`.

## Как выбирать задачу

1. Красный ffmpeg на битстриме → syntax / skip / MV.
2. Битрейт врёт → RC.
3. Медленно на тяжёлых сценах и готов резать качество → P6.1.
4. Нужен B-VOP в MediaInfo → P6.2, не userdata.
5. Нужно вшить в lavc → P6.4.
