# Snapshot 0.1.0 — 2026-08-20

Зафиксированный результат рабочей CUDA-сборки. Не маркетинговый потолок, а то, что прогнано на реальном эпизоде.

## Что умеет

- I-VOP и P-VOP, GOP `keyint`, 1-pass ABR.
- CUDA ME: один block на MB, step-2 ±48, integer ±1, half-pel на GPU (как CPU, `rounding_type=0`).
- Encode остаётся программным MPEG-4 Part 2. **NVENC не используется** (Video Encode = 0% — норма, [ADR-0001](adr/0001-software-gpu-mpeg4-not-nvenc.md)).
- Decode контейнера: ffmpeg NVDEC + `scale_cuda`, иначе CPU. Аудио после видео: MP3 192 kbps 48 kHz (WaveFormatEx / Lavf).
- Контейнер: AVI FourCC `XVID`. VOL: ASP@L5 `0xF5` на 720×400, userdata `XviD0069`.
- CLI `xvidgpuC`, GUI `xvidgpuGUI`, C API `xvidgpu.h` / `xvidgpu_encode_file`.
- Версия `"0.1.0"`. Лицензия MIT.

## Скорость (720×400, 1500 kbps, GOP 25)

| Материал | FPS | Примечание |
|----------|-----|------------|
| `speed200.y4m` (лёгкий) | ~650–705 | много skip MB |
| `hard80.y4m` (ride) | ~410–415 | Y PSNR ~35.65–35.70 vs libxvid ~36.5 |
| эпизод Alius s01e03, 44488 кадров, NVDEC + AVI + MP3 | старт ~470, середина ~332, хвост ~318 | накопительный лог уходит в ~326; после mux ~300 |

Просадка 470→330 — не утечка и не «усталость» кодера. Лёгкие сцены дешёвые (early-out ME, COD=1). Тяжёлые — полный поиск, DCT, VLC. Середина и вторая половина отличаются на ~4%. Ровный FPS на пике 470 на всём ролике **недоступен** без резки качества на экшене или искусственного торможения титров.

## Инварианты (не ломать)

- Контейнер не читать как raw I420.
- Не сносить кэш `build-cuda` ради инкремента. `build.ps1` пересоздаёт конфигурацию.
- CBPY xor `0xF` только на inter. `ac_pred=0`.
- Scene-cut threshold **8000**, не 4000.
- Skip `COD=1` только если `cbp==0 && dx==0 && dy==0`. MV в битстриме — half-pel.
- FPS = источник. `fps_num==0` → без ffmpeg `-r`. GUI поле `0` = как в исходнике.
- Не рисовать фейковый MediaInfo `BVOP2`. B-VOP нет.
- I-VOP q: пол 4 / потолок 12.

## Чего нет

B-VOP, VBV, qpel, lavc/ABI libxvid, Vulkan/OpenCL.
