# Snapshot 0.3.0 — 2026-10-05

Зафиксированный результат рабочей CUDA-сборки. Не маркетинговый потолок, а то, что прогнано на реальном материале.

## Что умеет

- I-VOP, P-VOP и B-VOP (`max_bframes`, CLI `--bframes`, по умолчанию 2). GOP `keyint`, 1-pass ABR.
- `max_bframes` — потолок, а не фиксированный шаблон: ME на половинном разрешении между соседними исходными кадрами; кадр с плохо предсказуемым движением заканчивает серию B и идёт как P.
- B MB: выбор direct / forward / backward / interpolate по SAD + λ·bits (MVD от реальных предикторов), поиск delta для direct, совместное уточнение векторов interpolate.
- RC: модель bits·q по типам VOP, доля I и B берётся из закодированных кадров, а не из шаблона GOP.
- VOL `low_delay=0` при B-VOP. Colocated skip на B не пишет бит. Writing library: `xvidgpu <version>`.
- CUDA ME: один block на MB, step-2 ±48, integer ±1, half-pel на GPU (как CPU, `rounding_type=0`).
- Encode остаётся программным MPEG-4 Part 2. **NVENC не используется** (Video Encode = 0% — норма, [ADR-0001](adr/0001-software-gpu-mpeg4-not-nvenc.md)).
- Decode контейнера: ffmpeg NVDEC + `scale_cuda`, иначе CPU. Аудио после видео: MP3 192 kbps 48 kHz (WaveFormatEx / Lavf).
- Контейнер: AVI FourCC `XVID`. VOL: ASP@L5 `0xF5` на 720×400, userdata `xvidgpu <version>`.
- CLI `xvidgpuC`, GUI `xvidgpuGUI`, C API `xvidgpu.h` / `xvidgpu_encode_file`.
- Версия `"0.3.0"`. Лицензия MIT.

## Качество vs libxvid (720×400, GOP 25, max 2 B)

`scripts/quality_bench.py --ref bench/baseline.json --rates 600 1000 1500 2200`: libvmaf, BD-rate (минус = нам нужно меньше бит). libxvid — ffmpeg `-c:v libxvid -bf 2`.

| Клип | BD-rate VMAF | BD-rate PSNR | fps @1500 |
|------|--------------|--------------|-----------|
| seg_1535 (экшен) | −2.5% | +6.7% | 345 |
| hard80 (ride) | +1.4% | +9.0% | 354 |
| ad_card | 0.0% | +7.7% | 376 |
| fast | — | −0.9% | 377 |
| среднее (6 клипов) | −0.4% | +5.6% | 378 |

seg_1535 @1500: ours 1505 kbps VMAF 91.04 / PSNR 36.79, libxvid 1507 kbps 90.51 / 37.11. Лёгкие клипы (seg_1400, drama) у обоих упираются в потолок качества ниже цели (~550–610 kbps). На 0.2.0 тот же бенч давал +34% VMAF / +49% PSNR.

Короткий hard80 (80 кадров, три I в первых пяти) перелетает 1500 до ~1690 kbps: окно RC 200 кадров длиннее клипа.

## Скорость (720×400, 1500 kbps, GOP 25; замер 0.2.0)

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
- MediaInfo `BVOP`: да только если `max_bframes>0` и в потоке есть B-VOP. Не рисовать BVOP2 без этого.
- Direct MV: при нулевой delta backward = `col·(trb−trd)/trd`, не `fwd − col` (так считает декодер).
- I-VOP q: пол 4 / потолок 12.

## Чего нет

VBV, qpel, lavc/ABI libxvid, Vulkan/OpenCL.
