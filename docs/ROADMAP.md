# Roadmap

Живой план. Снимок фактов — [STATUS.md](STATUS.md). Цель не меняется: Bitstream MPEG-4 Part 2, который читает ffmpeg/XviD, GPU на тяжёлых этапах, API «Frame → байты».

Статус на **2026-10-24** (v0.11.0). Сравнение скорости ×3 — с 0.4.1.

## Сейчас

| Область | Состояние |
|---------|-----------|
| CMake, C API, job API | есть |
| I-VOP / P-VOP / GOP / ABR | **готово** |
| CUDA ME + half-pel, stream overlap с scene-cut | **готово** (`build-cuda`, Toolkit 13.3) |
| DCT/quant/VLC/recon | На GPU: RD/DCT inter, chroma и recon P-VOP. На CPU: VLC, intra, B-VOP |
| AVI XVID + MP3 192k 48 kHz | **готово** |
| MediaInfo: ASP L5, userdata `xvidgpu`, fps источника | **готово**. BVOP = Yes при `--bframes>0` |
| CLI / GUI / portable pack | **готово** |
| Обёртка lavc / ABI libxvid | нет |
| B-VOP | есть при `max_bframes>0` (decode order, число B адаптивное по движению) |
| Качество vs xvid_encraw 2-pass (StaxRip «XviD 192») | один проход: BD-rate VMAF −1.4%, PSNR −4.9%; trellis, RD-режим P-VOP, GOP 100 — [STATUS.md](STATUS.md) |
| VBV / qpel | нет |
| Vulkan / OpenCL | нет |

P0–P4 и 0.5.0–0.9.0 закрыты. 0.7.2 на `hard80` давал **600–630 fps**. 0.9.0 на том же ролике держит **около 700–750 fps** при том же файле 1 013 115 байт. Что вошло и что замерено и не включено: [0.8.0 → 0.9.0](#speed-800).

## Принцип порядка

Сначала Compatibility. Потом P-VOP. Потом скорость GPU. Иначе ускоряем поток, который декодер помечает как damaged.

```mermaid
flowchart LR
  P0[P0: I-VOP]
  P1[P1: P-VOP]
  P2[P2: Rate Control]
  P3[P3: GPU pipeline]
  P4[P4: интеграция]
  P6[P6: скорость x3]
  P5[P5: мультивендор]
  V5[0.5.0 RD/DCT]
  V6[0.6.0 chroma]
  V7[0.7.0-0.7.2 recon+overlap]
  V8[0.9.0 конвейер CPU-GPU]
  V9[0.9.0 ранний выход SAD]
  P0 --> P1 --> P2 --> P3 --> P4 --> P6
  P6 --> V5 --> V6 --> V7 --> V8 --> V9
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

## Скорость ×3: 0.5.0 → 0.7.0

<a id="speed-3x"></a>

Цель: на 720×400 encode примерно в **3 раза** быстрее 0.4.1 при том же качестве (бенч vs `xvid_encraw`, ffmpeg без ошибок). Один проход. Один крупный перенос на GPU за релиз, патчи внутри версии — только баги.

На 0.4.1 CUDA делает только ME, и на 720×400 он не быстрее CPU (hexagon + 16 потоков). Время кадра: RD ~35%, ME ~10–15%, chroma / VLC / recon / B — остальное. Ускорить один ME до нуля не даёт ×3.

| Релиз | Что уезжает на GPU | Готово, когда |
|-------|--------------------|---------------|
| **0.5.0** | RD и DCT inter-кандидатов P-VOP | CPU больше не пересчитывает DCT+trellis у уже оценённых блоков |
| **0.6.0** | chroma refine | chroma SAD и chroma MC не на CPU |
| **0.7.0** | recon опорного кадра | следующий ME читает reference с device, без полного H2D |

Каждый релиз: `scripts/quality_bench.py` против `bench/encraw_ref.json`, BD-rate не хуже 0.4.1, `test_*.exe` зелёные, portable.

### 0.5.0 — RD / DCT

- На GPU: half-pel MC кандидата (вектор ME, нулевой, медиана), 6×DCT, H.263 quant, искажение и биты коэффициентов.
- GPU отдаёт коэффициенты победителя. CPU только выбирает режим по реальному предиктору MV (растр) и пишет VLC.
- Повторный DCT+trellis всех inter MB на CPU не делать: пробный перенос RD в 0.4.1 так и съел выигрыш.
- Trellis — один раз, у выбранного MB (GPU или CPU). Intra-кандидат можно оставить на CPU.
- Если после этого ME всё ещё дороже CPU — в том же релизе сузить поиск GPU до hexagon/diamond, не открывать отдельную версию.

На `hard80` (720×400, 16 потоков) GPU-RD включён по умолчанию: ~560 fps против ~500 у `XVIDGPU_CPU_RD=1`, PSNR по кадрам тот же, ffmpeg без ошибок. Hexagon вместо полного поиска ME на этом разрешении не ускорил и сменил векторы — поиск оставлен полным. Trellis всех кандидатов на CPU убран: в поток пишутся уровни H.263, которые GPU уже посчитал при выборе режима. До ×3 это ещё не дотягивает.

### 0.6.0 — chroma

- `me_refine_chroma` (уточнение вектора по U/V) на GPU, в том же потоке, что и ME. P-VOP больше не считает chroma SAD на CPU. B-VOP пока на CPU: опорные кадры B на устройстве не лежат.
- Плоскости U/V уже нужны для RD и остаются в device memory.
- На `hard80` время chroma на CPU стало 0: ядро стоит в очереди ME. Размер файла совпал с прежним CPU-уточнением. B-VOP по-прежнему уточняет chroma на CPU.

### 0.7.0–0.7.2 — recon и сшивка P-VOP  ✅

- Реконструкция опорного P-VOP на GPU тем же целочисленным IDCT, что у декодера (Walken/XviD). Inter-уровни уже лежат на device после RD, на хост уезжают только intra. Двойной буфер: следующий ME читает reference с device, без H2D `rec_y`.
- На хост картинка всё равно копируется: scene cut и B-VOP читают `rec` на CPU. I-VOP и B-VOP по-прежнему собирают reference на CPU. `XVIDGPU_CPU_RECON=1` возвращает CPU-путь.
- В **0.7.2**: убран повторный DCT на P-intra (`eval_intra_cand` сразу кладёт блоки и уровни), оценка intra на CPU перекрыта с `start_rd_inter` на GPU, `start_gather_levels` сшит с `launch_recon`, отбор кандидатов `(0,0)` и медианы перенесён внутрь `rd_dct_kernel`.
- На `hard80` поток побитно тот же (1 013 115 байт), ffmpeg без ошибок: `P vlc` упал с 16–22 мс до **8–9 мс**, `P rd eval` — до **20 мс**, скорость на `hard80` выросла до **600–630 fps** (против ~205 fps в 0.4.1 — цель **×3** достигнута).

---

## Скорость 700–800+ fps: 0.8.0 → 0.9.0

<a id="speed-800"></a>

После 0.7.2 профиль `hard80` укладывается в ~120 мс (80 кадров), из которых ~38–40 мс — чистое время CUDA-ядер (`ME` 18 мс, `chroma` 11 мс, `RD` 9 мс, `recon` ~2 мс). Остаток — ожидание барьеров между CPU и GPU и накладные расходы подготовки кадров.

| Релиз | Что меняется | Факт на `hard80` |
|-------|--------------|------------------|
| **0.8.0** | 4 развязки CPU↔GPU и буферов | вошло в 0.9.0, файл тот же |
| **0.9.0** | Ранний выход в `me_mb_kernel`; иерархический поиск проверен и не включён | **~700–750 fps**, 1 013 115 байт |

### 0.8.0 — развязка CPU↔GPU без смены битстрима ✅

1. **Перекрытие GPU ME якоря с `is_scene_cut` и `copy_i420` в `produce_group` (+2.5…3.5%).** При `max_bframes > 0` запускать `start_estimate_motion` для P-якоря до CPU-проверки scene-cut и копирования `last_y/u/v`, а `start_b_forward` ставить в тот же stream без промежуточного ожидания. Срезает ~3–4 мс из `P me`.
2. **`cudaEventSynchronize` на выгрузке уровней вместо полного `cudaStreamSynchronize` (+3.5…5%).** В `finish_gather_levels()` ждать только event окончания D2H `h_lev_out_`, чтобы CPU начинал писать VLC через ~0.2 мс, пока GPU в том же stream считает `recon_kernel` и качает `h_rec_y/u/v`.
3. **Прямое чтение `const short[64]` в VLC (+1.5…2%).** Перегрузить `write_inter_block_coeffs` для `const short *` и при `gpu_rd` читать уровни напрямую из pinned `h_lev_out_`, убрав OpenMP-проход и перекладку `short → int` в `inter_coeffs`.
4. **Пул буферов `PendingPic` и SSE2 `motion_score` (+3…4%).** Переиспользовать кадровые векторы в `ingest_frame`, держать буферы `half/mv/sad` в `EncoderImpl`. Downscale 2×2 — SSE2 `_mm_madd_epi16` с той же формулой `(a+b+c+d+2)>>2`. `_mm_avg_epu8` дал бы другое округление и другой B-паттерн.

На `hard80` после этих четырёх пунктов: `P me` ~10 мс (было 27–29), `motion_score` ~4 мс, encode total ~0.10 с, CLI **700–750 fps**. Элементарный поток **1 013 115 байт**.

### 0.9.0 — ядро ME

SAD в `sh_win` уже был `__vsadu4` (это и есть векторный SAD; `__dp4a` — скалярное произведение, им SAD не считают). В 0.9.0 добавлен ранний выход: если SAD первых 8 строк уже хуже лучшего кандидата потока, нижние 8 строк не считаются. Победитель и тай-брейк по длине вектора те же.

Иерархический поиск (step-4, затем step-2 в окне ±8 вокруг победителя и нуля) на `hard80` **не включён**: файл вырос с 1 013 115 до 1 015 449 байт, а ядро ME стало 18 мс против 16 мс у полного перебора. Сливать `chroma_refine_kernel` в `me_mb_kernel` нельзя без смены векторов: предиктор chroma — медиана соседей, а она известна только когда поле MV уже готово.

### 0.10.0 — RD, chroma и буферы ✅

Квантование и ошибка в `rd_dct_kernel` считаются всем варпом, сумма искажения остаётся в прежнем порядке. `chroma_refine_kernel` оценивает 10 кандидатов пятью варпами. Кадровые буферы P/B не выделяются заново, `sad_avg16` для B-VOP идёт одной SSE2-цепочкой, чтение следующего кадра — постоянный поток, а не `std::thread` на каждый кадр. На `hard80` видео совпало с 0.9.0, ядро RD сократилось с 9 мс до 3 мс, CLI около 800 fps.

### 0.11.0 — B-ME не стоит перед RD ✅

`start_b_forward` больше не стоит в CUDA stream перед `finish_rd_inter`: forward-ME будущих B-кадров ставится после события выгрузки уровней и до recon, а `finish_gather_levels` ждётся только перед `write_rows`. `zz_mask` и `sad16_mean` на SSE2. B-VOP делает DCT и квантование одним проходом. `chroma_refine_kernel` держит текущий макроблок в shared memory и считает SAD через `__vsadu4`. На `hard80` AVI совпал с 0.9.0, encode total **0.096 с**.

## P6 — Вне линии скорости

Не в 0.5.0–0.7.0. Делать по явному запросу:

1. Поднять пол тяжёлых сцен ценой качества на экшене — только если согласован trade-off.
2. B-VOP **есть**. Дальше: RD-режим в B-VOP, trellis для intra, 4MV, AC prediction в I-VOP. 2-pass не делаем.
3. VBV / max bitrate.
4. lavc / ABI libxvid.
5. Больше CUDA arch в fatbin (сейчас 75 + 89).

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
3. Медленно на 720×400 при том же качестве → не резать поиск ME. Следующий запас — скалярный `chroma_refine_kernel`, не урезание окна.
4. Нужен B-VOP в MediaInfo → P6.2, не userdata.
5. Нужно вшить в lavc → P6.4.
