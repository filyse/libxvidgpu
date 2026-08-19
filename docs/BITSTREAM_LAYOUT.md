# Bitstream layout: our encoder vs ffmpeg reference

Сетка байт для выравнивания нашего потока с эталоном ffmpeg (1 кадр, 720×400, 25 fps).  
Обновлять после каждого прогона `compare_vol_with_ffmpeg.ps1`.

## Исходные дампы (последний прогон)

| Источник | Первые 35 байт (hex) |
|----------|----------------------|
| **Our**  | `00 00 01 B0 01 00 00 01 B5 89 13 00 00 01 00 00 00 01 20 00 C4 8D 88 00 CD 16 84 32 16 84 32 10 60 00 00` |
| **Ref**  | `00 00 01 B0 01 00 00 01 B5 89 13 00 00 01 00 00 00 01 20 00 C4 8D 88 00 CD 16 84 32 14 43 00 00 01 B2 4C` |
| **First diff** | byte 28: our=0x16 (width 720), ref=0x14 (другая ширина или порядок). Байты 0–27 совпадают. |

## Побайтовая сетка (byte index → our / ref / поле по стандарту)

| Byte | Our | Ref | Field (ISO 14496-2 / ffmpeg) |
|------|-----|-----|------------------------------|
| 0    | 00  | 00  | start_code prefix |
| 1    | 00  | 00  | start_code prefix |
| 2    | 01  | 01  | start_code prefix |
| 3    | B0  | B0  | video_object_sequence_start_code |
| 4    | 01  | 01  | profile_and_level_indication |
| 5    | 00  | 00  | start_code prefix |
| 6    | 00  | 00  | start_code prefix |
| 7    | 01  | 01  | start_code prefix |
| 8    | B5  | B5  | video_object_start_code |
| **9**  | **00**  | **89**  | **DIFF — ref: 1-й байт после B5 (visual_object_sequence_id? / VO header)** |
| **10** | **00**  | **13**  | **DIFF — ref: 2-й байт после B5** |
| **11** | **01**  | **00**  | **DIFF — ref: начало 00 00 01 00 (visual_object_start_code)** |
| **12** | **20**  | **00**  | **DIFF** |
| **13** | **42**  | **01**  | **DIFF — our: уже VOL bits; ref: 01 20 = конец start code 0x20** |
| 14   | 20  | 00  | |
| 15   | 03  | C4  | |
| …    | …   | …   | |

## Вывод по диффу (первые отличия)

- **Байты 9–10:** у ref после `00 00 01 B5` идут **89 13** (2 байта), у нас сразу **00 00 01** (начало следующего start code).  
  В стандарте после video_object_start_code может идти **visual_object_sequence_id** (16 бит) и/или другой VO header.
- **Байты 11–14 ref:** `00 00 01 00` = **visual_object_start_code** (code 0x00).  
  У нас этого старт-кода нет, мы пишем сразу **00 00 01 20** (video_object_layer_start_code).

Итого: между B5 и 0x20 ref вставляет **6 байт**: `89 13 00 00 01 00` (2 байта VO + visual_object_start_code 4 байта).

## План правки (одним заходом)

1. **После `put_start_code(0xB5)`** не писать сразу `put_start_code(0x20)`.
2. Вставить 2 байта, как у ref: `89 13` (значение взять из ref или из стандарта visual_object_sequence_id / VO).
3. Вставить **visual_object_start_code**: `put_start_code(0x00)` → байты `00 00 01 00`.
4. Затем **video_object_layer_start_code**: `put_start_code(0x20)`.
5. Пересчитать смещение первого бита VOL (будет не 104, а 104+48 = 152 или по факту после 13+6=19 байт) и при необходимости скорректировать выравнивание и маркеры.

## Что сделано в коде (по этой таблице)

- После `put_start_code(0xB5)` вставлены: `put_byte(0x89)`, `put_byte(0x13)`, `put_start_code(0x00)` (visual_object_start_code), затем `put_start_code(0x20)`.
- После 0x20 добавлен один alignment-байт (0x00), чтобы первый байт VOL был в отдельном байте.
- **Текущий режим:** `shape=0` (rectangular), `vol_control_parameters=0` (без блока chroma/vbv). Простой прямоугольный VOL без sprite/vol_control; сравнение с ref расходится с байта 20 (у ref shape=1, vol_control=1).

После правки снова запустить сравнение и обновить в этом файле секцию «Исходные дампы» и таблицу побайтово по новому выводу.

## Ссылки

- ISO/IEC 14496-2 (MPEG-4 Part 2), синтаксис Video Object Layer и Visual Object Sequence.
- ffmpeg: `libavcodec/mpeg4videodec.c` (decode), `mpeg4videoenc.c` (encode) — порядок полей.
