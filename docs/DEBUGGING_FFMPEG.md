# Debugging VOL/VOP compatibility with ffmpeg

This document describes how the libxvidgpu bitstream relates to ffmpeg's MPEG-4 parser and how to compare the two when you see "Marker bit missing at 113/151/165/219/228", "Invalid Complexity estimation method 2", or wrong dimensions.

**Status (2026-08):** Encoder writes non-partitioned intra MB headers (`write_mb_intra_header`) and standard-ish intra VLC (`write_intra_block_std`). Sections below that still say “raw 9-bit DC, no mb increment” are historical — the remaining Compatibility gap is mainly the **truncated I-VOP header** (missing `intra_dc_vlc_thr` / `vop_quant` after `vop_coded`). See [ROADMAP.md](ROADMAP.md) P0.1. Procedure (compare first 35 bytes, env dumps) is still valid.

## Current layout (FFmpeg 6.0 / gyan.dev)

- **VOL:** B0, profile, B5, 89 13, visual_object_start_code (0x00), 0x20, **one alignment byte** (0x00). We use **shape=0, vol_control=0** (rectangular, no chroma/vbv block) with is_object_layer_identifier=1 + verid/priority so the decoder parses the header. End of VOL is padded to byte boundary. See [docs/ffmpeg_vol_positions.md](ffmpeg_vol_positions.md).
- **VOP:** Single source of truth is `write_vop_i_header()` in [mpeg4_syntax.cpp](../src/mpeg4_syntax.cpp). The encoder calls it once (no duplicate manual VOP bits in encoder.cpp).

**Known decoder warnings (shape=0, vol_control=0):** FFmpeg may report "Marker bit missing at 275 before time_increment" and "time_increment_bits 5 is invalid / missing VOL header". Mux still succeeds and stream is reported as **720x400**; the decoder uses fallback and the output container is valid.

## Verification (senior tester workflow)

1. **Create reference and our stream (same resolution/fps):**
   ```powershell
   ffmpeg -y -f lavfi -i "color=c=black:s=720x400:r=25" -frames:v 1 -c:v mpeg4 -f m4v ref_ffmpeg.bin 2>$null
   cd build
   .\encode_demo.exe our1.bin 1
   cd ..
   ```

2. **Compare VOL + VOP header (first 35 bytes):**
   ```powershell
   .\scripts\compare_vol_with_ffmpeg.ps1 build\our1.bin ref_ffmpeg.bin
   ```
   (If ref is in build: `build\ref_ffmpeg.bin`.)
   - **Exit 0:** First 35 bytes match; VOL and VOP header layout matches reference.
   - **Exit 1:** Script prints `FIRST DIFFERENCE at byte N`. Fix the writer: VOL padding in [mpeg4_syntax.cpp](../src/mpeg4_syntax.cpp) (end of `write_vol`) or VOP header in `write_vop_i_header` in the same file. Do not guess bits; use the diff byte index and ref hex to align.

3. **Optional:** Increase compare length or use `-CompareBytes 50`; ref and our stream may differ after the macroblock layer starts (we use simplified block coding).

## Verify what we write (stream head dump)

To confirm the first bytes and the bit at 113 (where ffmpeg expects the first marker):

```powershell
$env:XVIDGPU_DEBUG_STREAM_HEAD = "1"
.\build\encode_demo.exe encoded.bin 1
```

This writes the first 24 bytes to `stream_head.bin` and prints byte 14 and bit112/bit113 to stderr. **FFmpeg expects bit113 = 1** (marker). If bit113 is 0, the marker is at the wrong position.

## Compare with FFmpeg reference

1. Create a reference stream with FFmpeg (same size/fps as demo: 720x400, 25 fps):

   ```powershell
   ffmpeg -y -f lavfi -i "color=c=black:s=720x400:r=25" -frames:v 1 -c:v mpeg4 -f m4v ref_ffmpeg.bin 2>$null
   ```

2. Encode one frame with our encoder:

   ```powershell
   cd build
   .\encode_demo.exe our_encoded.bin 1
   ```

3. Compare first bytes (from repo root):

   ```powershell
   .\scripts\compare_vol_with_ffmpeg.ps1 our_encoded.bin ref_ffmpeg.bin
   ```

The script compares the first 35 bytes by default (VOL + VOP header), reports the first differing byte index, and exits 1 on diff. Use that to fix the writer; do not iterate blindly on marker positions.

## Dump VOL and bit positions (env vars)

Set these before encoding to get files for comparison with ffmpeg:

- **XVIDGPU_DEBUG_VOL_DUMP** — path to write raw VOL bytes (from first byte after 0x20 to end of VOL), e.g. `vol_raw.bin`.
- **XVIDGPU_DEBUG_VOL_POSITIONS** — path to write a table of field names and bit positions (`field_name\tbits_written` per line), e.g. `vol_positions.txt`.

Example (PowerShell):

```powershell
$env:XVIDGPU_DEBUG_VOL_DUMP = "vol_raw.bin"
$env:XVIDGPU_DEBUG_VOL_POSITIONS = "vol_positions.txt"
.\build\encode_demo.exe encoded.bin 1
```

Then compare `vol_positions.txt` with ffmpeg's `get_bits_count()` at each step when decoding the same stream.

## Alignment options (Mpeg4VolWriteOptions)

- **use_explicit_align_byte** (default: false)  
  When **false**, no extra bytes after 0x20; **start_new_byte()** so first VOL bit at 96. When **true**, one alignment byte after 0x20 (for decoders that expect different alignment).

- **extra_bit_before_first_marker** (0 or 1)  
  If 1, one zero bit is written before the first marker for alignment tests.

## Complexity estimation

We write **complexity_estimation_disable = 1** so the decoder skips the complexity block. With correct VOL alignment, FFmpeg should skip it and not report "Invalid Complexity estimation method 2".

## "Header damaged" and 0 frames (stream copy)

When the VOL is accepted (correct dimensions, no marker errors) but ffmpeg reports **"header damaged"** and **"Output file is empty"** with `-c copy`, the decoder has marked the stream as damaged and does not output packets.

**Причина не в `resync_marker_disabled = 1`.** Декодер помечает поток как повреждённый из‑за того, что сразу после заголовка VOP идёт не то, что он ожидает.

По стандарту после **vop_coded** должен идти **слой макроблоков**: для каждого макроблока — `macroblock_address_increment` (VLC), затем `mb_type`, затем данные блоков в стандартном VLC (таблицы DCT-коэффициентов H.263/MPEG‑4). У нас же после VOP header идут только «сырые» коэффициенты блоков (свой формат: 9 бит DC, потом run/level фиксированной длины). Декодер читает первые биты как **macroblock_address_increment** (VLC), получает мусор, сбивается и выставляет "header damaged".

Other possible causes:

1. **Decoder fails on first VOP/slice** — Our block data uses a **simplified** fixed-length coding (DC 9-bit, run/level 6/9 bits), not the full MPEG-4 Part 2 VLC. The decoder may fail when parsing the first block and set the damaged flag.
2. **Reserved/consistency checks** — Some builds set "header damaged" on reserved-bit or internal consistency failures.

**Things to try:**

- **Re-encode** (to see if any frames decode at all):
  ```bash
  ffmpeg -y -f m4v -i encoded.bin -c:v mpeg4 -pix_fmt yuv420p out_decoded.mp4
  ```
  If this produces frames, the decoder can decode our stream; the empty output with `-c copy` may be due to the damaged flag. If it still gives 0 frames, the decoder is failing on our VOP/block syntax and we need to align block coding with MPEG-4 Part 2 VLC.

- **Error concealment** (sometimes allows output despite damage):
  ```bash
  ffmpeg -y -f m4v -i encoded.bin -c copy -error_concealment 1 out.mp4
  ```

For full compatibility (decode + copy without "header damaged"), the bitstream after the VOP header must follow the MPEG-4 Part 2 macroblock layer:

1. **Macroblock layer** — For each macroblock the decoder expects:
   - `macroblock_address_increment` (VLC; first MB = 1, often code "1")
   - `mb_type` (I-frame intra has a specific code)
   - Optionally `coded_block_pattern` (cbp)
   - Then 6 blocks (4 Y + 1 Cb + 1 Cr) with **standard DCT coefficient VLC** (H.263/MPEG-4 T-coefficient tables), not fixed-length run/level.

2. **Current code** — `write_intra_block()` and the encoder write raw blocks (DC 9-bit + fixed 6/9-bit run-level) with **no** macroblock_address_increment or mb_type. The decoder therefore misparses the first bits as VLC and sets "header damaged".

3. **Fix** — Implement in `mpeg4_syntax.cpp` (and encoder loop):
   - Before each macroblock: write `macroblock_address_increment` VLC (see H.263/ISO 14496-2 or ffmpeg's `h263.c`/`mpeg4video.c` for tables).
   - Write `mb_type` for intra (e.g. I_4x4 or I_8x8 depending on profile).
   - Replace `write_intra_block()` with a version that outputs DCT coefficients using the standard intra DC/AC VLC tables (and escape codes for large levels).

### Пошаговый план реализации (макроблоки + VLC блоков)

Чтобы битстрим соответствовал синтаксису MPEG‑4 и ffmpeg перестал выставлять "header damaged":

1. **Один макроблок с правильным VLC**  
   Перед данными первого (и пока единственного) макроблока писать:  
   - VLC для `macroblock_address_increment` (для первого макроблока — обычно код «1»);  
   - VLC для `mb_type` (интра в I‑VOP).  
   Затем один блок (или все 6 блоков одного макроблока) в стандартном формате: коэффициенты DCT через intra DC/AC VLC (H.263/MPEG‑4 Part 2) и при необходимости escape-коды для больших уровней. Проверить, что ffmpeg перестаёт выдавать "header damaged" и декодирует один макроблок.

2. **Цикл по всем макроблокам**  
   Для каждого макроблока кадра: писать `macroblock_address_increment` (разница адресов от предыдущего), `mb_type`, при необходимости `coded_block_pattern`, затем 6 блоков в стандартном VLC. Убедиться, что декодер обрабатывает весь кадр.

3. **Замена кодирования блоков на стандартные таблицы**  
   Полностью заменить текущее `write_intra_block()` (9 бит DC + фиксированные run/level) на вывод коэффициентов по таблицам intra DC/AC VLC и escape-кодам. Свериться с ISO/IEC 14496-2 или реализацией в ffmpeg (`h263.c`, `mpeg4video.c`).

## Summary

- Default: 0 alignment bytes after 0x20; **start_new_byte()** so first VOL bit at 96; markers at 113, 151, 165; **fixed_vop_time_increment** uses 5 bits for 25 fps (av_log2(24)+1).
- Use **XVIDGPU_DEBUG_STREAM_HEAD=1** to dump first 24 bytes and bit112/bit113.
- Use **scripts/compare_vol_with_ffmpeg.ps1** to compare with an FFmpeg-generated reference.
- Use **XVIDGPU_DEBUG_VOL_DUMP** and **XVIDGPU_DEBUG_VOL_POSITIONS** for detailed VOL comparison.
- "Header damaged" + 0 frames: try re-encode or error_concealment; full fix may require MPEG-4 VLC for blocks.
