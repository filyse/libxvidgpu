# FFmpeg 6.0 VOL bit positions (inferred from error messages)

This document records the bit positions that FFmpeg 6.0 (e.g. gyan.dev essentials build) uses when parsing the VOL header in `decode_vol_header`. Inferred from the messages "Marker bit missing at 113 / 151 / 165" and "Invalid Complexity estimation method 2".

## Where FFmpeg counts from

- The decoder reads the bitstream from the start. After finding the VOL start code `0x00 0x00 0x01 0x20`, it continues reading bits.
- **First VOL bit**: FFmpeg expects the first bit of the VOL header (random_accessible_vol) at **bit 96** (0-based). So it does *not* treat the LSB of the `0x20` byte as the first VOL bit; it expects a full byte after the start code, and the first bit of that byte is at 96. So we must output 12 bytes (three start codes) then one alignment byte (e.g. 0x00), then the first VOL bit in that byte → bit 96.
- **Marker before time_increment_resolution**: Expected at **113** (reported as "Marker bit missing at 113"). So 0-based position 113. That is 96 + 17 (random_accessible_vol + video_object_type 8 + is_object_layer 1 + aspect_ratio 4 + vol_control 1 + shape 2) = 113. So first VOL bit at 96 is consistent.
- **Marker before height**: Expected at **151** (0-based 151). So 96 + 55 = 151 (after shape, markers, time_increment_resolution, fixed_vop_rate, fixed_vop_time_increment, marker, width).
- **Marker after height**: Expected at **165** (0-based 165). So 96 + 69 = 165.
- **Complexity estimation**: "Invalid Complexity estimation method 2" and "Marker bit missing at 202" suggest that after vol_quant_type, FFmpeg reads the complexity block. If it reads 2 bits as "method" first, our bits 1,0 (complexity_disable=1, resync_marker_disabled=0) are interpreted as method=2. So we must ensure complexity_estimation_disable=1 is written so that FFmpeg skips the rest of the complexity block (and does not read "method").

## Expected field order and bit counts (from start of stream to end of VOL)

| Bit range (0-based) | Field |
|---------------------|--------|
| 0–95 | Start codes (0xB0, 0xB5, 0x20) = 12 bytes |
| 96 | random_accessible_vol |
| 97–104 | video_object_type_indication (8 bits) |
| 105 | is_object_layer_identifier |
| 106–109 | aspect_ratio_info (4 bits) |
| 110 | vol_control_parameters |
| 111–112 | shape (2 bits) |
| 113 | marker_bit (before time_increment_resolution) |
| 114–129 | time_increment_resolution (16 bits) |
| 130 | marker_bit (before fixed_vop_rate) |
| 131 | fixed_vop_rate |
| 132–(132+tincr_bits-1) | fixed_vop_time_increment |
| next | marker_bit (before width) |
| next+1..next+13 | width (13 bits) |
| next+14 | marker_bit (before height) |
| ... | height (13 bits), marker (after height), progressive_sequence, obmc_disable, vol_sprite_usage, not_8_bit, vol_quant_type |
| then | complexity_estimation_disable (1 bit); if 1, skip complexity block |
| then | resync_marker_disabled, data_partitioning, scalability |

## FFmpeg encoder reference (mpeg4videoenc.c)

In FFmpeg n6.0, `mpeg4_encode_vol_header()` writes start codes as `put_bits(16, 0); put_bits(16, 0x120);` for the VOL (i.e. no extra byte after the 4-byte start code). So the first VOL bit is written at the next bit position (bit 96 if counting from 0). The decoder in the same codebase, however, may count from the LSB of the `0x20` byte (bit 95) when reporting "Marker at 151/165". So for gyan.dev and similar builds that expect markers at 151/165, we use **no** extra byte and put the first VOL bit in the **LSB of the 0x20 byte** (`put_bit_in_lsb(0)`), giving first bit at 95 and markers at 150/164 (0-based) = 151/165 (1-based).

## Conclusion for our encoder

- By default: **do not** add an alignment byte. Write the first VOL bit in the **LSB of the 0x20 byte** (`put_bit_in_lsb(0)`), so the first VOL bit is at 95 and markers fall at 151/165 (1-based).
- Optionally use `use_explicit_align_byte = true` or `push_byte(0)` for builds that expect first bit at 96.
- Keep complexity_estimation_disable = 1 so the decoder skips the complexity block.
