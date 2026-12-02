# MPEG-4 Part 2 encoding pipeline (libxvidgpu)

Факт в коде на 0.36.2. Словарь: [CONTEXT.md](../CONTEXT.md). Швы: [ARCHITECTURE.md](ARCHITECTURE.md).

## Сейчас в коде

I-VOP, P-VOP и B-VOP. P: CUDA (или CPU) ME → MC → residual → CPU DCT → H.263 quant → VLC → Walken IDCT recon. AVI FourCC XVID. Аудио — CBR MP3 192 kbps, кодируется параллельно с видео и пишется в тот же AVI (`01wb`). Если параллельный lame не стартовал, остаётся прежний mux через ffmpeg после видео.

## Encoding stages

1. **Motion Estimation** — 16×16, range 48, half-pel в битстриме. GPU, если есть device.
2. **Motion Compensation** — pred по MV, residual = current − pred. CPU SIMD.
3. **DCT 8×8** — CPU (горячий путь). CUDA-ядро не зовётся: residual уже на хосте.
4. **Quantization** — `vop_quant` 1–31, H.263 intra/inter.
5. **Entropy coding** — VLC на CPU. Не переносить на GPU ([ADR-0004](adr/0004-cpu-entropy-gpu-compute.md)).
6. **Bitstream packing** — VOS/VO/VOL/userdata/VOP/MB.

## Reference

- ISO/IEC 14496-2, ASP.
- Ориентир совместимости: ffmpeg / XviD читают поток. Не цель — байт-в-байт с libxvid.
- userdata `xvidgpu <version>` → MediaInfo Writing library. FourCC в AVI по-прежнему `XVID`.

## Проверка

```bash
ffmpeg -i encoded.avi -f null -
```

Сырой поток: `ffmpeg -f m4v -i encoded.bin -f null -`.
