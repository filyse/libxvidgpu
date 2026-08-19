# Testing

Два уровня: «библиотека не падает» и «декодер читает Bitstream». Второй важнее.

## Автоматические (ctest)

```powershell
ctest --test-dir build-cuda --output-on-failure
```

Нужен `ffmpeg` / `ffprobe` в PATH.

| Тест | Что доказывает | Чего не доказывает |
|------|----------------|-------------------|
| `tests_runner` | create + encode 720×400 даёт ненулевой I-VOP | ffmpeg это съест |
| `test_bitstream` | в байтах есть `00 00 01` | корректный VOL/VOP/MB |
| `test_dct` | CPU DCT→IDCT, ошибка ≪ 1 | integer-DCT XviD |
| `test_sizes` | ffmpeg, много размеров, `err_mb=-1` | PSNR |
| `test_compat` | GOP 160×128 и 720×400 | байт-в-байт с libxvid |
| `test_ratecontrol` | 800/1500/3000 kbps ±30% | VBV / CBR |
| `test_job` | `encode_file` → AVI, 5 кадров, progress на каждый кадр | скорость эпизода |

## Ручной контур Compatibility

```powershell
.\build-cuda\encode_demo.exe our.bin 1
ffmpeg -hide_banner -f m4v -i our.bin -f null -
```

Эталон заголовка (слой MB у ffmpeg другой):

```powershell
ffmpeg -y -f lavfi -i "color=c=black:s=720x400:r=25" -frames:v 1 -c:v mpeg4 -f m4v ref_ffmpeg.bin
.\scripts\compare_vol_with_ffmpeg.ps1 our.bin ref_ffmpeg.bin
```

Эпизод (качество + скорость): 720×400, 1500 kbps, GOP 25, fps источника. Ожидаемые цифры — [STATUS.md](STATUS.md). `hard80.y4m`: Y PSNR не ниже ~35.6 после правок ME/skip.

## Отладка битстрима

```powershell
$env:XVIDGPU_DEBUG_VOL_DUMP = "vol_raw.bin"
$env:XVIDGPU_DEBUG_VOL_POSITIONS = "vol_positions.txt"
.\build-cuda\encode_demo.exe encoded.bin 1
```

Позиции полей: [ffmpeg_vol_positions.md](ffmpeg_vol_positions.md). Не крутить alignment «пока зелёный» без строки в [BITSTREAM_LAYOUT.md](BITSTREAM_LAYOUT.md).

## Что не тестировать моками

Compatibility идёт через C API и ffmpeg. Null-адаптер даёт CPU-путь без GPU.
