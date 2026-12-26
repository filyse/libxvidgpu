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
| `test_version` | `xvidgpuC --version` совпадает с CMake | Свойства файлов Windows |
| `test_job` | Флаги, отмена до запуска, во время работы и на последнем кадре, удаление файла, смена размера контейнера | Скорость полного выпуска |
| `test_bvop` | B-VOP, NTSC, число декодированных кадров, совпадение путей выбора P и смена контраста | Субъективное качество |

## Проверка portable

Распакуйте ZIP в пустую папку и выполните [проверку AVI](SPEC.md#проверка-результата). Проверьте совпадение `xvidgpuC --version` и версий файлов EXE и DLL. В GUI прервите длинное задание кнопкой «Стоп» или Esc. Убедитесь, что незавершённый файл удалён и следующее задание можно запустить без перезапуска окна. При сравнении кадров учитывайте задержку B-VOP.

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

Для сравнения с [замерами 0.42.0](STATUS.md) используйте 720×400, 1500 кбит/с, GOP 100, до двух B-кадров, исходную частоту и режим качества. Время чтения, декодирования и обработки звука входит в полный проход.

## Отладка битстрима

```powershell
$env:XVIDGPU_DEBUG_VOL_DUMP = "vol_raw.bin"
$env:XVIDGPU_DEBUG_VOL_POSITIONS = "vol_positions.txt"
.\build-cuda\encode_demo.exe encoded.bin 1
```

Позиции полей: [ffmpeg_vol_positions.md](ffmpeg_vol_positions.md). Не крутить alignment «пока зелёный» без строки в [BITSTREAM_LAYOUT.md](BITSTREAM_LAYOUT.md).

## Что не тестировать моками

Compatibility идёт через C API и ffmpeg. Null-адаптер даёт CPU-путь без GPU.

## Проверка реконструкции P

Из рабочей папки запустите `scripts/check-reconstruction.ps1 -Bin <каталог с xvidgpuC.exe>` с FFmpeg в PATH. Проверка сравнивает 48 исходных опор кодера с декодированными кадрами при `-idct xvid` и выводит число выбранных INTER4V. Временные YUV и журнал остаются в отдельной папке `recon-*` для анализа.
