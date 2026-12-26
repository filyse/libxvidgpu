xvidgpu 0.41.0 — portable (Windows x64)

Что внутри
  xvidgpuGUI.exe   окно: вход, AVI, прогресс
  xvidgpuC.exe     CLI как NVEncC
  xvidgpu.dll      кодер MPEG-4 Part 2 (XviD)
  avcodec/avformat декод контейнера в процессе (гибрид NVDEC + CPU) и MP3 192 kbps параллельно с видео
  ffmpeg/ffprobe   резервный пайп при ручном --fps или XVIDGPU_FFMPEG_PIPE=1

Запуск
  Скопируй всю папку целиком. Не отделяй exe от dll.
  xvidgpuGUI.exe
  В GUI по умолчанию отмечено «Чище движение». Сними галочку для базового режима.
  CUDA учитывает движение, яркость и контраст блоков 8×8. При уменьшении кадра
  оставь fps равным 0. Встроенный CUDA-фильтр применит Lanczos3 к яркости
  и скорректирует резкость по окрестности 5×5. Шумоподавления нет.
  В первой строке журнала при этом появится «CUDA Lanczos3 Y».
  В CLI для этого режима добавь --motion-quality. Битрейт и размеры кадра задаются как обычно.
  Кнопка «Стоп» или Esc прерывает кодирование. После успешного завершения в окне остаётся средняя скорость в FPS.
  xvidgpuC.exe -i episode.mkv -o episode.avi --output-res 720x400 --cbr 1500 --gop-len 100 --motion-quality
  B-VOP по умолчанию 2 (--bframes 0 = только I/P).

Требования
  Windows 10/11 x64.
  NVIDIA + свежий Game Ready / Studio драйвер — для CUDA ME и NVDEC.
  Без NVIDIA энкодер стартует, ME/decode идут на CPU (медленнее).
  CUDA Toolkit и Visual Studio на целевой машине не нужны.
  NVENC не используется: в диспетчере Video Encode = 0% — так и должно быть.

Сборка с ускорением CUDA для P/B-кадров. Скорость зависит от исходного видео и нагрузки на GPU. Для проверки этапов кодирования задай XVIDGPU_PROF=1.

Документация и проверка
  xvidgpuC.exe --version
  docs/SPEC.md — спецификация и команды проверки AVI.
  docs/API.md — интерфейс C и режимы кодирования.
  Лицензии и авторство — LICENSE, THIRD_PARTY_NOTICES.md и папка LICENSES.
  Исходники выпуска — https://github.com/filyse/libxvidgpu/tree/v0.41.0
