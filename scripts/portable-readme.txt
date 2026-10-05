xvidgpu 0.4.0 — portable (Windows x64)

Что внутри
  xvidgpuGUI.exe   окно: вход, AVI, прогресс
  xvidgpuC.exe     CLI как NVEncC
  xvidgpu.dll      кодер MPEG-4 Part 2 (XviD)
  ffmpeg/ffprobe   декод контейнера (NVDEC если есть драйвер) и mux MP3

Запуск
  Скопируй всю папку целиком. Не отделяй exe от dll.
  xvidgpuGUI.exe
  xvidgpuC.exe -i episode.mkv -o episode.avi --output-res 720x400 --cbr 1500 --gop-len 100
  B-VOP по умолчанию 2 (--bframes 0 = только I/P).

Требования
  Windows 10/11 x64.
  NVIDIA + свежий Game Ready / Studio драйвер — для CUDA ME и NVDEC.
  Без NVIDIA энкодер стартует, ME/decode идут на CPU (медленнее).
  CUDA Toolkit и Visual Studio на целевой машине не нужны.
  NVENC не используется: в диспетчере Video Encode = 0% — так и должно быть.

Не обещаем ровный FPS на всём ролике: лёгкие сцены ~470, тяжёлые ~320 (720x400 / 1500 kbps).
