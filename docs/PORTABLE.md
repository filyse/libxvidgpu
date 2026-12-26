# Portable Windows pack

Цель: папка, которую можно скопировать на другой Windows x64 без CUDA Toolkit, без Visual Studio и без установленного ffmpeg.

## Что внутри `dist/xvidgpu-portable/`

| Файл | Зачем |
|------|--------|
| `xvidgpuGUI.exe`, `xvidgpuC.exe`, `xvidgpu.dll` | кодер |
| `msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`, `vcomp140.dll` | MSVC + OpenMP |
| `ffmpeg.exe`, `ffprobe.exe` + `av*.dll` / `sw*.dll` | декод MKV/MP4 и параллельный MP3 192 kbps |

Архив содержит [спецификацию](SPEC.md), документацию, заголовок C API и уведомления о лицензиях. Версию можно проверить командой `xvidgpuC.exe --version`. Для контроля архива сравните `Get-FileHash .\xvidgpu-portable.zip -Algorithm SHA256` с `xvidgpu-portable.zip.sha256`.

CUDA runtime вшит в `xvidgpu.dll` (статический `cudart`). `nvcuda.dll` даёт драйвер NVIDIA, его нельзя легально/полезно класть в папку. Без драйвера DLL всё равно грузится: `create_cuda_backend()` возвращает `nullptr`, путь CPU.

UCRT (`api-ms-win-crt-*`) уже есть в Windows 10/11.

## Сборка пакета

```powershell
# среда VS + CUDA 13.3, не запускать build.ps1
cmake --build C:\Scripts\Project\Active\libxvidgpu\build-cuda
powershell -File C:\Scripts\Project\Active\libxvidgpu\scripts\pack-portable.ps1
```

Упаковщик берёт shared-сборку из `FFMPEG_BIN` (по умолчанию `C:\FFmpeg\bin`) и `LICENSE.txt` из каталога над `bin`. В `LICENSES/FFmpeg-build.txt` записывается вывод `ffmpeg -version`. Папка `dist/xvidgpu-portable` пересоздаётся при упаковке.

Job ищет ffmpeg рядом с `xvidgpu.dll`, затем `ffmpeg\`, `bin\`, затем `C:\FFmpeg\bin`, затем PATH.

## Чего пакет не делает

- Не работает на Linux / macOS / ARM.
- Не делает Video Encode в диспетчере задач (это NVENC, его нет).
- Скорость зависит от нагрузки и исходника. См. [замеры для 720×400 и других размеров](STATUS.md).
