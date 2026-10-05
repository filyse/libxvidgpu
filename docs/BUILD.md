# Building and using libxvidgpu

Контракт API — [API.md](API.md). Проверки — [TESTING.md](TESTING.md). Чужой ПК без тулчейна — [PORTABLE.md](PORTABLE.md).

## Requirements

- CMake 3.16+
- Visual Studio 2022 Build Tools (C++), `vcvars64.bat`
- CUDA Toolkit **13.3** для GPU-сборки
- Ninja (генератор CUDA на Windows)
- ffmpeg в `C:\FFmpeg\bin` или PATH (тесты Compatibility и job)

```powershell
winget install Kitware.CMake
winget install Ninja-build.Ninja
winget install Microsoft.VisualStudio.2022.BuildTools --override "--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

CUDA: [toolkit](https://developer.nvidia.com/cuda-downloads). `CUDAToolkit_ROOT` или `CUDA_PATH`.

## Инкремент (повседневный путь)

Рабочая конфигурация: каталог **`build-cuda`**, Ninja + vcvars + CUDA 13.3.

```powershell
cmd /c "call ""C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"" && cmake --build C:\Scripts\Project\Active\libxvidgpu\build-cuda"
```

Не запускай `build.ps1` для правки `.cpp` — скрипт удаляет CMake-кэш и `xvidgpu.dir`. Не удаляй `build-cuda` «для чистоты».

Перед линковкой закрой `xvidgpuGUI.exe` — он держит `xvidgpu.dll`.

## Полная пересборка

Из корня репо, если кэша ещё нет:

```powershell
.\build.ps1
```

Или вручную в среде vcvars:

```powershell
cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DCUDAToolkit_ROOT="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3" -S . -B build-cuda
cmake --build build-cuda
```

CPU-only:

```powershell
cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=OFF -S . -B build-cpu
cmake --build build-cpu
```

nvcc arch: `75` и `89`.

## Цели

| Цель | Роль |
|------|------|
| `xvidgpu` | DLL |
| `xvidgpuC` | CLI |
| `xvidgpuGUI` | Win32 GUI |
| `encode_demo` | сырой elementary |
| `test_*` | ctest |

```powershell
ctest --test-dir build-cuda --output-on-failure
```

## Использование после сборки

```powershell
cd build-cuda
.\xvidgpuC.exe -i clip.mkv -o clip.avi --output-res 720x400 --cbr 1500 --gop-len 100
.\xvidgpuGUI.exe
.\encode_demo.exe encoded.bin 25 1500
ffmpeg -f m4v -i encoded.bin -c copy out.avi
```

`--fps` по умолчанию как в источнике. `--cbr` здесь — цель 1-pass ABR.

Портативная папка:

```powershell
powershell -File scripts\pack-portable.ps1
```

## Limitations

- Ширина/высота кратны 16.
- B-VOP: `--bframes N`. VBV нет.
- Video Encode в диспетчере = 0% (не NVENC).
