# Документация libxvidgpu

| Документ | Зачем |
|----------|--------|
| [../CONTEXT.md](../CONTEXT.md) | Словарь: Encoder, VOP, Compatibility, GpuBackend |
| [STATUS.md](STATUS.md) | Снимок 0.4.1 и замер 0.7.0: скорость, качество, инварианты |
| [PORTABLE.md](PORTABLE.md) | Папка exe+dll+ffmpeg для чужой машины |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Швы, модули, поток кадра |
| [ROADMAP.md](ROADMAP.md) | P0…P6: что закрыто и что дальше |
| [API.md](API.md) | Контракт `xvidgpu.h` |
| [BUILD.md](BUILD.md) | Сборка, CLI, install |
| [TESTING.md](TESTING.md) | ctest и проверка через ffmpeg |
| [DEVELOPMENT.md](DEVELOPMENT.md) | Куда класть правки |
| [FORMAT.md](FORMAT.md) | Этапы MPEG-4 Part 2 как в коде |
| [DEBUGGING_FFMPEG.md](DEBUGGING_FFMPEG.md) | VOL/VOP vs ffmpeg, env-дампы |
| [BITSTREAM_LAYOUT.md](BITSTREAM_LAYOUT.md) | Журнал hex-сравнения с эталоном |
| [ffmpeg_vol_positions.md](ffmpeg_vol_positions.md) | Ожидаемые bit positions маркеров |
| [adr/](adr/) | Решения: не NVENC, свой C API, GpuBackend, CPU VLC |
| [../LICENSE](../LICENSE) | MIT |

Старт с нуля: корневой [README](../README.md) → [STATUS.md](STATUS.md) → BUILD → TESTING. Дальше — ROADMAP P6.
