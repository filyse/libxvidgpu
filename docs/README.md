# Документация libxvidgpu

| Документ | Зачем |
|----------|--------|
| [../CONTEXT.md](../CONTEXT.md) | Словарь: Encoder, VOP, Compatibility, GpuBackend |
| [SPEC.md](SPEC.md) | Спецификация 0.46.0, вход, выход и ограничения |
| [releases/v0.46.0.md](releases/v0.46.0.md) | Изменения с 0.41.0, запуск и проверка архива |
| [releases/v0.42.0.md](releases/v0.42.0.md) | Изменения режима качества |
| [releases/v0.41.0.md](releases/v0.41.0.md) | Введение режима «Чище движение» |
| [STATUS.md](STATUS.md) | Замеры качества и скорости, методика сравнения |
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
| [../LICENSE](../LICENSE) и [уведомления](../THIRD_PARTY_NOTICES.md) | MIT и компоненты LGPL |

Старт с нуля: корневой [README](../README.md) → [STATUS.md](STATUS.md) → BUILD → TESTING. Дальше — ROADMAP P6.
