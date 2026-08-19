# Свой C API «кадр → байты», не клон ABI libxvid

Публичный шов — `xvidgpu.h`: create / encode / flush / destroy. Вход — `xvidgpu_frame` (I420), выход — буфер Bitstream. Это глубокий модуль: вызывающему не нужны VOL, VLC и GPU.

ABI libxvid (`xvid_encore` + plugin-колбэки) не копируем. Обёртка «как libxvid» или плагин ffmpeg — отдельные адаптеры снаружи, когда Compatibility и качество I/P уже стабильны.

**Status:** accepted (2026-08-20: добавлен `xvidgpu_encode_file`, версия 0.1.0)

## Consequences

- Подставить библиотеку в ffmpeg нельзя простой заменой `.dll`; нужна своя обёртка.
- Внутренний рефактор Encoder не двигает публичный интерфейс.
- Тесты совместимости идут через тот же C API, что и демо.
