# VLC и упаковка Bitstream остаются на CPU

Синтаксис MPEG-4 (VOL/VOP/MB, VLC, start codes) пишется на CPU в `BitstreamWriter`. GPU считает ME. DCT и квантизация на 720×400 остаются на CPU: residual уже на хосте.

Перенос VLC на GPU дал бы мало: поток бит последовательный, таблицы ветвятся, выигрыш упирается в Compatibility и отладку с ffmpeg. Пока цель — корректный Bitstream, а не «весь пайплайн на device».

**Status:** accepted (2026-08-20: ME на GPU, VLC по-прежнему CPU)
