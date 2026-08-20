# libxvidgpu

Программный кодер MPEG-4 Part 2 (ASP) с GPU-ускорением motion estimation. Выход — elementary bitstream или AVI FourCC XVID. NVENC этот формат не кодирует.

## Language

**Encoder**:
Контекст кодирования: параметры сессии, состояние VOL/VOP и выбранный GPU-бэкенд. Один Encoder — один поток кадров.
_Avoid_: codec, session, context (слишком широко)

**Frame**:
Один входной кадр в планарном YUV 4:2:0 (I420): плоскости Y, U, V и их stride.
_Avoid_: picture, image, buffer

**Bitstream**:
Элементарный поток MPEG-4 Part 2 Visual. Кадровый API отдаёт его как есть; job API кладёт VOP в AVI (FourCC XVID).
_Avoid_: stream, packet, file

**VOL** (Video Object Layer):
Заголовок последовательности: разрешение, тайминг, профиль, флаги синтаксиса. Пишется один раз в начале сессии.
_Avoid_: SPS, sequence header (это H.264)

**VOP** (Video Object Plane):
Один закодированный кадр в битстриме: заголовок + слой макроблоков.
_Avoid_: NAL, access unit, packet

**I-VOP / P-VOP / B-VOP**:
Тип VOP: только intra; предсказание от прошлого; предсказание от прошлого и будущего. Encoder пишет I/P, и B при `max_bframes>0` (ASP, decode order). MediaInfo BVOP — только если B реально есть.
_Avoid_: I-frame / P-frame как синонимы синтаксиса (кадр — вход, VOP — выход)

**Macroblock**:
Блок 16×16 яркости плюс 8×8 Cb и 8×8 Cr: 6 блоков 8×8 (4Y + Cb + Cr). Единица адресации и заголовка в VOP.
_Avoid_: tile, CTU, superblock

**Block**:
Один блок 8×8 отсчётов или коэффициентов DCT. Шесть блоков составляют Macroblock.
_Avoid_: patch, window

**Residual**:
Разность между текущим блоком и предсказанием. Для I-VOP предсказание — константа 128.
_Avoid_: error, difference

**DCT**:
Дискретное косинусное преобразование 8×8 над Residual. Горячий путь — CPU SIMD. CUDA-ядро есть, на 720×400 не вызывается.
_Avoid_: transform (слишком обще)

**Quantizer**:
Целое `vop_quant` 1–31, одно на VOP. Intra/inter — H.263 (VOL `quant_type=0`), DC — таблицы MPEG-4.
_Avoid_: QP (это H.264/HEVC), qscale как синоним API

**VLC**:
Переменной-длины коды MPEG-4 / H.263 для DC, run-level AC, MCBPC, CBPY. Только CPU.
_Avoid_: CABAC, CAVLC (это H.264), entropy (слой, не единица)

**Motion Estimation**:
Поиск вектора между текущим и опорным кадром. CUDA: full-search step-2 ±48, integer refine, half-pel. CPU SAD — fallback.
_Avoid_: search, matching

**Motion Vector**:
Смещение в **half-pel** единицах битстрима. MC сдвигает на `>>1`, дробная часть — H.263 chroma `dxy`.
_Avoid_: offset, displacement, «integer-only» (это уже не так)

**GpuBackend**:
Внутренний порт: alloc / copy / ME / optional DCT. Адаптеры — CUDA и Null.
_Avoid_: GPU engine, device, accelerator, NVENC

**Rate Control**:
1-pass ABR: стартовый q из bpp, шаг q ограничен. Если P-VOP слишком дешёвые — extra intra MB. VBV нет.
_Avoid_: CBR, CRF (другие режимы). CLI `--cbr` здесь значит «цель ABR».

**Compatibility**:
Битстрим читает сторонний декодер (ffmpeg, XviD, DivX) без «header damaged» и с верными width/height/fps.
_Avoid_: compliance, matching ffmpeg byte-for-byte

**Start code**:
Выровненная на байт последовательность `00 00 01 xx` (VOS 0xB0, VO 0xB5, VOL 0x20, VOP 0xB6, userdata 0xB2).
_Avoid_: magic, sync word
