# Public API

Единственный заголовок для вызывающего: [`include/xvidgpu.h`](../include/xvidgpu.h). Внутренние `src/*.hpp` и `gpu/` не ставить в include path приложения.

## Жизненный цикл

```c
xvidgpu_params p = {0};
p.width = 720;
p.height = 400;
p.bitrate_kbps = 1500;
p.fps_num = 25;
p.fps_den = 1;

xvidgpu_encoder *enc = xvidgpu_encoder_create(&p);
if (!enc) return -1;

xvidgpu_frame fr = { y, u, v, stride_y, stride_u, stride_v };
xvidgpu_output out = {0};
if (xvidgpu_encode(enc, &fr, &out) == 0 && out.size)
    fwrite(out.data, 1, out.size, fp);  /* скопировать до следующего encode */

xvidgpu_output tail = {0};
while (xvidgpu_flush(enc, &tail) == 0 && tail.size)
    fwrite(tail.data, 1, tail.size, fp);
xvidgpu_encoder_destroy(enc);
```

`xvidgpu_version()` возвращает `"0.46.0"`, `xvidgpu_backend_name()` сообщает `"cuda"` или `"cpu"`.

## Качество в движении

`xvidgpu_encoder_create_ex(&params, XVIDGPU_MOTION_QUALITY)` и `xvidgpu_encode_file_ex(&job, XVIDGPU_MOTION_QUALITY)` включают настройку для одного кодера или задания. Значение флагов 0 сохраняет поведение `xvidgpu_encoder_create` и `xvidgpu_encode_file`. Незнакомые биты отклоняются до открытия выходного файла. Размеры структур C API не изменились.

В GUI флажок «Чище движение» установлен при запуске. В CLI добавьте `--motion-quality`. Целевой битрейт, частота кадров, GOP и формат выхода задаются прежними параметрами.

Флаг влияет на распределение битов между кадрами и на квантование inter P/B в CUDA. При уменьшении кадра во встроенном CUDA-ресайзере флаг включает Lanczos3 по яркости и адаптивное усиление деталей 5×5. `XVIDGPU_NO_SHARP=1` отключает усиление деталей и сохраняет Lanczos3. Для этого пути оставьте `job.params.fps_num = 0`. Явная частота кадров запускает внешний пайп с собственным фильтром. Усиление деталей ослабляется при локальном изменении яркости. На CUDA для основного inter-предсказания P и INTER4V применяется trellis по пяти последним ненулевым коэффициентам яркости вне первых шести позиций zigzag.

В файловом API с флагом качества, ненулевым битрейтом, B-кадрами и площадью кадра до 414 720 пикселей включительно очередь ожидает до 16 дополнительных кадров. Это увеличивает задержку первого результата и требует ещё около 6,6 МиБ для I420 при 720×400. На конце файла или у границы `job.frames` используется доступная часть окна. В кадровом API `xvidgpu_encode` нет этого ожидания и ресайза. Сигнатуры, структуры и значения флагов сохранены.

## Файл + прогресс (как NVEncC)

Пайплайн может вызывать CLI `xvidgpuC` (тот же разбор `%` и `N/M frames`, что у NVEncC) или C API `xvidgpu_encode_file`:

```c
void on_log(void *u, const char *line) { fprintf(stderr, "%s\n", line); }
void on_progress(void *u, double percent, unsigned frame, unsigned total,
                 double fps, double eta_sec, unsigned long long bytes) { /* GUI */ }

xvidgpu_job job = {0};
job.input_path = "clip.y4m";   /* или raw I420 + params.width/height + frames */
job.output_path = "clip.avi";   /* .avi = RIFF/XVID; .m4v = сырой elementary */
job.params.bitrate_kbps = 1500;
job.log = on_log;
job.progress = on_progress;
job.should_stop = my_stop;      /* необязательно: int my_stop(void *u) */
xvidgpu_encode_file(&job);      /* 0, XVIDGPU_STOPPED (-13) или другая ошибка < 0 */
```

`should_stop` опрашивается из потока кодирования перед началом работы, между кадрами и во время ожидания входных кадров и параллельного MP3. При ненулевом ответе кодер завершает задание, удаляет недописанный файл и возвращает `XVIDGPU_STOPPED`. Если параллельный MP3 не стартовал, стоп проверяется ещё раз перед склейкой звука после видео.

Строка лога (парсит MPW так же, как NVEncC):

```
[ 12.5%] 3/25 frames: 45.20 fps, remaining 0:00:01, 0.12 MB
```

CLI:

```
xvidgpuC --version
xvidgpuC -i clip.mkv -o clip.avi --output-res 720x400 --cbr 1500 --motion-quality
xvidgpuC -i clip.y4m -o clip.avi --cbr 1500
xvidgpuC -i clip.yuv -o clip.avi --output-res 720x400 --fps 25 --cbr 1500 -f 25
```

H.264/HEVC/AV1 по-прежнему NVEncC. `xvidgpuC --codec h264` завершится с ошибкой.

Для AVI с аудио по умолчанию параллельно с видео кодируется MP3 192 кбит/с 48 кГц. При невозможности запустить параллельное кодирование предусмотрена резервная склейка через FFmpeg после видео. `XVIDGPU_NO_AUDIO=1` оставляет только видео.

Кадровый `encode` контейнер не пишет: VOL + VOP в `out->data`.

## Параметры

| Поле | Смысл | Сейчас |
|------|--------|--------|
| `width`, `height` | Пиксели кадра | Обязательны; должны быть кратны 16 |
| `bitrate_kbps` | Цель 1-pass ABR | q на VOP + intra-refresh в P-VOP; 0 → фиксированный q=8 |
| `fps_num`, `fps_den` | Частота | VOL `time_increment_resolution`. В `encode_file` 0/0 = как в источнике (без `-r`). Сырой YUV без fps → 25/1 |
| `profile`, `level` | MPEG-4 | `profile≠0` → байт VOL как есть. Иначе auto: QCIF→Simple L1, CIF→Simple L3, иначе Advanced Simple L5 (`0xF5`). `level` 1/2/3 если `profile==0` |
| `keyint` | Период I-VOP (scene-cut ставит I раньше) | 0 → 100 |
| `max_bframes` | B-VOP между I/P | 0 = IPPP. 2 = IBBP. Выход в decode order; `encode` может вернуть size=0, пока копится якорь. Сливать через `xvidgpu_flush`. |

Новые поля добавлять в конец структуры и документировать здесь. Ломать раскладку — только с bump версии библиотеки.

## Кадр

Планарный I420. `stride_* == 0` → packed: Y stride = width, UV = width/2.

Серые заглушки: `y`/`u`/`v == NULL` → значение 128. Так устроен дымовой тест.

Цветовое пространство и limited/full range в заголовке не сигнализируются.

## Выход

| Поле | Смысл |
|------|--------|
| `data`, `size` | Байты Bitstream. Владеет Encoder |
| `keyframe` | 1 = I-VOP |

Ошибки: `create` → `NULL` (нулевой или не кратный 16 размер); `encode`/`flush` → `0` или отрицательное (`encode` −2 если ширина/высота не кратны 16).

## Потоки и реентерабельность

Вызовы одного кодера выполняйте последовательно в одном потоке. Для файлового пути с CUDA запускайте по одному заданию на процесс. Масштабирование использует общие слоты, потоки и временные плоскости устройства 0.

## Переменные окружения

Не часть стабильного ABI. Менять только для отладки.

| Переменная | Эффект |
|------------|--------|
| `XVIDGPU_THREADS` | Число потоков OpenMP. Автоматически до 8 для штатного CUDA-пути при площади кадра ≤ 720×576, иначе до 16 |
| `XVIDGPU_PROF` | Время этапов кодирования, замеры CUDA и число кадров с прямой передачей после ресайза, повторной загрузкой для ME и выбором режима P на GPU |
| `XVIDGPU_NO_PIN` | Отключить регистрацию входных кадров и передачу закреплённых буферов через очередь CPU |
| `XVIDGPU_NO_RESIDENT` | Отключить хранение результатов ресайза в видеопамяти до поиска движения |
| `XVIDGPU_CPU_P_SELECT` | Выбирать режим P-макроблоков на CPU с сохранением GPU ME и RD inter |
| `XVIDGPU_DECTHREADS` | Число потоков программного декодера для отладочных сравнений, от 1 до 16 |
| `XVIDGPU_CPU_BVOP` | Использовать CPU-путь для выбора режима и квантования B-VOP |
| `XVIDGPU_CPU_ME` | Запретить CUDA ME |
| `XVIDGPU_CPU_DECODE` | Отключить NVDEC и встроенное масштабирование на CUDA |
| `XVIDGPU_NO_HYBRID` | Оставить один декодер |
| `XVIDGPU_NO_SHARP` | Отключить усиление деталей с сохранением Lanczos3 в режиме качества |
| `XVIDGPU_FFMPEG_PIPE` | Запустить внешний FFmpeg для чтения контейнера |
| `XVIDGPU_NO_AUDIO` | Не муксить MP3 |
| `XVIDGPU_STATS` | Строка q/skip/intra/inter на кадр в stderr |
| `XVIDGPU_DEBUG_MB` | Дамп макроблоков |
| `XVIDGPU_MV0` | Все MV = 0 |
| `XVIDGPU_P_SKIP` | Все P-MB skip |
| `XVIDGPU_NO_INTRA_P` | Запрет intra в P-VOP |
| `XVIDGPU_DC_ONLY` | Только DC |
| `XVIDGPU_DEBUG_VOL_DUMP` | Сырые байты VOL |
| `XVIDGPU_DEBUG_VOL_POSITIONS` | Имя поля и `bits_written` |
| `XVIDGPU_DEBUG_BS_DUMP` | Первые 256 байт после VOP header |
| `XVIDGPU_DEBUG_STREAM_HEAD` | В `encode_demo`: `stream_head.bin` и бит 113 |

## Связанное

- Сборка и демо: [BUILD.md](BUILD.md)
- Как проверять Compatibility: [TESTING.md](TESTING.md)
- Архитектура шва: [ARCHITECTURE.md](ARCHITECTURE.md)
