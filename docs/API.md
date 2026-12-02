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
if (!enc) { /* width/height == 0 или OOM */ }

xvidgpu_frame fr = { y, u, v, stride_y, stride_u, stride_v };
xvidgpu_output out = {0};
if (xvidgpu_encode(enc, &fr, &out) == 0 && out.size)
    fwrite(out.data, 1, out.size, fp);  /* скопировать до следующего encode */

xvidgpu_output tail = {0};
xvidgpu_flush(enc, &tail);
xvidgpu_encoder_destroy(enc);
```

Версия: `xvidgpu_version()` → `"0.36.2"`. Бэкенд: `xvidgpu_backend_name()` → `"cuda"` или `"cpu"`.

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

`should_stop` опрашивается раз на кадр из потока кодирования. Ненулевой ответ — job останавливается, недописанный файл удаляется, возврат `XVIDGPU_STOPPED`. Если параллельный MP3 не стартовал, стоп проверяется ещё раз перед склейкой звука после видео.

Строка лога (парсит MPW так же, как NVEncC):

```
[ 12.5%] 3/25 frames: 45.20 fps, remaining 0:00:01, 0.12 MB
```

CLI:

```
xvidgpuC -i clip.y4m -o clip.avi --cbr 1500
xvidgpuC -i clip.yuv -o clip.avi --output-res 720x400 --fps 25 --cbr 1500 -f 25
```

H.264/HEVC/AV1 по-прежнему NVEncC. `xvidgpuC --codec h264` завершится с ошибкой.

`encode_file` для `.avi` пишет RIFF/XVID. После видео, если вход — контейнер со звуком, ffmpeg муксит MP3 192 kbps 48 kHz в тот же AVI: видео копируется как есть (`-c:v copy`), контейнер подписан `ISFT = xvidgpu <version>` (не Lavf). `XVIDGPU_NO_AUDIO=1` — только видео.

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

Один Encoder — один поток. Два Encoder на разных потоках допустимы (у CUDA — разные контексты не настраиваются: оба бьют в device 0).

## Переменные окружения

Не часть стабильного ABI. Менять только для отладки.

| Переменная | Эффект |
|------------|--------|
| `XVIDGPU_THREADS` | Число CPU-потоков после ME |
| `XVIDGPU_CPU_ME` | Запретить CUDA ME |
| `XVIDGPU_CPU_DECODE` | ffmpeg без NVDEC |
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
