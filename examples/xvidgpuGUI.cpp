/**
 * xvidgpuGUI - simple test GUI for MPEG-4 Part 2 (XviD).
 * UI strings are UTF-8 in source and converted to UTF-16 at runtime
 * so MSVC does not mojibake L"..." literals without /utf-8.
 */
#define UNICODE
#define _UNICODE
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include "xvidgpu.h"

#include <windows.h>
#include <commctrl.h>
#include <commdlg.h>
#include <shellapi.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <string>

#pragma comment(lib, "comctl32.lib")
#pragma comment(lib, "comdlg32.lib")
#pragma comment(linker, \
  "\"/manifestdependency:type='win32' name='Microsoft.Windows.Common-Controls' " \
  "version='6.0.0.0' processorArchitecture='*' " \
  "publicKeyToken='6595b64144ccf1df' language='*'\"")

#ifndef IDI_APP
#define IDI_APP 101
#endif

enum {
  ID_IN = 101,
  ID_OUT,
  ID_BROWSE_IN,
  ID_BROWSE_OUT,
  ID_BITRATE,
  ID_GOP,
  ID_FPS,
  ID_W,
  ID_H,
  ID_FRAMES,
  ID_ENCODE,
  ID_PROG,
  ID_STATUS,
  ID_LOG,
  ID_OPEN,
  ID_STOP
};

enum {
  WM_APP_PROGRESS = WM_APP + 1,
  WM_APP_LOG,
  WM_APP_DONE
};

struct Gui {
  HWND wnd{}, in{}, out{}, bitrate{}, gop{}, fps{}, w{}, h{}, frames{};
  HWND encode{}, open{}, stop{}, prog{}, status{}, log{}, engine{};
  HFONT font{}, bold{};
  bool busy = false;
  bool backend_shown = false;
  bool close_after_stop = false;
  std::atomic<bool> stop_requested{false};
};

struct ProgMsg {
  double percent;
  unsigned frame;
  unsigned total;
  double fps;
  double eta_sec;
  unsigned long long bytes_out;
};

struct JobArgs {
  HWND hwnd;
  std::string in;
  std::string out;
  xvidgpu_params p;
  unsigned frames;
};

static Gui g;
static int g_dpi = 96;

static int S(int px) { return MulDiv(px, g_dpi, 96); }

static int system_dpi() {
  HMODULE user = GetModuleHandleW(L"user32.dll");
  using Fn = UINT(WINAPI *)();
  if (auto get = (Fn)GetProcAddress(user, "GetDpiForSystem"))
    return (int)get();
  HDC dc = GetDC(nullptr);
  int dpi = GetDeviceCaps(dc, LOGPIXELSX);
  ReleaseDC(nullptr, dc);
  return dpi > 0 ? dpi : 96;
}

static std::wstring from_utf8(const char *s) {
  if (!s || !*s)
    return {};
  const int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
  if (n <= 1)
    return {};
  std::wstring w((size_t)n - 1, L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s, -1, w.data(), n);
  return w;
}

static std::string wide_to_acp(const wchar_t *w) {
  if (!w || !*w)
    return {};
  const int n = WideCharToMultiByte(CP_ACP, 0, w, -1, nullptr, 0, nullptr, nullptr);
  if (n <= 1)
    return {};
  std::string s((size_t)n - 1, '\0');
  WideCharToMultiByte(CP_ACP, 0, w, -1, s.data(), n, nullptr, nullptr);
  return s;
}

static unsigned get_uint(HWND h, unsigned fallback) {
  wchar_t buf[32] = {};
  GetWindowTextW(h, buf, 32);
  const unsigned v = (unsigned)_wtoi(buf);
  return v ? v : fallback;
}

static unsigned get_uint_or_zero(HWND h) {
  wchar_t buf[32] = {};
  GetWindowTextW(h, buf, 32);
  return (unsigned)_wtoi(buf);
}

static std::wstring encoder_dll_path() {
  wchar_t path[MAX_PATH] = {};
  HMODULE dll = GetModuleHandleW(L"xvidgpu.dll");
  if (!dll || !GetModuleFileNameW(dll, path, MAX_PATH))
    return L"?";
  return path;
}

static void show_engine(const char *me) {
  char line[160];
  std::snprintf(line, sizeof(line), "Видео-кодер: libxvidgpu %s (наш MPEG-4 Part 2, не ffmpeg)%s%s",
                xvidgpu_version(), me ? "   ME: " : "", me ? me : "");
  SetWindowTextW(g.engine, from_utf8(line).c_str());
}

/* The VOL user data carries "xvidgpu <version>"; ffmpeg only stream-copies it into the AVI. */
static bool output_written_by_us(const wchar_t *path) {
  HANDLE f = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
  if (f == INVALID_HANDLE_VALUE)
    return false;
  std::string buf(1 << 20, '\0');
  DWORD got = 0;
  ReadFile(f, buf.data(), (DWORD)buf.size(), &got, nullptr);
  CloseHandle(f);
  buf.resize(got);
  return buf.find(std::string("xvidgpu ") + xvidgpu_version()) != std::string::npos;
}

static void set_busy(bool busy) {
  g.busy = busy;
  EnableWindow(g.stop, busy);
  EnableWindow(g.encode, !busy);
  EnableWindow(g.in, !busy);
  EnableWindow(g.out, !busy);
  EnableWindow(g.bitrate, !busy);
  EnableWindow(g.gop, !busy);
  EnableWindow(g.fps, !busy);
  EnableWindow(g.w, !busy);
  EnableWindow(g.h, !busy);
  EnableWindow(g.frames, !busy);
  if (!busy)
    EnableWindow(g.open, TRUE);
}

static void append_log(const wchar_t *line) {
  const int len = GetWindowTextLengthW(g.log);
  SendMessageW(g.log, EM_SETSEL, (WPARAM)len, (LPARAM)len);
  SendMessageW(g.log, EM_REPLACESEL, FALSE, (LPARAM)line);
  SendMessageW(g.log, EM_REPLACESEL, FALSE, (LPARAM)L"\r\n");
}

static void suggest_output() {
  wchar_t in[MAX_PATH] = {};
  GetWindowTextW(g.in, in, MAX_PATH);
  if (!in[0])
    return;
  wchar_t out[MAX_PATH] = {};
  wcsncpy_s(out, in, _TRUNCATE);
  wchar_t *dot = wcsrchr(out, L'.');
  wchar_t *slash = wcsrchr(out, L'\\');
  if (dot && (!slash || dot > slash))
    *dot = 0;
  wcscat_s(out, L".avi");
  SetWindowTextW(g.out, out);
}

static bool browse_open() {
  wchar_t buf[MAX_PATH] = {};
  GetWindowTextW(g.in, buf, MAX_PATH);
  OPENFILENAMEW ofn = {};
  ofn.lStructSize = sizeof(ofn);
  ofn.hwndOwner = g.wnd;
  ofn.lpstrFile = buf;
  ofn.nMaxFile = MAX_PATH;
  ofn.lpstrFilter =
      L"Video / Y4M (*.mkv;*.mp4;*.avi;*.y4m;*.yuv)\0*.mkv;*.mp4;*.avi;*.mov;*.y4m;*.yuv\0"
      L"Y4M\0*.y4m\0Raw I420\0*.yuv\0All\0*.*\0";
  ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_EXPLORER;
  if (!GetOpenFileNameW(&ofn))
    return false;
  SetWindowTextW(g.in, buf);
  suggest_output();
  return true;
}

static bool browse_save() {
  wchar_t buf[MAX_PATH] = {};
  GetWindowTextW(g.out, buf, MAX_PATH);
  OPENFILENAMEW ofn = {};
  ofn.lStructSize = sizeof(ofn);
  ofn.hwndOwner = g.wnd;
  ofn.lpstrFile = buf;
  ofn.nMaxFile = MAX_PATH;
  ofn.lpstrFilter = L"AVI XviD (*.avi)\0*.avi\0Elementary (*.m4v)\0*.m4v\0All\0*.*\0";
  ofn.lpstrDefExt = L"avi";
  ofn.Flags = OFN_OVERWRITEPROMPT | OFN_EXPLORER;
  if (!GetSaveFileNameW(&ofn))
    return false;
  SetWindowTextW(g.out, buf);
  return true;
}

static void on_progress_cb(void *user, double percent, unsigned frame, unsigned total,
                           double fps, double eta_sec, unsigned long long bytes_out) {
  auto *m = new ProgMsg{percent, frame, total, fps, eta_sec, bytes_out};
  PostMessageW((HWND)user, WM_APP_PROGRESS, 0, (LPARAM)m);
}

static void on_log_cb(void *user, const char *line) {
  const size_t n = line ? std::strlen(line) + 1 : 1;
  char *copy = new char[n];
  if (line)
    std::memcpy(copy, line, n);
  else
    copy[0] = 0;
  PostMessageW((HWND)user, WM_APP_LOG, 0, (LPARAM)copy);
}

static int should_stop_cb(void *) { return g.stop_requested.load() ? 1 : 0; }

static DWORD WINAPI encode_thread(void *arg) {
  auto *a = static_cast<JobArgs *>(arg);
  xvidgpu_job job = {};
  job.should_stop = should_stop_cb;
  job.input_path = a->in.c_str();
  job.output_path = a->out.c_str();
  job.params = a->p;
  job.frames = a->frames;
  job.progress = on_progress_cb;
  job.log = on_log_cb;
  job.user = a->hwnd;
  const int rc = xvidgpu_encode_file(&job);
  PostMessageW(a->hwnd, WM_APP_DONE, (WPARAM)(INT_PTR)rc, 0);
  delete a;
  return 0;
}

static void start_encode() {
  if (g.busy)
    return;

  wchar_t win[MAX_PATH] = {}, wout[MAX_PATH] = {};
  GetWindowTextW(g.in, win, MAX_PATH);
  GetWindowTextW(g.out, wout, MAX_PATH);
  if (!win[0] || !wout[0]) {
    MessageBoxW(g.wnd, from_utf8("Укажи входной и выходной файлы.").c_str(), L"xvidgpu",
                MB_ICONWARNING);
    return;
  }

  auto *args = new JobArgs{};
  args->hwnd = g.wnd;
  args->in = wide_to_acp(win);
  args->out = wide_to_acp(wout);
  args->p = {};
  args->p.bitrate_kbps = get_uint(g.bitrate, 1500);
  args->p.keyint = (int)get_uint(g.gop, 100);
  args->p.max_bframes = 2;
  args->p.fps_num = get_uint_or_zero(g.fps);
  args->p.fps_den = args->p.fps_num ? 1 : 0;
  args->p.width = get_uint_or_zero(g.w);
  args->p.height = get_uint_or_zero(g.h);
  args->frames = get_uint_or_zero(g.frames);

  SendMessageW(g.prog, PBM_SETPOS, 0, 0);
  SetWindowTextW(g.status, from_utf8("Кодирование...").c_str());
  g.stop_requested = false;
  g.backend_shown = false;
  set_busy(true);
  EnableWindow(g.open, FALSE);

  HANDLE th = CreateThread(nullptr, 0, encode_thread, args, 0, nullptr);
  if (!th) {
    delete args;
    set_busy(false);
    SetWindowTextW(g.status, from_utf8("Не удалось запустить поток").c_str());
    return;
  }
  CloseHandle(th);
}

static HWND add_static(HWND parent, const char *utf8, int x, int y, int w, int h) {
  HWND s = CreateWindowExW(0, L"STATIC", from_utf8(utf8).c_str(), WS_CHILD | WS_VISIBLE,
                           S(x), S(y), S(w), S(h), parent, nullptr, GetModuleHandleW(nullptr),
                           nullptr);
  SendMessageW(s, WM_SETFONT, (WPARAM)g.font, TRUE);
  return s;
}

static HWND add_edit(HWND parent, int id, const wchar_t *text, int x, int y, int w, int h) {
  HWND e = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", text,
                           WS_CHILD | WS_VISIBLE | WS_TABSTOP | ES_AUTOHSCROLL, S(x), S(y), S(w),
                           S(h), parent, (HMENU)(INT_PTR)id, GetModuleHandleW(nullptr), nullptr);
  SendMessageW(e, WM_SETFONT, (WPARAM)g.font, TRUE);
  return e;
}

static HWND add_btn(HWND parent, int id, const char *utf8, int x, int y, int w, int h) {
  HWND b = CreateWindowExW(0, L"BUTTON", from_utf8(utf8).c_str(),
                           WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON, S(x), S(y), S(w),
                           S(h), parent, (HMENU)(INT_PTR)id, GetModuleHandleW(nullptr), nullptr);
  SendMessageW(b, WM_SETFONT, (WPARAM)g.font, TRUE);
  return b;
}

static void layout(HWND hwnd) {
  g.font = CreateFontW(-MulDiv(9, g_dpi, 72), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                       DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                       DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");

  g.bold = CreateFontW(-MulDiv(9, g_dpi, 72), 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE,
                       DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                       DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
  g.engine = add_static(hwnd, "", 16, 12, 584, 20);
  SendMessageW(g.engine, WM_SETFONT, (WPARAM)g.bold, TRUE);
  show_engine(nullptr);

  add_static(hwnd, "Вход", 16, 46, 52, 22);
  g.in = add_edit(hwnd, ID_IN, L"", 72, 44, 430, 24);
  add_btn(hwnd, ID_BROWSE_IN, "Обзор...", 510, 43, 90, 26);

  add_static(hwnd, "Выход", 16, 80, 52, 22);
  g.out = add_edit(hwnd, ID_OUT, L"", 72, 78, 430, 24);
  add_btn(hwnd, ID_BROWSE_OUT, "Обзор...", 510, 77, 90, 26);

  add_static(hwnd, "кбит/с", 16, 120, 52, 22);
  g.bitrate = add_edit(hwnd, ID_BITRATE, L"1500", 72, 118, 64, 24);
  add_static(hwnd, "GOP", 148, 120, 36, 22);
  g.gop = add_edit(hwnd, ID_GOP, L"100", 186, 118, 48, 24);
  add_static(hwnd, "fps", 246, 120, 28, 22);
  g.fps = add_edit(hwnd, ID_FPS, L"0", 276, 118, 40, 24);
  add_static(hwnd, "W x H", 328, 120, 44, 22);
  g.w = add_edit(hwnd, ID_W, L"720", 376, 118, 52, 24);
  add_static(hwnd, "x", 432, 120, 12, 22);
  g.h = add_edit(hwnd, ID_H, L"400", 446, 118, 52, 24);
  add_static(hwnd, "кадры", 508, 120, 44, 22);
  g.frames = add_edit(hwnd, ID_FRAMES, L"0", 554, 118, 46, 24);

  add_static(hwnd, "fps 0 = как в исходнике. ffmpeg только декодирует вход (NVDEC) и вклеивает MP3.",
             16, 152, 584, 18);

  g.encode = add_btn(hwnd, ID_ENCODE, "Кодировать в AVI", 16, 180, 176, 32);
  g.stop = add_btn(hwnd, ID_STOP, "Стоп", 200, 180, 100, 32);
  g.open = add_btn(hwnd, ID_OPEN, "Открыть AVI", 308, 180, 120, 32);
  EnableWindow(g.open, FALSE);
  EnableWindow(g.stop, FALSE);

  INITCOMMONCONTROLSEX icc = {sizeof(icc), ICC_PROGRESS_CLASS};
  InitCommonControlsEx(&icc);
  g.prog = CreateWindowExW(0, PROGRESS_CLASSW, L"", WS_CHILD | WS_VISIBLE, S(16), S(224), S(584),
                           S(22), hwnd, (HMENU)ID_PROG, GetModuleHandleW(nullptr), nullptr);
  SendMessageW(g.prog, PBM_SETRANGE32, 0, 1000);

  g.status = add_static(hwnd, "Готово. Перетащи .y4m / .yuv или выбери файл.", 16, 254, 584, 20);

  g.log = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"",
                          WS_CHILD | WS_VISIBLE | WS_VSCROLL | ES_MULTILINE | ES_AUTOVSCROLL |
                              ES_READONLY,
                          S(16), S(280), S(584), S(196), hwnd, (HMENU)ID_LOG,
                          GetModuleHandleW(nullptr), nullptr);
  SendMessageW(g.log, WM_SETFONT, (WPARAM)g.font, TRUE);
  SendMessageW(g.log, EM_SETLIMITTEXT, 0, 0);

  append_log(from_utf8("Видео кодирует libxvidgpu (xvidgpu.dll), не ffmpeg и не NVENC. "
                       "CUDA ME, если есть NVIDIA; иначе CPU.").c_str());
  append_log((from_utf8("Загружена библиотека: ") + encoder_dll_path()).c_str());
}

static void request_stop() {
  if (!g.busy || g.stop_requested)
    return;
  g.stop_requested = true;
  EnableWindow(g.stop, FALSE);
  SetWindowTextW(g.status, from_utf8("Останавливаю...").c_str());
}

static LRESULT CALLBACK wndproc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
  switch (msg) {
  case WM_CREATE:
    g.wnd = hwnd;
    layout(hwnd);
    DragAcceptFiles(hwnd, TRUE);
    return 0;

  case WM_DROPFILES: {
    if (g.busy) {
      DragFinish((HDROP)wParam);
      return 0;
    }
    wchar_t path[MAX_PATH] = {};
    if (DragQueryFileW((HDROP)wParam, 0, path, MAX_PATH)) {
      SetWindowTextW(g.in, path);
      suggest_output();
    }
    DragFinish((HDROP)wParam);
    return 0;
  }

  case WM_COMMAND:
    switch (LOWORD(wParam)) {
    case ID_BROWSE_IN:
      if (!g.busy)
        browse_open();
      return 0;
    case ID_BROWSE_OUT:
      if (!g.busy)
        browse_save();
      return 0;
    case ID_ENCODE:
      start_encode();
      return 0;
    case ID_STOP:
      request_stop();
      return 0;
    case ID_OPEN: {
      wchar_t path[MAX_PATH] = {};
      GetWindowTextW(g.out, path, MAX_PATH);
      if (path[0])
        ShellExecuteW(hwnd, L"open", path, nullptr, nullptr, SW_SHOWNORMAL);
      return 0;
    }
    }
    break;

  case WM_APP_PROGRESS: {
    auto *m = (ProgMsg *)lParam;
    if (!g.backend_shown) {
      g.backend_shown = true;
      show_engine(std::strcmp(xvidgpu_backend_name(), "cuda") ? "CPU" : "CUDA");
    }
    if (g.stop_requested) {
      delete m;
      return 0;
    }
    const int pos = (int)(m->percent * 10.0 + 0.5);
    SendMessageW(g.prog, PBM_SETPOS, (WPARAM)(pos < 0 ? 0 : pos > 1000 ? 1000 : pos), 0);
    const int t = (int)(m->eta_sec + 0.5);
    char line[192];
    std::snprintf(line, sizeof(line),
                  "%.1f%%   %u/%u кадров   %.1f fps   осталось %d:%02d:%02d   %.2f МБ", m->percent,
                  m->frame, m->total, m->fps, t / 3600, (t % 3600) / 60, t % 60,
                  m->bytes_out / (1024.0 * 1024.0));
    SetWindowTextW(g.status, from_utf8(line).c_str());
    delete m;
    return 0;
  }

  case WM_APP_LOG: {
    char *line = (char *)lParam;
    append_log(from_utf8(line).c_str());
    delete[] line;
    return 0;
  }

  case WM_APP_DONE: {
    const int rc = (int)(INT_PTR)wParam;
    set_busy(false);
    if (g.close_after_stop) {
      DestroyWindow(hwnd);
      return 0;
    }
    if (rc == XVIDGPU_STOPPED) {
      SendMessageW(g.prog, PBM_SETPOS, 0, 0);
      SetWindowTextW(g.status, from_utf8("Остановлено. Недописанный файл удалён.").c_str());
      EnableWindow(g.open, FALSE);
    } else if (rc == 0) {
      SendMessageW(g.prog, PBM_SETPOS, 1000, 0);
      wchar_t path[MAX_PATH] = {};
      GetWindowTextW(g.out, path, MAX_PATH);
      const bool ours = output_written_by_us(path);
      char line[200];
      std::snprintf(line, sizeof(line),
                    ours ? "Готово. Проверено: видеопоток записан libxvidgpu %s (ME %s)."
                         : "Готово, но в файле не найдена подпись libxvidgpu %s (ME %s)!",
                    xvidgpu_version(),
                    std::strcmp(xvidgpu_backend_name(), "cuda") ? "CPU" : "CUDA");
      SetWindowTextW(g.status, from_utf8(line).c_str());
      append_log(from_utf8(line).c_str());
      EnableWindow(g.open, TRUE);
    } else {
      char line[80];
      std::snprintf(line, sizeof(line), "Ошибка кодирования (rc=%d). Смотри лог.", rc);
      const std::wstring w = from_utf8(line);
      SetWindowTextW(g.status, w.c_str());
      MessageBoxW(hwnd, w.c_str(), L"xvidgpu", MB_ICONERROR);
    }
    return 0;
  }

  case WM_CLOSE:
    if (g.busy) {
      if (g.close_after_stop)
        return 0;
      if (MessageBoxW(hwnd, from_utf8("Идёт кодирование. Остановить и закрыть?").c_str(),
                      L"xvidgpu", MB_ICONQUESTION | MB_YESNO) != IDYES)
        return 0;
      g.close_after_stop = true;
      request_stop();
      return 0;
    }
    DestroyWindow(hwnd);
    return 0;

  case WM_DESTROY:
    if (g.font)
      DeleteObject(g.font);
    if (g.bold)
      DeleteObject(g.bold);
    PostQuitMessage(0);
    return 0;
  }
  return DefWindowProcW(hwnd, msg, wParam, lParam);
}

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE, PWSTR, int show) {
  SetProcessDPIAware();
  g_dpi = system_dpi();

  WNDCLASSEXW wc = {};
  wc.cbSize = sizeof(wc);
  wc.lpfnWndProc = wndproc;
  wc.hInstance = inst;
  wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
  wc.hbrBackground = (HBRUSH)(COLOR_WINDOW + 1);
  wc.lpszClassName = L"xvidgpuGUI";
  wc.hIcon = LoadIconW(inst, MAKEINTRESOURCEW(IDI_APP));
  wc.hIconSm = (HICON)LoadImageW(inst, MAKEINTRESOURCEW(IDI_APP), IMAGE_ICON,
                                 GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), 0);
  if (!wc.hIcon)
    wc.hIcon = LoadIcon(nullptr, IDI_APPLICATION);
  RegisterClassExW(&wc);

  const DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
  RECT rc = {0, 0, S(616), S(498)};
  AdjustWindowRect(&rc, style, FALSE);

  HWND hwnd = CreateWindowExW(WS_EX_ACCEPTFILES, wc.lpszClassName,
                              from_utf8("xvidgpu - кодирование в AVI (XviD)").c_str(), style,
                              CW_USEDEFAULT, CW_USEDEFAULT, rc.right - rc.left, rc.bottom - rc.top,
                              nullptr, nullptr, inst, nullptr);
  ShowWindow(hwnd, show);
  UpdateWindow(hwnd);

  MSG msg;
  while (GetMessageW(&msg, nullptr, 0, 0)) {
    if (!IsDialogMessageW(hwnd, &msg)) {
      TranslateMessage(&msg);
      DispatchMessageW(&msg);
    }
  }
  return (int)msg.wParam;
}
