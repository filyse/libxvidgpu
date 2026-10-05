"""Quality bench: xvidgpu vs libxvid on the same Y4M clips.

Each coder runs at several target bitrates. Per clip we report BD-rate
(Bjontegaard): how many percent more (+) or fewer (-) bits xvidgpu needs than
libxvid for the same VMAF / PSNR-Y. Also encode fps at the 1500 kbps point.

    python scripts/quality_bench.py                         # default clips, ours + libxvid
    python scripts/quality_bench.py --tag after             # save bench/after.json
    python scripts/quality_bench.py --ref bench/xvid.json   # reuse libxvid points, encode ours only
    python scripts/quality_bench.py --clips hard80 --rates 1500 --env XVIDGPU_FOO=1
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build-cuda"
FF = Path(os.environ.get("FFMPEG_BIN", r"C:\FFmpeg\bin"))
FFMPEG = str(FF / "ffmpeg.exe")
FFPROBE = str(FF / "ffprobe.exe")
DEFAULT_CLIPS = ["seg_1400", "seg_1535", "drama", "hard80", "fast", "ad_card"]
DEFAULT_RATES = [700, 1000, 1500, 2200]


def run(cmd, env=None):
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=BUILD)
    return p.returncode, p.stdout + p.stderr


def clip_rate(y4m):
    with open(y4m, "rb") as f:
        hdr = f.readline().decode("ascii", "replace")
    m = re.search(r" F(\d+):(\d+)", hdr)
    return (int(m.group(1)), int(m.group(2))) if m else (25, 1)


def clip_frames(y4m):
    with open(y4m, "rb") as f:
        hdr = f.readline()
        m = re.search(rb" W(\d+) H(\d+)", hdr)
        w, h = int(m.group(1)), int(m.group(2))
    frame = len(b"FRAME\n") + w * h * 3 // 2
    return (y4m.stat().st_size - len(hdr)) // frame


def video_kbps(path, fps, nframes):
    if Path(path).suffix == ".m4v":
        total = Path(path).stat().st_size
    else:
        rc, out = run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                       "packet=size", "-of", "csv=p=0", str(path)])
        total = sum(int(x) for x in out.split() if x.strip().isdigit())
    return total * 8 / (nframes / fps) / 1000.0


def metrics(enc, ref, rate, tag):
    log = f"vmaf_{tag}.json"
    # fps= repeats the previous frame where a decoder outputs nothing (libxvid N-VOP),
    # the same thing a player shows.
    lavfi = (f"[0:v]fps={rate[0]}/{rate[1]},setpts=PTS-STARTPTS[d];[1:v]setpts=PTS-STARTPTS[r];"
             f"[d][r]libvmaf=feature=name=psnr|name=float_ssim:n_threads=8:"
             f"log_fmt=json:log_path={log}")
    fmt = ["-f", "m4v"] if Path(enc).suffix == ".m4v" else []
    rc, out = run([FFMPEG, "-hide_banner", "-v", "error", *fmt, "-i", str(enc), "-i", str(ref),
                   "-lavfi", lavfi, "-f", "null", "-"])
    if rc != 0:
        raise RuntimeError(f"vmaf failed for {enc}:\n{out}")
    data = json.loads((BUILD / log).read_text())
    pooled = data["pooled_metrics"]
    psnr_y = [f["metrics"]["psnr_y"] for f in data["frames"]]
    return {
        "vmaf": pooled["vmaf"]["mean"],
        "vmaf_min": pooled["vmaf"]["min"],
        "psnr_y": pooled["psnr_y"]["mean"],
        "psnr_y_min": min(psnr_y),
        "ssim": pooled["float_ssim"]["mean"],
        "frames": len(psnr_y),
    }


def encode_ours(clip, kbps, extra, env_extra):
    src = BUILD / f"{clip}.y4m"
    out = BUILD / f"qb_{clip}_ours_{kbps}.avi"
    env = dict(os.environ)
    env.update(env_extra)
    env["PATH"] = str(FF) + os.pathsep + env.get("PATH", "")
    cmd = [str(BUILD / "xvidgpuC.exe"), "-i", str(src), "-o", str(out),
           "--cbr", str(kbps), "--gop-len", "100"] + extra
    rc, log = run(cmd, env)
    if rc != 0:
        raise RuntimeError(f"xvidgpuC failed on {clip}:\n{log}")
    m = re.search(r"encoded (\d+) frames, \d+ bytes, ([\d.]+) fps", log)
    return out, float(m.group(2)) if m else 0.0


def encode_xvid(clip, kbps, fixq=False):
    src = BUILD / f"{clip}.y4m"
    # Elementary stream: ffmpeg's libxvid wrapper writes broken B-VOP timestamps into
    # AVI/MP4. In m4v the decoder orders frames by VOP time instead.
    out = BUILD / f"qb_{clip}_xvid_{'q' if fixq else ''}{kbps}.m4v"
    rate = ["-qscale:v", str(kbps)] if fixq else ["-b:v", f"{kbps}k"]
    cmd = [FFMPEG, "-hide_banner", "-v", "error", "-y", "-i", str(src), "-c:v", "libxvid",
           *rate, "-g", "25", "-bf", "2", "-an", "-f", "m4v", str(out)]
    rc, log = run(cmd)
    if rc != 0:
        raise RuntimeError(f"libxvid failed on {clip}:\n{log}")
    return out, 0.0


# StaxRip "XviD 192 - 2.10.0.srip": 2-pass, VHQ 4 + B-VHQ, trellis (xvidcore default),
# variance masking, kboost 100, GOP up to 100. The second pass uses 4 threads.
ENCRAW_FLAGS = ("-max_key_interval 100 -kboost 100 -ostrength 10 -oimprove 10 -odegrade 10 "
                "-chigh 30 -clow 15 -turbo -vhqmode 4 -bvhq -nopacked -masking 2 "
                "-imin 1 -bmin 1 -pmin 1 -par 1").split()


def encode_encraw(clip, kbps, exe, extra=()):
    src = BUILD / f"{clip}.y4m"
    yuv = BUILD / f"{clip}.yuv"
    if not yuv.exists():
        rc, log = run([FFMPEG, "-v", "error", "-y", "-i", str(src), "-f", "rawvideo",
                       "-pix_fmt", "yuv420p", str(yuv)])
        if rc != 0:
            raise RuntimeError(log)
    with open(src, "rb") as f:
        hdr = f.readline().decode("ascii", "replace")
    w = re.search(r" W(\d+)", hdr).group(1)
    h = re.search(r" H(\d+)", hdr).group(1)
    num, den = clip_rate(src)
    out = BUILD / f"qb_{clip}_encraw_{kbps}.avi"
    stats = BUILD / f"qb_{clip}_encraw.stats"
    base = [exe, "-i", str(yuv), "-type", "0", "-w", w, "-h", h, "-csp", "i420",
            "-framerate", f"{num / den:.6f}", "-bitrate", str(kbps), *ENCRAW_FLAGS, *extra]
    t0 = time.perf_counter()
    for cmd in (base + ["-threads", "1", "-pass1", str(stats)],
                base + ["-threads", "4", "-pass2", str(stats), "-avi", str(out)]):
        rc, log = run(cmd)
        if rc != 0:
            raise RuntimeError(f"xvid_encraw failed on {clip}:\n{log}")
    return out, clip_frames(src) / (time.perf_counter() - t0)


def bd_rate(r1, q1, r2, q2, min_span):
    """Average % rate difference of curve 2 vs curve 1 over the shared quality range.

    Piecewise-linear log(rate) over quality: saturated (flat) curves on easy clips make
    the classic cubic fit explode. NaN if the shared range is narrower than min_span.
    """
    def curve(r, q):
        q = np.maximum.accumulate(np.asarray(q, dtype=float))
        keep = np.concatenate(([True], np.diff(q) > 1e-6))
        return q[keep], np.log(np.asarray(r, dtype=float))[keep]

    q1, l1 = curve(r1, q1)
    q2, l2 = curve(r2, q2)
    lo = max(q1.min(), q2.min())
    hi = min(q1.max(), q2.max())
    if hi - lo < min_span:
        return float("nan")
    grid = np.linspace(lo, hi, 64)
    diff = np.interp(grid, q2, l2) - np.interp(grid, q1, l1)
    return (np.exp(diff.mean()) - 1) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*", default=DEFAULT_CLIPS)
    ap.add_argument("--rates", nargs="*", type=int, default=DEFAULT_RATES)
    ap.add_argument("--ref", default="", help="json with libxvid rows to reuse")
    ap.add_argument("--no-xvid", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--extra", default="", help="extra xvidgpuC args, space separated")
    ap.add_argument("--env", nargs="*", default=[], help="KEY=VALUE for xvidgpuC")
    ap.add_argument("--fixq", action="store_true",
                    help="--rates are constant quantizers: compare coding tools without RC")
    ap.add_argument("--encraw", default="",
                    help="xvid_encraw.exe: reference is the StaxRip 2-pass profile, not ffmpeg")
    ap.add_argument("--encraw-extra", default="", help="extra xvid_encraw args (ablation)")
    a = ap.parse_args()

    env_extra = dict(kv.split("=", 1) for kv in a.env)
    fixq = a.fixq
    extra = a.extra.split() if a.extra else []
    ref_name = "encraw" if a.encraw else "xvid"
    rows = []
    if a.ref:
        rows += [r for r in json.loads(Path(a.ref).read_text())
                 if r["coder"] == ref_name and r["clip"] in a.clips]
    want_xvid = not a.no_xvid and not a.ref

    for clip in a.clips:
        src = BUILD / f"{clip}.y4m"
        rate = clip_rate(src)
        fps_src = rate[0] / rate[1]
        nsrc = clip_frames(src)
        for kbps in a.rates:
            if fixq:
                ours = lambda: encode_ours(clip, 1000, extra,
                                           {**env_extra, "XVIDGPU_FIXQ": str(kbps)})
            else:
                ours = lambda: encode_ours(clip, kbps, extra, env_extra)
            coders = [("ours", ours)]
            if want_xvid and a.encraw:
                coders.append(("encraw", lambda: encode_encraw(clip, kbps, a.encraw,
                                                               a.encraw_extra.split())))
            elif want_xvid:
                coders.append(("xvid", lambda: encode_xvid(clip, kbps, fixq)))
            for name, fn in coders:
                out, fps = fn()
                real = video_kbps(out, fps_src, nsrc)
                m = metrics(out, src, rate, f"{clip}_{name}_{kbps}")
                if name == "ours" and m["frames"] != nsrc:
                    print(f"WARN {clip} {name} {kbps}: decoded {m['frames']} of {nsrc} frames")
                rows.append({"clip": clip, "coder": name, "target": kbps, "fps": fps,
                             "kbps": real, **m})
                print(f"{clip:9s} {name:6s} {kbps:5d} fps={fps:6.1f} kbps={real:7.1f} "
                      f"PSNR-Y={m['psnr_y']:6.2f} (min {m['psnr_y_min']:5.2f}) "
                      f"SSIM={m['ssim']:.4f} VMAF={m['vmaf']:6.2f} (min {m['vmaf_min']:5.1f})",
                      flush=True)

    print()
    print(f"{'clip':9s} {'BD-rate VMAF':>13s} {'BD-rate PSNR':>13s} {'fps@1500':>9s}")
    bdv, bdp, fpss = [], [], []
    for clip in a.clips:
        o = sorted([r for r in rows if r["clip"] == clip and r["coder"] == "ours"],
                   key=lambda r: r["kbps"])
        x = sorted([r for r in rows if r["clip"] == clip and r["coder"] == ref_name],
                   key=lambda r: r["kbps"])
        f1500 = next((r["fps"] for r in o if r["target"] == 1500), float("nan"))
        fpss.append(f1500)
        if len(o) < 2 or len(x) < 2:
            print(f"{clip:9s} {'-':>13s} {'-':>13s} {f1500:9.1f}")
            continue
        v = bd_rate([r["kbps"] for r in x], [r["vmaf"] for r in x],
                    [r["kbps"] for r in o], [r["vmaf"] for r in o], 1.0)
        p = bd_rate([r["kbps"] for r in x], [r["psnr_y"] for r in x],
                    [r["kbps"] for r in o], [r["psnr_y"] for r in o], 0.3)
        bdv.append(v)
        bdp.append(p)
        print(f"{clip:9s} {v:+12.1f}% {p:+12.1f}% {f1500:9.1f}")
    if bdv:
        print(f"{'MEAN':9s} {np.nanmean(bdv):+12.1f}% {np.nanmean(bdp):+12.1f}% "
              f"{np.nanmean(fpss):9.1f}")

    if a.tag:
        bench = ROOT / "bench"
        bench.mkdir(exist_ok=True)
        (bench / f"{a.tag}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    sys.exit(main())
