# Third-party notices

Most of libxvidgpu is licensed under the MIT License (see [LICENSE](LICENSE)).

## Walken IDCT (LGPL-2.1-or-later)

These two files are derived from FFmpeg `libavcodec/xvididct.c` and are licensed
under the GNU Lesser General Public License, version 2.1 or (at your option)
any later version:

- `src/idct_xvid.cpp`
- `gpu/cuda/idct_dev.cuh` (CUDA device-side copy of the same IDCT)

Copyright (C) 2006-2011 Xvid Solutions GmbH

The original FFmpeg file is a Walken IDCT implementation (author: Skal),
modified in FFmpeg to match the error profile of the MMX/MMXEXT/SSE2 versions.
libxvidgpu further adapted that code (C++ namespace wrapping and a CUDA device copy).

The full license text is in [LICENSES/LGPL-2.1.txt](LICENSES/LGPL-2.1.txt).
If you did not receive a copy, see <https://www.gnu.org/licenses/>.

## FFmpeg in the Windows portable archive

The Windows archive includes FFmpeg programs and shared libraries. The build
for v0.41.0 identifies itself as `N-118858-g740d400965-20250318`. The archive
contains the distribution's license in `LICENSES/FFmpeg.txt` and the complete
version and configuration output in `LICENSES/FFmpeg-build.txt`.

- [FFmpeg source at the build revision](https://github.com/FFmpeg/FFmpeg/tree/740d400965)
- [libxvidgpu sources and build instructions for this release](https://github.com/filyse/libxvidgpu/tree/v0.41.0)
