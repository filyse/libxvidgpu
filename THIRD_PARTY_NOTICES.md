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
