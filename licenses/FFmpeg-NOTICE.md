# FFmpeg 9.0.2

Noria uses FFmpeg's `libavutil` and `libswresample` as separate, replaceable Windows DLLs under LGPL 2.1 or later. The bundled license is in `FFmpeg-LGPL-2.1.txt`. Users may replace the libraries with interface-compatible builds and reverse engineer Noria to debug their modifications to these libraries.

The Git source archive, Python source distribution and Windows wheel carry `ffmpeg-corresponding-source.zip` beside the two DLLs in `noria/audio/native` (under `src` in a source tree). It contains the exact `ffmpeg-9.0.2.tar.xz` source archive (SHA-256 `8c3850283eb25fa026482078a04051e0be17347b09ef81a0849bec15a96e002e`), the pinned toolchain instructions and the `build_ffmpeg_accepted_flags.sh` recipe verified against both shipped DLLs. For the standalone Windows installer, obtain the same archive from the release's matching sources alongside the installer on the [official download page](https://noria-4yp.pages.dev/download).

Close Noria and any running CLI process before replacing both DLLs with ABI-compatible Windows x64 builds in the same directory. See `FFmpeg-REPLACING-LIBRARIES.md` and the [FFmpeg distribution checklist](https://ffmpeg.org/legal.html).
