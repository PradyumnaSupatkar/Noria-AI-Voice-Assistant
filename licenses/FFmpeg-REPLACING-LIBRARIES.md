# Replacing Noria's FFmpeg libraries

The separately loaded FFmpeg libraries use LGPL 2.1 or later. You may use compatible replacement libraries and reverse engineer the application to debug your modifications to those libraries.

1. Exit Noria and any CLI or worker processes. Locate both DLLs together in `src/noria/audio/native` in a source checkout, `noria/audio/native` in the installed Python package, or `_internal/noria/audio/native` in the standalone desktop application. Back them up.
2. Build compatible shared Windows x64 `avutil-61.dll` and `swresample-7.dll` using the source and the verified recipe in `ffmpeg-corresponding-source.zip`. The Git tree, Python source distribution and wheel carry this archive beside the DLLs. The standalone installation's matching sources are offered with the installer on the official download page.
3. Replace both DLLs in the application-local directory and restart. Keep the names and compatible ABI. Noria uses that directory for the libraries and does not use copies from `PATH`.

[Official download page](https://noria-4yp.pages.dev/download) · [FFmpeg license guidance](https://ffmpeg.org/legal.html)
